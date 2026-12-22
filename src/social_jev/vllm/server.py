"""Owned localhost vLLM serving with reusable asynchronous HTTP connections."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from enum import Enum
from functools import partial
from http import HTTPStatus
from typing import TYPE_CHECKING, override

import aiohttp
import msgspec
import orjson

from ..http import HttpClient
from ..submission import Submission, SubmissionManager
from .engine import VLLMEngine

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from ..data import TokenizedSample


def serialize_enum(setting: str, value: object) -> str:
    """vLLM looks up attention backends by enum name when parsing server arguments."""
    if isinstance(value, Enum):
        return value.name
    message = (
        f"Cannot serialize {setting} for the vLLM server. "
        f"Replace the unsupported {type(value).__name__} with a "
        "JSON-compatible value."
    )
    raise TypeError(message)


def cli_arguments(settings: dict) -> list[str]:
    """Translate native execution settings to vLLM CLI arguments."""
    arguments = []
    for name, value in settings.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            arguments.append(flag if value else "--no-" + name.replace("_", "-"))
        elif isinstance(value, dict):
            arguments.extend([flag, json.dumps(value, default=partial(serialize_enum, name))])
        elif isinstance(value, (list, tuple)):
            arguments.extend([flag, *map(str, value)])
        elif value is not None:
            arguments.extend([flag, str(value)])
    return arguments


class OnlineVLLM(VLLMEngine):
    """Launch a managed vLLM HTTP server for synchronous or asynchronous inference.

    Args:
        model: Self-contained scalar checkpoint to serve.

    Examples:
        >>> from social_jev.vllm import engine_settings
        >>> server = OnlineVLLM(model, **engine_settings())  # doctest: +SKIP
        >>> server.stop()  # doctest: +SKIP
    """

    submission_settings = (*VLLMEngine.submission_settings, "HTTP_BATCH_SIZE", "HTTP_CONCURRENCY")

    def __init__(self, model, *, splitting_strategy="option", submissions=None, **settings):
        super().__init__(
            splitting_strategy,
            submissions or SubmissionManager.from_environment(self.submission_settings),
        )
        if importlib.util.find_spec("vllm") is None:
            message = 'Install the optional backend with uv pip install "social-jev[vllm]" on Linux'
            raise ImportError(message)
        from vllm.entrypoints.common.cli_args import (  # noqa: PLC0415  # ty: ignore[unresolved-import]
            make_arg_parser,
        )
        from vllm.utils.argparse_utils import (  # noqa: PLC0415  # ty: ignore[unresolved-import]
            FlexibleArgumentParser,
        )

        if self.splitting_strategy == "state":
            settings["io_processor_plugin"] = "social_jev"
        settings["served_model_name"] = "social-jev"
        arguments = [str(model), *cli_arguments(settings)]
        parsed = make_arg_parser(FlexibleArgumentParser()).parse_args(arguments)
        host = parsed.host
        if host in {None, "", "0.0.0.0"}:
            host = "127.0.0.1"
        elif host == "::":
            host = "::1"
        address = f"[{host}]" if ":" in host else host
        self.url = f"http://{address}:{parsed.port}"
        command = [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            *arguments,
        ]
        self.server_process = subprocess.Popen(command, start_new_session=True)
        self.start_event_loop()
        self.client = HttpClient(self.url)
        try:
            self.wait_ready()
        except BaseException:
            self.stop()
            raise

    def wait_ready(self):
        """Wait for model readiness while detecting startup failures."""
        while True:
            if self.server_process.poll() is not None:
                message = "vLLM exited during startup; see its server logs"
                raise RuntimeError(message)
            try:
                asyncio.run_coroutine_threadsafe(
                    self.client.request("GET", "health", timeout=1, expected_status=HTTPStatus.OK),
                    self.loop,
                ).result()
            except (aiohttp.ClientError, TimeoutError):
                time.sleep(0.1)
            else:
                return

    def prompt_batches(
        self, inputs: Iterable[TokenizedSample]
    ) -> Iterator[tuple[list[TokenizedSample], int]]:
        """Group whole prompts by count and token budget."""
        batch = []
        num_tokens = 0
        for prompt in inputs:
            if (
                batch
                and self.submissions.max_outstanding_tokens is not None
                and num_tokens + len(prompt) > self.submissions.max_outstanding_tokens
            ):
                yield batch, num_tokens
                batch = []
                num_tokens = 0
            batch.append(prompt)
            num_tokens += len(prompt)
            if len(batch) == self.submissions.prompts_per_request:
                yield batch, num_tokens
                batch = []
                num_tokens = 0
        if batch:
            yield batch, num_tokens

    @override
    def prepare_requests(self, prompts):
        for batch, token_count in self.prompt_batches(prompts):
            yield [Submission(payload=batch, prompt_count=len(batch), token_count=token_count)]

    @override
    async def submit(self, prompts) -> list[float]:
        if self.splitting_strategy == "state":
            return await self.submit_states(prompts)
        return await self.submit_options(prompts)

    async def submit_states(self, samples: list[TokenizedSample]) -> list[float]:
        body = msgspec.json.encode(
            {
                "model": "social-jev",
                "task": "plugin",
                "data": [
                    {
                        "ids": sample.ids,
                        "message_boundaries": sample.message_boundaries,
                        "roles": sample.roles,
                    }
                    for sample in samples
                ],
            }
        )
        response = await self.client.request("POST", "pooling", body=body)
        return orjson.loads(response)["data"]

    async def submit_options(self, inputs: list[TokenizedSample]) -> list[float]:
        body = msgspec.json.encode(
            {
                "model": "social-jev",
                "task": "embed",
                "input": [sample.ids for sample in inputs],
            }
        )
        response = await self.client.request("POST", "pooling", body=body)
        entries = sorted(orjson.loads(response)["data"], key=lambda entry: entry["index"])
        return [entry["data"][0] for entry in entries]

    async def shutdown(self):
        await self.submissions.cancel_pending_submissions()
        await self.client.close()

    @override
    def stop(self):
        """Close connections and stop only the owned server and workers."""
        try:
            if self.loop.is_running():
                try:
                    asyncio.run_coroutine_threadsafe(self.shutdown(), self.loop).result()
                finally:
                    self.stop_event_loop()
        finally:
            if self.server_process.poll() is None:
                os.killpg(self.server_process.pid, signal.SIGTERM)
                self.server_process.wait()

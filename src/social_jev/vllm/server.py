"""Owned localhost vLLM serving with reusable asynchronous HTTP connections."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import time
from enum import Enum
from functools import partial
from http import HTTPStatus
from typing import TYPE_CHECKING, override
from uuid import uuid4

import aiohttp
import msgspec
import orjson

from ..engine import InferenceEngine
from ..exceptions import ConfigurationError, DeploymentError
from ..http import HttpClient
from . import SUBMISSION_SETTINGS

if TYPE_CHECKING:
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
    raise ConfigurationError(message)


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


class OnlineVLLM(InferenceEngine):
    """Launch a managed vLLM HTTP server for synchronous or asynchronous inference.

    Args:
        model: Self-contained scalar checkpoint to serve.

    Examples:
        >>> from social_jev.vllm import engine_settings
        >>> server = OnlineVLLM(model, **engine_settings())  # doctest: +SKIP
        >>> server.stop()  # doctest: +SKIP
    """

    submission_settings = (*SUBMISSION_SETTINGS, "MAX_CONCURRENT_SUBMISSIONS")

    @staticmethod
    def available_port(host: str, port: int = 0) -> int:
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        with socket.socket(family) as probe:
            probe.bind((host, port))
            return probe.getsockname()[1]

    def __init__(self, model, *, splitting_strategy="state", inference_config=None, **settings):
        self.splitting_strategy = splitting_strategy
        super().__init__(inference_config or self.Config.from_environment(self.submission_settings))
        if importlib.util.find_spec("vllm") is None:
            message = 'Install the optional backend with uv pip install "social-jev[vllm]" on Linux'
            raise ImportError(message)
        from vllm.entrypoints.common.cli_args import (  # noqa: PLC0415
            make_arg_parser,
        )
        from vllm.utils.argparse_utils import (  # noqa: PLC0415
            FlexibleArgumentParser,
        )

        if self.splitting_strategy == "state":
            settings["io_processor_plugin"] = "social_jev"
        settings["host"] = settings.get("host") or "127.0.0.1"
        settings["port"] = self.available_port(settings["host"], settings.get("port") or 0)
        # another process could take the port before the child binds it.
        # keep the first name stable for metrics and check the second at startup.
        self.server_name = f"social-jev-{uuid4()}"
        settings["served_model_name"] = ["social-jev", self.server_name]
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
        self.queue.start()
        self.client = HttpClient(self.url)
        try:
            self.wait_until_ready()
        except BaseException:
            self.stop()
            raise

    def wait_until_ready(self):
        """Wait for model readiness while detecting startup failures."""
        while True:
            if self.server_process.poll() is not None:
                message = "vLLM exited during startup; see its server logs"
                raise DeploymentError(message)
            try:
                response = asyncio.run_coroutine_threadsafe(
                    self.client.request(
                        "GET", "v1/models", timeout=1, expected_status=HTTPStatus.OK
                    ),
                    self.queue.loop,
                ).result()
            except (aiohttp.ClientConnectionError, TimeoutError):
                time.sleep(0.1)
                continue
            models = orjson.loads(response)["data"]
            for model in models:
                if model["id"] == self.server_name:
                    self.max_model_len = model["max_model_len"]
                    return
            message = f"Another server is listening at {self.url}."
            raise DeploymentError(message)

    @override
    def stop(self):
        try:
            self.queue.close(self.client.close)
        finally:
            if self.server_process.poll() is None:
                os.killpg(self.server_process.pid, signal.SIGTERM)
                self.server_process.wait()

    # --- Prompt submission over HTTP -----------------------------------------

    @override
    async def submit_prompts(self, prompts) -> list[float]:
        if self.splitting_strategy == "state":
            return await self.submit_states(prompts)
        return await self.submit_options(prompts)

    async def submit_states(self, samples: list[TokenizedSample]) -> list[float]:
        body = msgspec.json.encode(
            {
                "model": "social-jev",
                "task": "plugin",
                "data": [sample.to_dict() for sample in samples],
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

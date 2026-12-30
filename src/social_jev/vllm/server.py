"""Startup, scoring and shutdown for a local vLLM HTTP server."""

from __future__ import annotations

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
from http.client import HTTPConnection
from typing import TYPE_CHECKING, override
from uuid import uuid4

import msgspec
import orjson

from ..engine import InferenceEngine
from ..exceptions import ConfigurationError, DeploymentError
from ..http import HttpClient
from . import SUBMISSION_SETTINGS

if TYPE_CHECKING:
    from ..data import TokenizedSample


def serialize_enum(setting: str, value: object) -> str:
    """Encode a setting by the enum name expected by the vLLM argument parser."""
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


class VLLMServer:
    """A local vLLM process that serves a model over HTTP."""

    @staticmethod
    def available_port(host: str, port: int = 0) -> int:
        """Check that the port can be bound, or let the operating system choose one."""
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        with socket.socket(family) as probe:
            probe.bind((host, port))
            return probe.getsockname()[1]

    def __init__(self, model, **settings):
        if importlib.util.find_spec("vllm") is None:
            message = 'Install the optional backend with uv pip install "social-jev[vllm]"'
            raise ImportError(message)
        from vllm.entrypoints.common.cli_args import (  # noqa: PLC0415
            make_arg_parser,
        )
        from vllm.utils.argparse_utils import (  # noqa: PLC0415
            FlexibleArgumentParser,
        )

        settings["host"] = settings.get("host") or "127.0.0.1"
        settings["port"] = self.available_port(settings["host"], settings.get("port") or 0)
        model_names = settings.get("served_model_name") or str(model)
        if isinstance(model_names, str):
            model_names = [model_names]
        self.model_name = model_names[0]
        # A different process could claim the port before vLLM binds it.
        self.startup_alias = f"social-jev-{uuid4()}"
        settings["served_model_name"] = [*model_names, self.startup_alias]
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
        self.process = subprocess.Popen(command, start_new_session=True)
        try:
            self.wait_until_ready(host, parsed.port, settings.get("api_key"))
        except BaseException:
            self.stop()
            raise

    def wait_until_ready(self, host: str, port: int, api_key: str | None = None):
        """Check that this process owns the port and read the model's context limit."""
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        while self.process.poll() is None:
            connection = HTTPConnection(host, port, timeout=1)
            try:
                connection.request("GET", "/v1/models", headers=headers)
                response = connection.getresponse()
                if response.status != HTTPStatus.OK:
                    message = f"vLLM returned HTTP {response.status} at {self.url}/v1/models."
                    raise DeploymentError(message)
                models = orjson.loads(response.read())["data"]
            except (ConnectionError, TimeoutError):
                time.sleep(0.1)
                continue
            finally:
                connection.close()
            for model in models:
                if model["id"] == self.startup_alias:
                    self.max_model_len = model["max_model_len"]
                    return
            message = f"Another server is listening at {self.url}."
            raise DeploymentError(message)
        message = "vLLM exited during startup. See its server logs."
        raise DeploymentError(message)

    def stop(self):
        """Stop the server and its workers and wait for the process to exit."""
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            self.process.wait()


class OnlineVLLM(InferenceEngine):
    """A local vLLM server and the HTTP client that sends it batches of prompts."""

    submission_settings = (*SUBMISSION_SETTINGS, "MAX_CONCURRENT_SUBMISSIONS")

    def __init__(self, model, *, splitting_strategy="state", inference_config=None, **settings):
        self.splitting_strategy = splitting_strategy
        super().__init__(inference_config or self.Config.from_environment(self.submission_settings))
        if self.splitting_strategy == "state":
            settings["io_processor_plugin"] = "social_jev"
        settings["served_model_name"] = "social-jev"
        self.server = VLLMServer(model, **settings)
        try:
            self.max_model_len = self.server.max_model_len
            self.url = self.server.url
            self.client = HttpClient(self.url)
            self.queue.start()
        except BaseException:
            self.server.stop()
            raise

    @override
    def stop(self):
        """Cancel pending requests and close the client before stopping the server."""
        try:
            self.queue.close(self.client.close)
        finally:
            self.server.stop()

    # --- Prompt submission over HTTP -----------------------------------------

    @override
    async def submit_prompts(self, prompts) -> list[float]:
        """Send one batch to the pooling endpoint in the format for its splitting strategy."""
        if self.splitting_strategy == "state":
            return await self.submit_states(prompts)
        return await self.submit_options(prompts)

    async def submit_states(self, samples: list[TokenizedSample]) -> list[float]:
        """Send tokenized documents with the message boundaries needed to score every option."""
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
        """Send one sequence per option and restore the input order using response indices."""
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

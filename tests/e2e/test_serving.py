import argparse
import asyncio
import importlib.util
import json
import socket
import subprocess
import sys
import threading
from importlib.metadata import entry_points
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiohttp import test_utils, web

from social_jev import Query, Request, SocialJev
from social_jev.data import TokenizedSample, TokenizeStep
from social_jev.http import HttpClient
from social_jev.vllm import server, state_pooling_params


@pytest.mark.parametrize("explicit_address", [False, True])
def test_async_requests_keep_loop_responsive_and_stop_owned_server(  # noqa: C901, PLR0915 -- Exercise one complete serving lifecycle.
    checkpoint, monkeypatch, explicit_address
):
    real_popen = subprocess.Popen
    real_find_spec = importlib.util.find_spec
    commands = []
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    monkeypatch.setattr("social_jev.vllm.resolve_attention_backend", lambda _: "flex")

    # Substitute only the optional vLLM parser; exercise the real client and child process.
    def make_arg_parser(parser):
        parser.add_argument("model")
        parser.add_argument("--host", default=None)
        parser.add_argument("--port", type=int, default=port)
        return SimpleNamespace(parse_args=lambda args: parser.parse_known_args(args)[0])

    monkeypatch.setitem(
        sys.modules,
        "vllm.entrypoints.common.cli_args",
        SimpleNamespace(make_arg_parser=make_arg_parser),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.utils.argparse_utils",
        SimpleNamespace(FlexibleArgumentParser=argparse.ArgumentParser),
    )

    def launch(command, **kwargs):
        commands.append(command)
        fixture = Path(__file__).parent / "fixtures/pooling_service.py"
        return real_popen([sys.executable, str(fixture), str(checkpoint), str(port)], **kwargs)

    monkeypatch.setattr(server.subprocess, "Popen", launch)
    monkeypatch.setattr(
        server.importlib.util,
        "find_spec",
        lambda name: object() if name == "vllm" else real_find_spec(name),
    )
    offline = SocialJev.from_pretrained(checkpoint)
    request = Request(state="S", queries=[Query(text="Q", options=["A", "B"])])
    expected = offline.query(request)
    address = (
        {
            "host": "0.0.0.0",
            "port": port,
            "gpu_memory_utilization": 0.9,
            "enable_prefix_caching": False,
            "enable_chunked_prefill": False,
        }
        if explicit_address
        else {}
    )
    model = SocialJev.from_pretrained(
        checkpoint,
        backend="vllm",
        serve=True,
        tensor_parallel_size=4,
        pipeline_parallel_size=2,
        hf_overrides={"attention_dropout": 0.0},
        pooler_config={"normalize": False},
        **address,
    )
    entered = threading.Event()
    release = threading.Event()
    original_tokenize = TokenizeStep.tokenize

    def slow_tokenize(self, samples):
        entered.set()
        if not release.wait(timeout=10):
            message = "Event loop did not release CPU preparation"
            raise TimeoutError(message)
        return original_tokenize(self, samples)

    monkeypatch.setattr(TokenizeStep, "tokenize", slow_tokenize)

    async def concurrent():
        semaphore = asyncio.Semaphore(2)

        async def submit():
            async with semaphore:
                return await model.aquery(request)

        tasks = [asyncio.create_task(submit()) for _ in range(4)]
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            # The event loop stays responsive while a worker thread tokenizes the inputs.
            release.set()
            results = await asyncio.gather(*tasks)
            assert all(result == expected for result in results)
            assert await model.aquery([]) == []
        finally:
            release.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            # Synchronous stop is also valid inside an active caller event loop.
            model.stop()

    try:
        release.set()
        assert model.query(request) == expected
        assert model.query([]) == []
        entered.clear()
        release.clear()
        asyncio.run(concurrent())
        assert model.engine.server_process.poll() is not None
        assert not model.engine.thread.is_alive()
        assert model.engine.client.session.closed
        command = commands[0]
        assert command[command.index("--tensor-parallel-size") + 1] == "4"
        assert command[command.index("--pipeline-parallel-size") + 1] == "2"
        assert model.engine.url == f"http://127.0.0.1:{port}"
        assert ("--host" in command) is explicit_address
        assert ("--port" in command) is explicit_address
        assert command[command.index("--served-model-name") + 1] == "social-jev"
        assert ("--gpu-memory-utilization" in command) is explicit_address
        assert ("--no-enable-prefix-caching" in command) is explicit_address
        assert ("--no-enable-chunked-prefill" in command) is explicit_address
        assert "--enable-prefix-caching" not in command
        assert "--enable-chunked-prefill" not in command
        overrides = json.loads(command[command.index("--hf-overrides") + 1])
        assert overrides == {
            "attention_dropout": 0.0,
            "architectures": ["SocialJevPoolingModel"],
        }
        pooler = json.loads(command[command.index("--pooler-config") + 1])
        assert pooler == {"normalize": False, "seq_pooling_type": "LAST"}
        model.stop()
    finally:
        release.set()
        model.stop()
        offline.stop()


@pytest.mark.parametrize("backend", ["flex", "fa3", "fa4"])
def test_http_and_local_state_inputs_match(monkeypatch, backend):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))

    class IOProcessor:
        def __init__(self, config, renderer):
            self.vllm_config = config
            self.renderer = renderer

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(PoolingParams=SimpleNamespace))
    monkeypatch.setitem(
        sys.modules,
        "vllm.plugins.io_processors.interface",
        SimpleNamespace(IOProcessor=IOProcessor),
    )
    monkeypatch.delitem(sys.modules, "social_jev.vllm.plugin", raising=False)
    registration = entry_points(group="vllm.io_processor_plugins", name="social_jev")["social_jev"]
    module, name = registration.load()().rsplit(".", 1)
    config = SimpleNamespace(
        hf_config=SimpleNamespace(state_split_attention_backend=backend), max_model_len=256
    )
    plugin = getattr(importlib.import_module(module), name)(
        SimpleNamespace(model_config=config), None
    )
    samples = [
        TokenizedSample([10, 11, 12, 13], [0, 1, 2, 3], ["state", "query", "option", "option"]),
        TokenizedSample(
            [20, 21, 22, 23, 24, 25, 26],
            [0, 1, 2, 3, 4, 5, 6],
            ["state", "query", "option", "option", "query", "option", "option"],
        ),
    ]
    with pytest.raises(ValueError, match="boundaries"):
        plugin.parse_data(
            {"ids": [1, 2, 3, 4], "roles": samples[0].roles, "message_boundaries": [0, 1, 5, 3]}
        )

    async def pooling(request):
        assert request.url.path == "/pooling"
        body = await request.json()
        assert body["task"] == "plugin"
        assert set(body["data"]) == {"ids", "message_boundaries", "roles"}
        sample = plugin.parse_data(body["data"])
        prompt = plugin.pre_process(sample)
        await asyncio.sleep(0)
        params = plugin.merge_pooling_params()
        assert params.task == "embed"
        assert params.extra_kwargs == state_pooling_params(sample, backend).extra_kwargs
        if backend == "fa4":
            assert params.extra_kwargs["attention_layout"]["block_shape"] == (256, 128)
        ids = prompt["prompt_token_ids"]
        scores = torch.tensor([ids[i] for i in params.extra_kwargs["option_positions"]])
        result = SimpleNamespace(outputs=SimpleNamespace(data=scores))
        return web.json_response({"data": plugin.post_process([result])})

    async def run():
        client = server.Server.__new__(server.Server)
        client.splitting_strategy = "state"
        app = web.Application()
        app.router.add_post("/pooling", pooling)
        async with test_utils.TestServer(app) as service:
            client.client = HttpClient(str(service.make_url("/")))
            try:
                assert await client.submit_prompts(samples) == [12, 13, 22, 23, 25, 26]
                assert all(s.attention_layout is None for s in samples)
            finally:
                await client.client.close()

    asyncio.run(run())

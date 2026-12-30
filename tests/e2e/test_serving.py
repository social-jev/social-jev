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
from unittest.mock import Mock

import pytest
import torch
from aiohttp import test_utils, web
from transformers import PreTrainedTokenizerFast

from social_jev import Query, Request, SocialJev
from social_jev.data import (
    CollateStep,
    EncodedRequests,
    Processor,
    PromptBatch,
    TokenizedSample,
    TokenizeStep,
)
from social_jev.engine import InferenceEngine
from social_jev.http import HttpClient
from social_jev.queue import InferenceQueue
from social_jev.vllm import server, state_pooling_params


def test_managed_server_avoids_occupied_ports():
    host = "127.0.0.1"
    with socket.socket() as listener:
        listener.bind((host, 0))
        listener.listen()
        occupied_port = listener.getsockname()[1]
        assert server.VLLMServer.available_port(host) != occupied_port
        with pytest.raises(OSError, match="Address already in use"):
            server.VLLMServer.available_port(host, occupied_port)


@pytest.fixture
def local_server(checkpoint, monkeypatch):
    real_popen = subprocess.Popen
    real_find_spec = importlib.util.find_spec
    commands = []
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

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
        server_port = command[command.index("--port") + 1]
        first_name = command.index("--served-model-name") + 1
        names = command[first_name : first_name + 2]
        return real_popen(
            [sys.executable, str(fixture), str(checkpoint), server_port, *names], **kwargs
        )

    monkeypatch.setattr(server.subprocess, "Popen", launch)
    monkeypatch.setattr(
        server.importlib.util,
        "find_spec",
        lambda name: object() if name == "vllm" else real_find_spec(name),
    )
    return commands, port


@pytest.mark.parametrize("explicit_port", [False, True])
def test_local_reflector_owns_generation_server(local_server, monkeypatch, explicit_port):
    optim = pytest.importorskip("social_jev.optim")
    commands, port = local_server
    settings = {"port": port} if explicit_port else {}
    connect = Mock(return_value=optim.Reflector(Mock()))
    monkeypatch.setattr(optim.Reflector, "from_endpoint", connect)
    reflector = optim.Reflector.from_pretrained("Qwen/Qwen3.5-9B", **settings)
    try:
        command = commands[0]
        bound_port = int(command[command.index("--port") + 1])
        if explicit_port:
            assert bound_port == port
        assert command[command.index("--served-model-name") + 1] == "Qwen/Qwen3.5-9B"
        assert "--io-processor-plugin" not in command
        assert "--pooler-config" not in command
        connect.assert_called_once_with(
            f"http://127.0.0.1:{bound_port}/v1", model="Qwen/Qwen3.5-9B", api_key=None, mode=None
        )
    finally:
        reflector.stop()
    assert reflector.server.process.poll() is not None


def test_failed_reflector_connection_stops_the_server(monkeypatch):
    optim = pytest.importorskip("social_jev.optim")
    launched = Mock()
    monkeypatch.setattr(server, "VLLMServer", Mock(return_value=launched))
    monkeypatch.setattr(optim.Reflector, "from_endpoint", Mock(side_effect=ConnectionError))
    with pytest.raises(ConnectionError):
        optim.Reflector.from_pretrained("Qwen/Qwen3.5-9B")
    launched.stop.assert_called_once_with()


@pytest.mark.parametrize("explicit_address", [False, True])
def test_async_requests_keep_loop_responsive_and_stop_owned_server(  # noqa: PLR0915 -- Exercise one complete serving lifecycle.
    checkpoint, monkeypatch, explicit_address, local_server
):
    commands, port = local_server
    monkeypatch.setattr("social_jev.vllm.resolve_attention_backend", lambda _: "flex")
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
        splitting_strategy="option",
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
        oversized = Request(state="S " * 256, queries=request.queries)
        with pytest.raises(ValueError, match="exceeding model capacity of 256"):
            model.query(oversized)
        assert model.query(request) == expected
        assert model.query([]) == []
        entered.clear()
        release.clear()
        asyncio.run(concurrent())
        assert model.engine.server.process.poll() is not None
        assert not model.engine.queue.thread.is_alive()
        assert model.engine.client.session.closed
        command = commands[0]
        assert command[command.index("--tensor-parallel-size") + 1] == "4"
        assert command[command.index("--pipeline-parallel-size") + 1] == "2"
        server_port = int(command[command.index("--port") + 1])
        assert model.engine.url == f"http://127.0.0.1:{server_port}"
        if explicit_address:
            assert server_port == port
        assert command[command.index("--host") + 1] == (
            "0.0.0.0" if explicit_address else "127.0.0.1"
        )
        assert command[command.index("--served-model-name") + 1] == "social-jev"
        assert ("--gpu-memory-utilization" in command) is explicit_address
        assert ("--no-enable-prefix-caching" in command) is explicit_address
        assert ("--no-enable-chunked-prefill" in command) is explicit_address
        assert "--async-scheduling" in command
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


def test_readiness_rejects_another_server_with_the_same_model(monkeypatch):
    launched = server.VLLMServer.__new__(server.VLLMServer)
    launched.process = Mock()
    launched.process.poll.return_value = None
    launched.url = "http://127.0.0.1:8000"
    launched.startup_alias = "social-jev-new"
    response = Mock(status=200)
    response.read.return_value = b'{"data":[{"id":"social-jev"},{"id":"social-jev-old"}]}'
    connection = Mock()
    connection.getresponse.return_value = response
    monkeypatch.setattr(server, "HTTPConnection", Mock(return_value=connection))
    with pytest.raises(RuntimeError, match="Another server"):
        launched.wait_until_ready("127.0.0.1", 8000)


def load_pooling_plugin(monkeypatch, backend):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))

    class IOProcessor:
        def __init__(self, config, renderer):
            self.vllm_config = config
            self.renderer = renderer

    class PoolingParams(SimpleNamespace):
        def verify(self, model_config):
            self.verified_config = model_config

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(PoolingParams=PoolingParams))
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
    return getattr(importlib.import_module(module), name)(
        SimpleNamespace(model_config=config), None
    )


def score_state_batch(plugin, states, prompts):
    config = plugin.vllm_config.model_config
    backend = plugin.backend
    params = plugin.merge_pooling_params()
    assert params.task == "embed"
    params.verify(config)
    results = []
    for sample, prompt, state_params in zip(states, prompts, params, strict=True):
        assert state_params.verified_config is config
        assert state_params.extra_kwargs == state_pooling_params(sample, backend).extra_kwargs
        if backend == "fa4":
            assert state_params.extra_kwargs["attention_layout"]["block_shape"] == (256, 128)
        ids = prompt["prompt_token_ids"]
        scores = torch.tensor([ids[i] for i in state_params.extra_kwargs["option_positions"]])
        results.append(SimpleNamespace(outputs=SimpleNamespace(data=scores)))
    return plugin.post_process(results)


@pytest.mark.parametrize("backend", ["flex", "fa3", "fa4"])
def test_http_and_local_state_inputs_match(monkeypatch, backend):
    plugin = load_pooling_plugin(monkeypatch, backend)
    samples = [
        TokenizedSample([10, 11, 12, 13], [0, 1, 2, 3], ["state", "query", "option", "option"]),
        TokenizedSample(
            [20, 21, 22, 23, 24, 25, 26],
            [0, 1, 2, 3, 4, 5, 6],
            ["state", "query", "option", "option", "query", "option", "option"],
        ),
    ]
    valid_state = {
        "ids": samples[0].ids,
        "roles": samples[0].roles,
        "message_boundaries": [0, 1, 2, 3],
    }
    with pytest.raises(ValueError, match="boundaries"):
        plugin.parse_data([valid_state, {**valid_state, "message_boundaries": [0, 1, 5, 3]}])

    batch_sizes = []
    full_batch_ready = asyncio.Event()
    last_batch_finished = asyncio.Event()

    async def pooling(request):
        assert request.url.path == "/pooling"
        body = await request.json()
        assert body["task"] == "plugin"
        assert all(set(state) == {"ids", "message_boundaries", "roles"} for state in body["data"])
        states = plugin.parse_data(body["data"])
        batch_sizes.append(len(states))

        # The last state finishes first, between the two plugin calls for the full batch.
        if len(states) == 1:
            await full_batch_ready.wait()
        prompts = plugin.pre_process(states)
        if len(states) == 64:
            full_batch_ready.set()
            await last_batch_finished.wait()

        response = web.json_response({"data": score_state_batch(plugin, states, prompts)})
        if len(states) == 1:
            last_batch_finished.set()
        return response

    async def run():
        client = submission_server("state")
        app = web.Application()
        app.router.add_post("/pooling", pooling)
        async with test_utils.TestServer(app) as service:
            client.client = HttpClient(str(service.make_url("/")))
            try:
                expected_scores = [12, 13, 22, 23, 25, 26]
                assert await submit_prompts(client, samples) == expected_scores
                assert batch_sizes == [2]
                batch_sizes.clear()

                inputs = samples * 32 + samples[:1]
                async with asyncio.timeout(5):
                    scores = await submit_prompts(client, inputs)
                assert sorted(batch_sizes) == [1, 64]
                assert scores == expected_scores * 32 + [12, 13]
            finally:
                await client.client.close()

    asyncio.run(run())


def prompt_batches(engine, prompts):
    source = iter(prompts)
    parent = Mock()
    parent.next.side_effect = lambda: next(source, None)
    config = engine.queue.inference_config
    return CollateStep(
        parent,
        batch_size=config.submission_batch_size,
        batch_type=PromptBatch,
        max_tokens=config.max_outstanding_tokens,
    )


async def submit_prompts(engine, prompts):
    submission_batches = engine.prepare_submissions(prompt_batches(engine, prompts))
    return [
        score
        async for scores in engine.queue.ordered_results(submission_batches)
        for score in scores
    ]


def submission_server(strategy="option"):
    client = server.OnlineVLLM.__new__(server.OnlineVLLM)
    client.splitting_strategy = strategy
    config = InferenceEngine.Config.from_environment(server.OnlineVLLM.submission_settings)
    client.queue = InferenceQueue(config, submit_fn=client.submit_prompts)
    return client


def prompt_with_length(token_id, length=4):
    return TokenizedSample(
        [token_id] * length,
        [length - 4, length - 3, length - 2, length - 1],
        ["state", "query", "option", "option"],
    )


@pytest.mark.parametrize("strategy", ["option", "state"])
def test_http_batches_refill_before_the_first_response(monkeypatch, strategy):
    monkeypatch.setenv("SOCIAL_JEV_MAX_CONCURRENT_SUBMISSIONS", "2")
    client = submission_server(strategy)
    batch_sizes = []
    last_batch_started = asyncio.Event()

    async def request(method, path, *, body):
        assert (method, path) == ("POST", "pooling")
        payload = json.loads(body)
        if strategy == "state":
            ids = [state["ids"] for state in payload["data"]]
        else:
            ids = payload["input"]
        batch_sizes.append(len(ids))
        if ids[0][0] == 0:
            await last_batch_started.wait()
        if ids[0][0] == 128:
            last_batch_started.set()
        if strategy == "state":
            scores = [token for prompt in ids for token in prompt[-2:]]
        else:
            scores = [{"index": i, "data": [prompt[-1]]} for i, prompt in enumerate(ids)]
            scores.reverse()
        return json.dumps({"data": scores}).encode()

    client.client = SimpleNamespace(request=request)
    inputs = [prompt_with_length(i) for i in range(130)]
    scores = asyncio.run(asyncio.wait_for(submit_prompts(client, inputs), timeout=5))
    assert batch_sizes == [64, 64, 2]
    scores_per_prompt = 2 if strategy == "state" else 1
    assert scores == [i for i in range(130) for _ in range(scores_per_prompt)]


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("TOKENIZATION_BATCH_SIZE", "0"),
        ("SUBMISSION_BATCH_SIZE", "0"),
        ("MAX_CONCURRENT_SUBMISSIONS", "-1"),
        ("MAX_OUTSTANDING_TOKENS", "invalid"),
        ("MAX_OUTSTANDING_PROMPTS", "0"),
        ("RESULT_BUFFER_FACTOR", "0"),
    ],
)
def test_invalid_http_limits_fail_before_server_startup(monkeypatch, setting, value):
    name = f"SOCIAL_JEV_{setting}"
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        SocialJev.from_pretrained("unused", backend="vllm", serve=True, attention_backend="flex")


def test_preparation_limits_are_resolved_once(monkeypatch):
    monkeypatch.setenv("SOCIAL_JEV_TOKENIZATION_BATCH_SIZE", "11")
    monkeypatch.setenv("SOCIAL_JEV_SUBMISSION_BATCH_SIZE", "6")
    monkeypatch.setenv("SOCIAL_JEV_MAX_OUTSTANDING_PROMPTS", "4")
    config = InferenceEngine.Config.from_environment(server.OnlineVLLM.submission_settings)
    monkeypatch.setenv("SOCIAL_JEV_SUBMISSION_BATCH_SIZE", "2")
    assert config.submission_batch_size == 4
    assert config.tokenization_batch_size == 11
    assert config.max_concurrent_submissions == 32
    assert config.max_outstanding_tokens == 2**21
    assert (
        InferenceEngine.Config.from_environment(
            server.OnlineVLLM.submission_settings
        ).submission_batch_size
        == 2
    )


def test_queue_requires_a_submission_or_prompt_limit():
    with pytest.raises(ValueError, match="max_concurrent_submissions or max_outstanding_prompts"):
        InferenceEngine.Config()


def test_http_batches_preserve_whole_prompts(monkeypatch):
    monkeypatch.setenv("SOCIAL_JEV_SUBMISSION_BATCH_SIZE", "2")
    monkeypatch.setenv("SOCIAL_JEV_MAX_OUTSTANDING_TOKENS", "12")
    client = submission_server()
    inputs = [prompt_with_length(i, length) for i, length in enumerate([4, 4, 4, 9, 13, 5, 7])]
    submissions = [
        submission
        for batch in client.prepare_submissions(prompt_batches(client, inputs))
        for submission in batch
    ]
    assert [submission.token_count for submission in submissions] == [8, 4, 9, 13, 12]
    assert [sample for submission in submissions for sample in submission.payload] == inputs


@pytest.mark.parametrize(("concurrency", "budget"), [(2, 100), (4, 8)])
def test_concurrent_calls_share_http_limits(monkeypatch, concurrency, budget):
    monkeypatch.setenv("SOCIAL_JEV_MAX_CONCURRENT_SUBMISSIONS", str(concurrency))
    monkeypatch.setenv("SOCIAL_JEV_MAX_OUTSTANDING_TOKENS", str(budget))
    client = submission_server()
    active_requests = 0
    peak_requests = 0
    two_active = asyncio.Event()

    async def submit(inputs):
        nonlocal active_requests, peak_requests
        active_requests += 1
        peak_requests = max(peak_requests, active_requests)
        if active_requests == 2:
            two_active.set()
        await two_active.wait()
        await asyncio.sleep(0)
        active_requests -= 1
        return [inputs[0].ids[0]]

    async def run():
        client.submit_options = submit
        calls = [submit_prompts(client, [prompt_with_length(i)]) for i in range(6)]
        async with asyncio.timeout(5):
            return await asyncio.gather(*calls)

    assert asyncio.run(run()) == [[i] for i in range(6)]
    assert peak_requests == 2


@pytest.mark.parametrize("cancel", [True, False], ids=["cancelled", "failed"])
def test_http_capacity_released_after_interruption(monkeypatch, cancel):
    monkeypatch.setenv("SOCIAL_JEV_MAX_CONCURRENT_SUBMISSIONS", "1")
    monkeypatch.setenv("SOCIAL_JEV_MAX_OUTSTANDING_TOKENS", "4")
    client = submission_server()
    started = asyncio.Event()

    async def submit(inputs):
        if not started.is_set():
            started.set()
            if cancel:
                await asyncio.Event().wait()
            raise ConnectionError
        return [inputs[0].ids[0]]

    async def run():
        client.submit_options = submit
        inputs = [prompt_with_length(1, 5)]
        task = asyncio.create_task(submit_prompts(client, inputs))
        await started.wait()
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(ConnectionError):
                await task
        assert await submit_prompts(client, inputs) == [1]

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_cancelled_submission_stops_only_its_own_call(monkeypatch):
    monkeypatch.setenv("SOCIAL_JEV_SUBMISSION_BATCH_SIZE", "1")
    monkeypatch.setenv("SOCIAL_JEV_MAX_CONCURRENT_SUBMISSIONS", "3")
    engine = submission_server()
    other_call_started = asyncio.Event()
    finish_other_call = asyncio.Event()

    async def submit(prompts):
        prompt_id = prompts[0].ids[0]
        if prompt_id == 0:
            await asyncio.Event().wait()
        if prompt_id == 1:
            await other_call_started.wait()
            raise asyncio.CancelledError
        other_call_started.set()
        await finish_other_call.wait()
        return [prompt_id]

    async def run():
        engine.submit_options = submit
        other_call = asyncio.create_task(submit_prompts(engine, [prompt_with_length(2)]))
        async with asyncio.timeout(5):
            with pytest.raises(asyncio.CancelledError):
                await submit_prompts(engine, [prompt_with_length(0), prompt_with_length(1)])
            finish_other_call.set()
            assert await other_call == [2]
            assert engine.queue.outstanding_tokens == 0

    asyncio.run(run())


def test_partial_posts_share_the_prompt_budget(monkeypatch):
    monkeypatch.setenv("SOCIAL_JEV_MAX_OUTSTANDING_PROMPTS", "3")
    engine = submission_server()
    prompts = [prompt_with_length(i) for i in range(5)]
    assert [
        submission.prompt_count
        for batch in engine.prepare_submissions(prompt_batches(engine, prompts))
        for submission in batch
    ] == [3, 2]
    both_running = asyncio.Event()
    active = []

    async def submit(batch):
        active.append(engine.queue.outstanding_prompts)
        if len(active) == 2:
            both_running.set()
        await both_running.wait()
        return [prompt.ids[0] for prompt in batch]

    async def run():
        engine.submit_options = submit
        async with asyncio.timeout(5):
            await asyncio.gather(
                submit_prompts(engine, prompts[:2]), submit_prompts(engine, prompts[2:3])
            )
        assert max(active) == 3
        assert engine.queue.outstanding_prompts == 0

    asyncio.run(run())


@pytest.mark.parametrize("strategy", ["option", "state"])
def test_preparation_and_decoding_overlap_http(monkeypatch, strategy):  # noqa: C901 -- Coordinate both ends of one pipeline.
    monkeypatch.setenv("SOCIAL_JEV_SUBMISSION_BATCH_SIZE", "2")
    client = submission_server(strategy)
    first_post = threading.Event()
    allow_last_response = asyncio.Event()
    requests = [
        Request(state="S", queries=[Query(text="Q", options=options)])
        for options in (["A", "B"], ["A", "B", "C"], ["A", "B"])
    ]
    scores = [0, 1, 2, 1, 0, 0, 1]

    def prompts():
        for index in range(3 if strategy == "state" else 7):
            if index == 2:
                assert first_post.wait(timeout=5)
            yield prompt_with_length(index)

    async def submit(batch):
        start = batch[0].ids[0]
        if start == 0:
            first_post.set()
        else:
            await allow_last_response.wait()
        if strategy == "state":
            return scores[:5] if start == 0 else scores[5:]
        return scores[start : start + len(batch)]

    async def run():
        client.submit_options = client.submit_states = submit
        encoded = EncodedRequests(prompt_batches(client, prompts()), requests)
        async with asyncio.timeout(10):
            client.queue.loop = asyncio.get_running_loop()
            results = Processor.__new__(Processor).adecode(client.aprocess(encoded.inputs), encoded)
            first = await anext(results)
            assert first[0].choice == "B"
            allow_last_response.set()
            assert [answers[0].choice async for answers in results] == ["A", "B"]

    asyncio.run(run())


@pytest.mark.parametrize("strategy", ["state", "option"])
def test_streaming_from_one_shot_inputs(checkpoint, monkeypatch, strategy):
    monkeypatch.setenv("SOCIAL_JEV_SUBMISSION_BATCH_SIZE", "3")
    monkeypatch.setenv("SOCIAL_JEV_MAX_CONCURRENT_SUBMISSIONS", "2")
    client = submission_server(strategy)
    client.queue.start()
    processor = Processor(
        PreTrainedTokenizerFast.from_pretrained(checkpoint),
        inference_config=client.queue.inference_config,
        splitting_strategy=strategy,
    )
    model = SocialJev(processor, client)
    request = Request(state="S", queries=[Query(text="Q", options=["A", "B"])])
    consumed = []

    def source():
        for index in range(257):
            consumed.append(index)
            yield request

    async def submit(batch):
        return [0.0] * len(batch) * (2 if strategy == "state" else 1)

    async def run():
        results = model.aquery(source(), streaming=True)
        first = await anext(results)
        assert first[0].choice == "A"
        assert len(consumed) < 257
        assert [row async for row in results] == [first] * 256
        assert await model.aquery(iter([request])) == [first]

    client.submit_states = client.submit_options = submit
    try:
        results = model.query(source(), streaming=True)
        assert not consumed
        first = next(results)
        assert len(consumed) < 257
        assert list(results) == [first] * 256
        assert model.query(iter([request])) == [first]
        consumed.clear()
        asyncio.run(run())
    finally:
        client.queue.stop_event_loop()


def test_cancel_stream_releases_http_capacity(checkpoint, monkeypatch):
    monkeypatch.setenv("SOCIAL_JEV_MAX_CONCURRENT_SUBMISSIONS", "1")
    client = submission_server("option")
    processor = Processor(
        PreTrainedTokenizerFast.from_pretrained(checkpoint),
        inference_config=client.queue.inference_config,
    )
    model = SocialJev(processor, client)
    request = Request(state="S", queries=[Query(text="Q", options=["A", "B"])])
    submission_started = asyncio.Event()
    submission_stopped = asyncio.Event()

    async def submit(_batch):
        submission_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            submission_stopped.set()

    async def run():
        client.queue.loop = asyncio.get_running_loop()
        client.submit_options = submit
        async with asyncio.timeout(5):
            stream = model.aquery(request, streaming=True)
            task = asyncio.ensure_future(anext(stream))
            await submission_started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await submission_stopped.wait()
            assert client.queue.outstanding_tokens == 0

    asyncio.run(run())


def test_online_shutdown_drains_pending_submissions_before_closing_http(monkeypatch):
    monkeypatch.setenv("SOCIAL_JEV_SUBMISSION_BATCH_SIZE", "1")
    client = submission_server()
    client.queue.start()
    second_started = asyncio.Event()
    events = []

    async def submit(batch):
        if batch[0].ids[0] == 1:
            await asyncio.wait_for(second_started.wait(), timeout=5)
            return [1.0]
        second_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            events.append("cancel")

    async def close():
        events.append("close")

    client.submit_options = submit
    client.server = SimpleNamespace(stop=lambda: events.append("stop"))
    client.client = SimpleNamespace(close=close)
    scores = client.process(prompt_batches(client, [prompt_with_length(1), prompt_with_length(2)]))
    try:
        assert next(scores) == 1.0
    finally:
        client.stop()
    assert events == ["cancel", "close", "stop"]
    assert not client.queue.thread.is_alive()
    assert client.queue.outstanding_submissions == 0
    with pytest.raises(RuntimeError, match="stopped"):
        next(scores)


def test_pooling_checks_the_resolved_context_limit_before_building_layouts(monkeypatch):
    plugin = load_pooling_plugin(monkeypatch, "flex")
    sample = plugin.parse_state(prompt_with_length(1, 256).to_dict())
    assert len(sample) == 256
    with pytest.raises(ValueError, match=r"257 tokens.*256"):
        plugin.parse_state(prompt_with_length(1, 257).to_dict())

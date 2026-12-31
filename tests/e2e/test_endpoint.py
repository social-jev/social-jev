"""The public client and shared HTTP server, without renting compute."""

import asyncio
import gc
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import aiohttp
import cloudpickle
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi import Request as HttpRequest
from fastapi.responses import PlainTextResponse, RedirectResponse
from fastapi.testclient import TestClient

from social_jev import Query, Request, SocialJev
from social_jev.engine import InferenceEngine
from social_jev.exceptions import (
    ConfigurationError,
    DeploymentError,
    InferenceError,
    InvalidRequestError,
    SocialJevError,
    combine_failures,
)
from social_jev.http import HttpClient
from social_jev.integrations.core import (
    ComputeProvider,
    RemoteInferenceClient,
    RemoteInferenceServer,
)
from social_jev.integrations.utils import (
    authentication_token_path,
    load_authentication_token,
    save_authentication_token,
)
from social_jev.queue import InferenceQueue, Submission


@pytest.fixture
def serve_locally(monkeypatch):
    """Only the destination changes. The client sends real HTTP to the local app."""
    monkeypatch.setenv("no_proxy", "127.0.0.1,endpoint.test")
    session = aiohttp.ClientSession
    servers = []

    def start(app, *, lifespan="on"):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/"
        server = uvicorn.Server(uvicorn.Config(app, lifespan=lifespan, log_level="error"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        servers.append((server, thread))
        thread.start()

        def connect(*, base_url, **kwargs):
            assert base_url == "https://endpoint.test/"
            return session(base_url=url, **kwargs)

        monkeypatch.setattr(aiohttp, "ClientSession", connect)

    yield start
    for server, thread in servers:
        server.should_exit = True
        thread.join(timeout=5)


async def check_query_modes(client, requests, expected):
    results = await client.aquery(iter(requests))
    assert results == expected
    assert list(client.query(iter(requests), streaming=True)) == expected
    assert [row async for row in client.aquery(requests, streaming=True)] == expected


@pytest.fixture
def local_endpoint(monkeypatch, tmp_path, capsys, serve_locally):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    shutdown = Mock()

    class LocalEndpoint(ComputeProvider):
        def submit_function(self, serialized_call):
            raise NotImplementedError

        def deploy_endpoint(self, serialized_call, token, *, startup):
            del startup
            server = RemoteInferenceServer(serialized_call, token, shutdown)

            @server.app.middleware("http")
            async def check_readiness(request, call_next):
                if request.url.path == "/ready":
                    assert load_authentication_token("https://endpoint.test")
                    assert "Endpoint ready:" not in capsys.readouterr().out
                return await call_next(request)

            serve_locally(server.app)
            return "https://endpoint.test"

    return LocalEndpoint(), shutdown


def test_endpoint_decorator_queries_and_evaluation_match_local_model(
    checkpoint, capsys, local_endpoint
):
    local = SocialJev.from_pretrained(checkpoint)
    query = Query(text="Q", options=["A", "B"])
    requests = [Request(state="S", queries=[query, query]), Request(state="R", queries=[query])]

    expected = local.query(requests)
    asyncio.run(check_query_modes(local, requests, expected))
    local.stop()
    provider, shutdown = local_endpoint

    @provider.endpoint()
    def load_model(path):
        return SocialJev.from_pretrained(path)

    model = load_model(checkpoint)
    assert "Endpoint ready: https://endpoint.test" in capsys.readouterr().out
    assert model.query(requests) == expected
    asyncio.run(check_query_modes(model, requests, expected))
    assert model.evaluate(data=[{"state": "S", "label": 0}], queries=query).scores == {
        "accuracy": float(expected[0][0].choice == "A")
    }
    assert model.endpoint == "https://endpoint.test"
    another_client = SocialJev.from_endpoint(model.endpoint)
    assert another_client.query(requests) == expected
    another_client.engine.close()
    assert load_authentication_token(model.endpoint)
    shutdown.assert_not_called()
    model.stop()
    model.stop()
    shutdown.assert_called_once()
    assert load_authentication_token(model.endpoint)


def test_deployed_reflector_preserves_optimization_settings_and_reconnects(local_endpoint):
    pytest.importorskip("async_gepa")
    from social_jev.optim import Reflector  # noqa: PLC0415

    provider, shutdown = local_endpoint

    @provider.endpoint()
    def load_reflector():
        def create(*, response_model, messages, context, temperature, max_retries):
            assert messages == [{"role": "user", "content": 'Rewrite ["feedback"]'}]
            assert temperature == 0.2
            assert max_retries == 2
            assert context == {"option_count": 2}
            return response_model.model_validate(
                {"text": "Improved", "options": ["A", "B"]}, context=context
            )

        return Reflector(Mock(create=create))

    reflector = load_reflector()
    assert type(reflector) is Reflector
    assert reflector.endpoint == "https://endpoint.test"
    reflector.bind_reflection_prompt_template("Rewrite <side_info>")
    reflector.bind_lm_kwargs({"temperature": 0.2})
    candidate = {"query": Query("Original", ["A", "B"]).model_dump_json()}
    proposal, strategy = reflector.reflect(candidate, {"query": ["feedback"]}, ["query"])
    assert strategy is reflector
    assert Query.model_validate_json(proposal.new_texts["query"]) == Query("Improved", ["A", "B"])
    reflector.client.close()
    shutdown.assert_not_called()

    reconnected = Reflector.from_endpoint(reflector.endpoint + "/")
    assert type(reconnected) is Reflector
    assert reconnected.endpoint == reflector.endpoint
    reconnected.stop()
    reconnected.stop()
    shutdown.assert_called_once()
    with pytest.raises(InferenceError, match="stopped"):
        reconnected.reflect(candidate, {"query": []}, ["query"])


def test_reflector_rejects_overrides_to_server_credentials():
    server = RemoteInferenceServer(b"", "secret", Mock())
    server.reflector = Mock()
    with_headers = {"extra_headers": {"Authorization": "other"}}
    client = TestClient(server.app, headers={"X-Api-Key": "secret"})
    response = client.post(
        "/reflect", json={"prompt": "Q", "option_count": 2, "generation_options": with_headers}
    )
    assert response.status_code == 422
    server.reflector.request_revision.assert_not_called()


@pytest.mark.parametrize(
    ("path", "method"),
    [("/ready", "GET"), ("/query", "POST"), ("/reflect", "POST"), ("/stop", "POST")],
)
@pytest.mark.parametrize("token", [None, "wrong"])
def test_all_routes_require_authentication(checkpoint, path, method, token):
    server = RemoteInferenceServer(
        cloudpickle.dumps((SocialJev.from_pretrained, (checkpoint,), {})), "secret", Mock()
    )
    with TestClient(server.app) as client:
        headers = {} if token is None else {"X-Api-Key": token}
        response = client.request(method, path, headers=headers, json=[])
        assert response.status_code == 401
        assert response.headers["content-type"] == "application/json"
        assert "Social-Jev-Error" not in response.headers
        assert server.stopping is False


@pytest.mark.parametrize(("requests", "status"), [([], 200), ([{}], 422)])
def test_query_results_and_schema_validation_use_json(requests, status):
    server = RemoteInferenceServer(b"", "secret", Mock())
    server.model = Mock(aquery=AsyncMock(return_value=[]))
    client = TestClient(server.app, headers={"X-Api-Key": "secret"})
    response = client.post("/query", json=requests)
    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    assert "Social-Jev-Error" not in response.headers


@pytest.mark.parametrize(
    ("failure", "status", "error_name", "message"),
    [
        (SocialJevError("two failures"), 500, "SocialJevError", "two failures"),
        (InvalidRequestError("too long"), 422, "InvalidRequestError", "too long"),
        (ConfigurationError("invalid settings"), 500, "ConfigurationError", "invalid settings"),
        (InferenceError("missing scores"), 500, "InferenceError", "missing scores"),
        (DeploymentError("unavailable"), 500, "DeploymentError", "unavailable"),
        (
            ValueError("private text"),
            500,
            "InferenceError",
            "Remote inference failed. Check the deployment logs.",
        ),
    ],
)
def test_query_error_response(failure, status, error_name, message):
    server = RemoteInferenceServer(b"", "secret", Mock())
    server.model = Mock(aquery=AsyncMock(side_effect=failure))
    client = TestClient(server.app, headers={"X-Api-Key": "secret"}, raise_server_exceptions=False)
    response = client.post("/query", json=[])
    assert response.status_code == status
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.headers["Social-Jev-Error"] == error_name
    assert response.content == message.encode("utf-8")


def test_remote_prompt_length_error_matches_local_inference(checkpoint, serve_locally):
    reason = "exceeding model capacity of 256"
    server = RemoteInferenceServer(b"", "secret", Mock())
    server.model = SocialJev.from_pretrained(checkpoint)
    serve_locally(server.app, lifespan="off")
    remote = SocialJev.from_endpoint("https://endpoint.test", token="secret")
    request = Request(state="S " * 256, queries=[Query(text="Q", options=["A", "B"])])
    try:
        with pytest.raises(InvalidRequestError, match=reason) as local_error:
            server.model.query(request)
        with pytest.raises(InvalidRequestError, match=reason) as sync_error:
            remote.query(request)
        with pytest.raises(InvalidRequestError, match=reason) as async_error:
            asyncio.run(remote.aquery(request))
        assert str(sync_error.value) == str(async_error.value) == str(local_error.value)
        with pytest.raises(InvalidRequestError, match=reason):
            next(remote.query(request, streaming=True))
        with pytest.raises(InvalidRequestError, match=reason):
            asyncio.run(anext(remote.aquery(request, streaming=True)))
        valid = Request(state="S", queries=request.queries)
        assert remote.query(valid) == server.model.query(valid)
    finally:
        remote.engine.close()
        server.model.stop()


def test_unexpected_server_exception_keeps_private_details_out_of_response(serve_locally):
    server = RemoteInferenceServer(b"", "secret", Mock())
    server.model = Mock(aquery=AsyncMock(side_effect=ValueError("private document text")))
    serve_locally(server.app, lifespan="off")
    remote = SocialJev.from_endpoint("https://endpoint.test", token="secret")
    try:
        with pytest.raises(InferenceError, match="deployment logs") as error:
            remote.query(Request(state="S", queries=[Query(text="Q", options=["A", "B"])]))
        assert "private document text" not in str(error.value)
    finally:
        remote.engine.close()


def test_unknown_exception_header_preserves_the_http_failure(serve_locally):
    app = FastAPI()

    @app.post("/query")
    async def query():
        return PlainTextResponse(
            "unknown", status_code=500, headers={"Social-Jev-Error": "KeyError"}
        )

    serve_locally(app)
    remote = SocialJev.from_endpoint("https://endpoint.test", token="secret")
    try:
        with pytest.raises(aiohttp.ClientResponseError, match="500"):
            remote.query(Request(state="S", queries=[Query(text="Q", options=["A", "B"])]))
    finally:
        remote.engine.close()


def test_remote_queries_do_not_follow_redirects(serve_locally):
    app = FastAPI()

    @app.post("/query")
    async def redirect():
        return RedirectResponse("/elsewhere")

    serve_locally(app)
    client = RemoteInferenceClient("https://endpoint.test", "token")
    try:
        with pytest.raises(aiohttp.ClientResponseError, match="307"):
            list(client.query([Request(state="S", queries=[Query(text="Q", options=["A", "B"])])]))
    finally:
        client.close()


def test_endpoint_rejects_an_unrelated_object_with_aquery():
    def load_model():
        return SimpleNamespace(aquery=None)

    server = RemoteInferenceServer(cloudpickle.dumps((load_model, (), {})), "token", Mock())
    with (
        pytest.raises(DeploymentError, match="SocialJev model or a Reflector"),
        TestClient(server.app),
    ):
        pytest.fail("The endpoint accepted an invalid model")


@pytest.mark.parametrize("model_type", ["social-jev", "reflector"])
def test_endpoint_rejects_an_existing_deployment_without_stopping_it(monkeypatch, model_type):
    model = (
        SocialJev
        if model_type == "social-jev"
        else pytest.importorskip("social_jev.optim").Reflector
    )
    client = Mock(endpoint="https://existing.test")
    monkeypatch.setattr(
        "social_jev.integrations.core.RemoteInferenceClient", Mock(return_value=client)
    )
    call = cloudpickle.dumps((model.from_endpoint, (client.endpoint,), {}))
    server = RemoteInferenceServer(call, "token", Mock())
    with pytest.raises(DeploymentError, match="already deployed"), TestClient(server.app):
        pytest.fail("The endpoint accepted an existing deployment")
    client.stop.assert_not_called()


def test_async_requests_overlap_and_keep_their_order(serve_locally):
    from social_jev.types import QueryResult  # noqa: PLC0415

    class AsyncEngine:
        active = 0
        peak = 0

        async def aquery(self, requests):
            self.active += 1
            self.peak = max(self.peak, self.active)
            await asyncio.sleep(0.01)
            self.active -= 1
            for request in requests:
                yield [QueryResult(choice=request.state, probabilities={request.state: 1})]

        def stop(self):
            pass

    call = cloudpickle.dumps((SocialJev, (None, AsyncEngine()), {}))
    server = RemoteInferenceServer(call, "token", Mock())
    serve_locally(server.app)

    async def query_concurrently():
        model = SocialJev.from_endpoint("https://endpoint.test", token="token")
        requests = [
            Request(state=str(i), queries=[Query(text="Q", options=["A", "B"])]) for i in range(3)
        ]
        results = await asyncio.gather(*(model.aquery(r) for r in requests))
        assert [result[0][0].choice for result in results] == ["0", "1", "2"]
        assert isinstance(server.model, SocialJev)
        assert server.model.engine.peak == 3
        streamed = [result async for result in model.aquery(iter(requests), streaming=True)]
        assert streamed == results[0] + results[1] + results[2]
        assert list(model.query(iter(requests), streaming=True)) == streamed
        model.engine.close()

    asyncio.run(query_concurrently())


@pytest.mark.parametrize("request_accepted", [False, True])
def test_client_transport_failure_keeps_shutdown_unconfirmed(
    monkeypatch, tmp_path, request_accepted
):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    save_authentication_token("https://endpoint.test", "token")

    server = RemoteInferenceServer(b"", "token", Mock())

    async def disconnect(_self, _method, path, **_kwargs):
        if path == "stop" and request_accepted:
            await server.stop()
        message = "connection lost"
        raise aiohttp.ClientConnectionError(message)

    monkeypatch.setattr(HttpClient, "request", disconnect)
    client = RemoteInferenceClient("https://endpoint.test", "token")
    try:
        with pytest.raises(aiohttp.ClientConnectionError, match="connection lost"):
            list(client.query([Request(state="S", queries=[Query(text="Q", options=["A", "B"])])]))
        with pytest.raises(aiohttp.ClientConnectionError, match="connection lost"):
            client.stop()
        assert client.shutdown_requested is False
        assert server.stopping is request_accepted
        assert load_authentication_token(client.endpoint) == "token"
    finally:
        client.close()


def test_credentials_are_private_and_scoped_to_endpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(
            executor.map(
                save_authentication_token,
                ["https://one.test/", "https://two.test"],
                ["first", "second"],
            )
        )
    assert load_authentication_token("https://one.test") == "first"
    assert load_authentication_token("https://two.test/") == "second"
    with pytest.raises(ValueError, match="No cached token"):
        load_authentication_token("https://unrelated.test")
    files = list((tmp_path / ".social-jev/endpoints").iterdir())
    assert len(files) == 2
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in files)


def test_client_rejects_unencrypted_endpoint():
    with pytest.raises(ConfigurationError, match="HTTPS"):
        SocialJev.from_endpoint("http://remote.test", token="secret")


def test_server_exits_after_stop_request(checkpoint):
    import multiprocessing  # noqa: PLC0415

    from social_jev.integrations.core import serve_endpoint  # noqa: PLC0415

    with socket.socket() as available_port:
        available_port.bind(("127.0.0.1", 0))
        port = available_port.getsockname()[1]
    factory = cloudpickle.dumps((SocialJev.from_pretrained, (checkpoint,), {}))
    process = multiprocessing.get_context("spawn").Process(
        target=serve_endpoint,
        args=(factory, "token"),
        kwargs={"host": "127.0.0.1", "port": port},
    )

    async def stop_when_ready():
        client = HttpClient(f"http://127.0.0.1:{port}", headers={"X-Api-Key": "token"})
        try:
            async with asyncio.timeout(30):
                while True:
                    try:
                        await client.request("GET", "ready")
                        break
                    except aiohttp.ClientConnectionError:
                        assert process.is_alive()
                        await asyncio.sleep(0.05)
            await client.request("POST", "stop", expected_status=202)
        finally:
            await client.close()

    process.start()
    try:
        asyncio.run(stop_when_ready())
        process.join(timeout=10)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
        process.close()


@pytest.mark.parametrize("failure", [None, RuntimeError("not ready"), KeyboardInterrupt()])
def test_endpoint_startup_rolls_back_until_ready(monkeypatch, tmp_path, failure):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cleanup = Mock()

    class Provider(ComputeProvider):
        def submit_function(self, serialized_call):
            raise NotImplementedError

        def deploy_endpoint(self, serialized_call, token, *, startup):
            del serialized_call, token
            startup.callback(cleanup)
            return "https://startup.test"

    monkeypatch.setattr(RemoteInferenceClient, "wait_until_ready", Mock(side_effect=failure))
    if failure is None:
        model = Provider().endpoint()(lambda: None)()
        cleanup.assert_not_called()
        assert load_authentication_token(model.endpoint)
        model.engine.close()
    else:
        with pytest.raises(type(failure)):
            Provider().endpoint()(lambda: None)()
        cleanup.assert_called_once()
        assert not authentication_token_path("https://startup.test").exists()


def test_failed_provider_shutdown_preserves_token_and_can_be_retried(
    monkeypatch, tmp_path, capsys, serve_locally
):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    save_authentication_token("https://endpoint.test", "secret")
    shutdown = Mock(side_effect=[RuntimeError("provider unavailable"), None])
    server = RemoteInferenceServer(b"", "secret", shutdown)
    serve_locally(server.app, lifespan="off")
    client = RemoteInferenceClient("https://endpoint.test", "secret")
    try:
        with pytest.raises(DeploymentError, match="Retry stop"):
            client.stop()
        assert not client.shutdown_requested
        assert not server.stopping
        assert load_authentication_token(client.endpoint) == "secret"
        assert capsys.readouterr().out == ""
        client.stop()
        client.stop()
        assert shutdown.call_count == 2
        assert client.shutdown_requested
        assert load_authentication_token(client.endpoint) == "secret"
        assert capsys.readouterr().out == "Shutdown requested.\n"
    finally:
        client.close()


def test_provider_failure_does_not_exit_the_http_server(monkeypatch):
    from social_jev.integrations.core import serve_endpoint  # noqa: PLC0415

    shutdown = Mock(side_effect=[RuntimeError("provider unavailable"), None])

    class Server:
        def __init__(self, config):
            self.app = config.app
            self.should_exit = False

        def run(self):
            client = TestClient(self.app, headers={"X-Api-Key": "secret"})
            failed = client.post("/stop")
            assert failed.status_code == 503
            assert failed.headers["content-type"] == "text/plain; charset=utf-8"
            assert failed.headers["Social-Jev-Error"] == "DeploymentError"
            assert failed.content == b"Shutdown failed. Retry stop()."
            assert not self.should_exit
            ready = client.get("/ready")
            assert ready.status_code == 200
            assert ready.headers["content-type"] == "application/json"
            assert ready.json() == {"ready": True, "model_type": "social-jev"}

            accepted = client.post("/stop")
            assert accepted.status_code == 202
            assert not accepted.content
            assert "content-type" not in accepted.headers
            assert self.should_exit

    monkeypatch.setattr(uvicorn, "Server", Server)
    serve_endpoint(b"", "secret", stop_deployment=shutdown)
    assert shutdown.call_count == 2


@pytest.mark.parametrize(
    ("path", "status", "message"),
    [("/stop", 409, "Shutdown already in progress."), ("/query", 503, "Endpoint is stopping")],
)
def test_endpoint_rejects_requests_during_shutdown(path, status, message):
    server = RemoteInferenceServer(b"", "secret", Mock())
    client = TestClient(server.app, headers={"X-Api-Key": "secret"})
    assert client.post("/stop").status_code == 202
    response = client.post(path, json=[])
    assert response.status_code == status
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.headers["Social-Jev-Error"] == "DeploymentError"
    assert response.content == message.encode("utf-8")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_remote_posts_overlap_and_return_in_order(serve_locally, monkeypatch, asynchronous):
    monkeypatch.setenv("SOCIAL_JEV_SUBMISSION_BATCH_SIZE", "2")
    monkeypatch.setenv("SOCIAL_JEV_MAX_CONCURRENT_SUBMISSIONS", "2")
    app = FastAPI()
    # Only the remote engine sees tokenized prompts.
    monkeypatch.setenv("SOCIAL_JEV_TOKENIZATION_BATCH_SIZE", "unused")
    monkeypatch.setenv("SOCIAL_JEV_MAX_OUTSTANDING_TOKENS", "unused")
    final_post_started = asyncio.Event()
    received = []

    @app.post("/query")
    async def query(requests: list[Request]):
        states = [request.state for request in requests]
        received.append(states)
        if states[0] == "0":
            await asyncio.wait_for(final_post_started.wait(), timeout=5)
        if states[0] == "4":
            final_post_started.set()
        return [[{"choice": state, "probabilities": {state: 1}}] for state in states]

    serve_locally(app)
    model = SocialJev.from_endpoint("https://endpoint.test", token="token")
    requests = [
        Request(state=str(i), queries=[Query(text="Q", options=["A", "B"])]) for i in range(5)
    ]
    try:
        results = asyncio.run(model.aquery(requests)) if asynchronous else model.query(requests)
        assert [result[0].choice for result in results] == ["0", "1", "2", "3", "4"]
        assert sorted(received) == [["0", "1"], ["2", "3"], ["4"]]
    finally:
        model.engine.close()


@pytest.mark.parametrize("asynchronous", [False, True])
def test_closing_remote_iterator_cancels_pending_posts(monkeypatch, asynchronous):
    monkeypatch.setenv("SOCIAL_JEV_SUBMISSION_BATCH_SIZE", "1")
    monkeypatch.setenv("SOCIAL_JEV_MAX_CONCURRENT_SUBMISSIONS", "2")
    client = RemoteInferenceClient("https://endpoint.test", "token")
    second_post_started = asyncio.Event()
    cancelled = asyncio.Event()

    async def submit(requests):
        if requests[0].state == "first":
            await asyncio.wait_for(second_post_started.wait(), timeout=5)
            return [["first"]]
        second_post_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(client.queue, "submit_fn", submit)
    requests = [
        Request(state=state, queries=[Query(text="Q", options=["A", "B"])])
        for state in ("first", "second")
    ]

    async def first_prediction():
        predictions = client.aquery(iter(requests))
        assert await anext(predictions) == ["first"]
        await predictions.aclose()

    try:
        if asynchronous:
            asyncio.run(first_prediction())
        else:
            predictions = client.query(iter(requests))
            assert next(predictions) == ["first"]
            predictions.close()
        assert cancelled.is_set()
        assert client.queue.outstanding_submissions == 0
    finally:
        client.close()


@pytest.fixture
def remote_stream(monkeypatch):
    monkeypatch.setenv("SOCIAL_JEV_SUBMISSION_BATCH_SIZE", "1")
    model = SocialJev.from_endpoint("https://endpoint.test", token="token")
    requests = [
        Request(state=state, queries=[Query(text="Q", options=["A", "B"])])
        for state in ("first", "second", "pending")
    ]
    pending_started = asyncio.Event()
    events = []

    async def submit(batch):
        state = batch[0].state
        if state == "pending":
            pending_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                events.append("cancel")
        await asyncio.wait_for(pending_started.wait(), timeout=5)
        return [[state]]

    async def shutdown(method, path, **_kwargs):
        assert (method, path) == ("POST", "stop")
        events.append("stop")

    monkeypatch.setattr(model.engine.queue, "submit_fn", submit)
    monkeypatch.setattr(model.engine.client, "request", shutdown)

    try:
        yield model, requests, events
    finally:
        model.engine.close()


def test_remote_stream_resumes_after_break_and_cleanup_survives_stop(remote_stream):
    model, requests, events = remote_stream
    stream = model.query(requests, streaming=True)
    for result in stream:
        assert result == ["first"]
        break
    assert next(stream) == ["second"]
    assert not events
    model.stop()
    stream.close()
    assert events == ["cancel", "stop"]
    assert model.engine.queue.outstanding_submissions == 0
    assert not model.engine.queue.thread.is_alive()


def test_async_remote_stream_resumes_after_break_and_cleanup_survives_stop(remote_stream):
    model, requests, events = remote_stream

    async def consume():
        stream = model.aquery(requests, streaming=True)
        async for result in stream:
            assert result == ["first"]
            break
        assert await anext(stream) == ["second"]
        assert not events
        model.stop()
        await stream.aclose()

    asyncio.run(consume())
    assert events == ["cancel", "stop"]
    assert model.engine.queue.outstanding_submissions == 0
    assert not model.engine.queue.thread.is_alive()


def test_remote_proxy_settings_do_not_enable_destination_credentials(
    monkeypatch, tmp_path, serve_locally
):
    credentials = tmp_path / ".netrc"
    credentials.write_text("default login dummy password dummy\n")
    credentials.chmod(0o600)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NETRC", str(credentials))
    monkeypatch.setenv("https_proxy", "http://proxy.invalid:1234")
    external = HttpClient("https://outside.test", use_environment_proxy=True)
    assert external.proxy == "http://proxy.invalid:1234"
    app = FastAPI()
    received = []

    @app.get("/ready")
    async def ready(request: HttpRequest):
        received.append((request.headers.get("authorization"), request.headers.get("x-api-key")))
        return {"ready": True, "model_type": "social-jev"}

    serve_locally(app)
    client = RemoteInferenceClient("https://endpoint.test", "test")
    try:
        assert client.client.proxy is None
        client.wait_until_ready(timeout=5)
        assert received == [(None, "test")]
    finally:
        client.close()


def test_proxy_connect_does_not_receive_endpoint_api_key(monkeypatch):
    async def check_proxy_headers():
        received = []

        async def proxy(reader, writer):
            received.append(await reader.readuntil(b"\r\n\r\n"))
            # Stop at CONNECT so the test never contacts the destination.
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            writer.close()

        async with await asyncio.start_server(proxy, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            monkeypatch.setenv("https_proxy", f"http://127.0.0.1:{port}")
            client = HttpClient(
                "https://outside.test", headers={"X-Api-Key": "dummy"}, use_environment_proxy=True
            )
            try:
                with pytest.raises(aiohttp.ClientHttpProxyError):
                    await client.request("GET", "ready", timeout=5)
            finally:
                await client.close()

        assert received[0].startswith(b"CONNECT outside.test:443 ")
        assert b"x-api-key:" not in received[0].lower()

    asyncio.run(check_proxy_headers())


@pytest.mark.parametrize("on_queue_thread", [False, True])
def test_discarding_a_client_stops_its_thread_without_stopping_the_deployment(
    monkeypatch, on_queue_thread
):
    request = AsyncMock()
    monkeypatch.setattr(HttpClient, "request", request)
    model = SocialJev.from_endpoint("https://endpoint.test", token="test")
    loop = model.engine.queue.loop
    thread = model.engine.queue.thread

    def discard_model():
        nonlocal model
        model = None
        gc.collect()

    if on_queue_thread:
        loop.call_soon_threadsafe(discard_model)
    else:
        discard_model()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert loop.is_closed()
    request.assert_not_called()


def test_endpoint_startup_reports_why_it_failed():
    client = RemoteInferenceClient("https://endpoint.test", "secret")
    client.client.request = AsyncMock(return_value=b'{"ready":false}')
    try:
        with pytest.raises(DeploymentError, match="within 0s"):
            client.wait_until_ready(timeout=0)
        with pytest.raises(DeploymentError, match="stopping"):
            client.wait_until_ready()
        client.client.request = AsyncMock(return_value=b'{"ready":true}')
        with pytest.raises(DeploymentError, match="model type"):
            client.wait_until_ready()
    finally:
        client.close()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("failures", "expected_type"),
    [
        ([RuntimeError("worker failed")], RuntimeError),
        ([InvalidRequestError("too long"), InvalidRequestError("empty")], InvalidRequestError),
        ([InvalidRequestError("too long"), InferenceError("missing score")], SocialJevError),
        ([InvalidRequestError("too long"), RuntimeError("private text")], SocialJevError),
    ],
)
def test_submission_failures(asynchronous, failures, expected_type):
    async def fail(error):
        raise error

    queue = InferenceQueue(InferenceEngine.Config(max_concurrent_submissions=2), fail)
    submission_batches = iter([[Submission(error, 1, 1) for error in failures]])

    async def collect():
        return [result async for result in queue.asubmit(submission_batches)]

    def submit():
        if asynchronous:
            return asyncio.run(collect())
        return list(queue.submit(submission_batches))

    queue.start()
    try:
        with pytest.raises(expected_type) as caught:
            submit()
        assert type(caught.value) is expected_type
        if len(failures) == 1:
            assert caught.value is failures[0]
        else:
            assert caught.value.__cause__.exceptions == tuple(failures)
            assert str(caught.value).splitlines() == [
                f"{type(error).__name__}: {error}" for error in failures
            ]
    finally:
        queue.close(AsyncMock())


def test_remote_concurrent_failures(serve_locally, caplog):
    failures = (InvalidRequestError("too long"), RuntimeError("private text"))
    error = combine_failures(failures)
    error.__cause__ = ExceptionGroup("submissions", failures)
    server = RemoteInferenceServer(b"", "secret", Mock())
    server.model = Mock(aquery=AsyncMock(side_effect=error))
    serve_locally(server.app, lifespan="off")
    remote = SocialJev.from_endpoint("https://endpoint.test", token="secret")
    try:
        with pytest.raises(SocialJevError) as caught:
            remote.query(Request(state="S", queries=[Query(text="Q", options=["A", "B"])]))
        assert type(caught.value) is SocialJevError
        assert (
            str(caught.value) == "InvalidRequestError: too long\nRuntimeError: See deployment logs."
        )
        assert "private text" in caplog.text
    finally:
        remote.engine.close()

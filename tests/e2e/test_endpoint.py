"""The public client and shared HTTP server, without renting compute."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import cloudpickle
import httpx
import pytest
from fastapi.testclient import TestClient

from social_jev import Query, Request, SocialJev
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


def test_endpoint_decorator_queries_and_evaluation_match_local_model(
    checkpoint, monkeypatch, tmp_path, capsys
):
    local = SocialJev.from_pretrained(checkpoint)
    query = Query(text="Q", options=["A", "B"])
    requests = [Request(state="S", queries=[query, query]), Request(state="R", queries=[query])]
    expected = local.query(requests)
    local.stop()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    shutdown = Mock()
    with ExitStack() as servers:

        class LocalEndpoint(ComputeProvider):
            def submit_function(self, serialized_call):
                raise NotImplementedError

            def deploy_endpoint(self, serialized_call, token, *, startup):
                del startup
                server = RemoteInferenceServer(serialized_call, token, shutdown)
                self.transport = servers.enter_context(TestClient(server.app))
                return "https://endpoint.test"

        provider = LocalEndpoint()
        async_client = httpx.AsyncClient

        async def send(request):
            if request.url.path == "/ready":
                assert load_authentication_token("https://endpoint.test")
                assert "Endpoint ready:" not in capsys.readouterr().out
            response = await asyncio.to_thread(
                provider.transport.request,
                request.method,
                request.url.path,
                content=request.content,
                headers=request.headers,
            )
            return httpx.Response(response.status_code, json=response.json())

        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kwargs: async_client(transport=httpx.MockTransport(send), **kwargs),
        )

        @provider.endpoint()
        def load_model(path):
            return SocialJev.from_pretrained(path)

        model = load_model(checkpoint)
        assert "Endpoint ready: https://endpoint.test" in capsys.readouterr().out
        assert model.query(requests) == expected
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


@pytest.mark.parametrize(
    ("path", "method"), [("/ready", "GET"), ("/query", "POST"), ("/stop", "POST")]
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
        assert server.stopping is False


def test_async_requests_overlap_and_keep_their_order(monkeypatch):
    from social_jev.types import QueryResult  # noqa: PLC0415

    class AsyncModel:
        engine = Mock(aprocess=True)
        active = 0
        peak = 0

        async def aquery(self, requests):
            self.active += 1
            self.peak = max(self.peak, self.active)
            await asyncio.sleep(0.01)
            self.active -= 1
            return [[QueryResult(choice=r.state, probabilities={r.state: 1})] for r in requests]

        def stop(self):
            pass

    server = RemoteInferenceServer(cloudpickle.dumps((AsyncModel, (), {})), "token", Mock())
    async_client = httpx.AsyncClient

    def connect(**kwargs):
        return async_client(transport=httpx.ASGITransport(app=server.app), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", connect)

    async def query_concurrently():
        async with server.lifespan(server.app):
            model = SocialJev.from_endpoint("https://endpoint.test", token="token")
            requests = [
                Request(state=str(i), queries=[Query(text="Q", options=["A", "B"])])
                for i in range(3)
            ]
            results = await asyncio.gather(*(model.aquery(r) for r in requests))
            assert [result[0][0].choice for result in results] == ["0", "1", "2"]
            assert cast("AsyncModel", server.model).peak == 3
            model.engine.close()

    asyncio.run(query_concurrently())


@pytest.mark.parametrize("request_accepted", [False, True])
def test_client_transport_failure_keeps_shutdown_unconfirmed(
    monkeypatch, tmp_path, request_accepted
):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    save_authentication_token("https://endpoint.test", "token")

    server = RemoteInferenceServer(b"", "token", Mock())

    async def disconnect(request):
        if request.url.path == "/stop" and request_accepted:
            await server.stop()
        message = "connection lost"
        raise httpx.ConnectError(message)

    async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: async_client(transport=httpx.MockTransport(disconnect), **kwargs),
    )
    client = RemoteInferenceClient("https://endpoint.test", "token")
    try:
        with pytest.raises(httpx.ConnectError, match="connection lost"):
            client.query([])
        with pytest.raises(httpx.ConnectError, match="connection lost"):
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
    with pytest.raises(ValueError, match="HTTPS"):
        SocialJev.from_endpoint("http://remote.test", token="secret")


def test_server_exits_after_stop_request(checkpoint):
    import multiprocessing  # noqa: PLC0415
    import socket  # noqa: PLC0415
    from time import monotonic, sleep  # noqa: PLC0415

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
    process.start()
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}", headers={"X-Api-Key": "token"}
        ) as client:
            deadline = monotonic() + 30
            while True:
                try:
                    response = client.get("/ready")
                    response.raise_for_status()
                    break
                except httpx.ConnectError:
                    assert process.is_alive()
                    assert monotonic() < deadline
                    sleep(0.05)
            response = client.post("/stop")
            assert response.status_code == 202
            assert response.json() == {"shutdown_requested": True}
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


def test_failed_provider_shutdown_preserves_token_and_can_be_retried(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    save_authentication_token("https://endpoint.test", "secret")
    shutdown = Mock(side_effect=[RuntimeError("provider unavailable"), None])
    server = RemoteInferenceServer(b"", "secret", shutdown)
    transport = TestClient(server.app)
    async_client = httpx.AsyncClient

    async def send(request):
        response = await asyncio.to_thread(
            transport.request, request.method, request.url.path, headers=request.headers
        )
        return httpx.Response(response.status_code, json=response.json())

    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: async_client(transport=httpx.MockTransport(send), **kwargs),
    )
    client = RemoteInferenceClient("https://endpoint.test", "secret")
    try:
        with pytest.raises(httpx.HTTPStatusError, match="503"):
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


def test_concurrent_stop_requests_wait_for_provider_acceptance():
    import threading  # noqa: PLC0415

    started = threading.Event()
    release = threading.Event()

    def shutdown():
        started.set()
        assert release.wait(timeout=5)

    server = RemoteInferenceServer(b"", "secret", shutdown)

    async def stop_twice():
        first = asyncio.create_task(server.stop())
        second = None
        try:
            assert await asyncio.to_thread(started.wait, 5)
            second = asyncio.create_task(server.stop())
            await asyncio.sleep(0)
            assert not first.done()
            assert not second.done()
            release.set()
            responses = await asyncio.gather(first, second)
            assert all(response.status_code == 202 for response in responses)
        finally:
            release.set()
            await first
            if second is not None:
                await second

    asyncio.run(stop_twice())


def test_provider_failure_does_not_exit_the_http_server(monkeypatch):
    import uvicorn  # noqa: PLC0415

    from social_jev.integrations.core import serve_endpoint  # noqa: PLC0415

    shutdown = Mock(side_effect=[RuntimeError("provider unavailable"), None])

    class Server:
        def __init__(self, config):
            self.app = config.app
            self.should_exit = False

        def run(self):
            client = TestClient(self.app, headers={"X-Api-Key": "secret"})
            assert client.post("/stop").status_code == 503
            assert not self.should_exit
            assert client.get("/ready").json() == {"ready": True}
            assert client.post("/stop").status_code == 202
            assert self.should_exit

    monkeypatch.setattr(uvicorn, "Server", Server)
    serve_endpoint(b"", "secret", stop_deployment=shutdown)
    assert shutdown.call_count == 2

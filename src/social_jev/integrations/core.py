"""Whole-function execution shared by rented compute providers."""

from __future__ import annotations

import asyncio
import inspect
import os
import threading
from abc import ABC, abstractmethod
from contextlib import ExitStack, aclosing, asynccontextmanager
from functools import wraps
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from time import monotonic, sleep
from typing import TYPE_CHECKING, Protocol
from urllib.parse import urlsplit

import aiohttp
import cloudpickle
import orjson
from pydantic import TypeAdapter

from social_jev.http import HttpClient, http_batches
from social_jev.submission import SubmissionManager
from social_jev.types import QueryResult, Request

from .utils import delete_authentication_token

if TYPE_CHECKING:
    from collections.abc import Callable

    from social_jev.model import SocialJev


# --- Shared interfaces -------------------------------------------------------


class RemoteJob(Protocol):
    """A submitted job whose logs and return value can be read locally."""

    def print_connection_info(self) -> None: ...

    def result(self) -> bytes: ...


class ComputeProvider(ABC):
    """A decorator that submits a complete function and waits for its result.

    The remote job owns its lifetime. Losing the local connection interrupts
    watching and result retrieval, but does not cancel the submitted job.
    """

    def __call__(self, function: Callable) -> Callable:
        @wraps(function)
        def call_remote_function(*args, **kwargs):
            serialized_call = cloudpickle.dumps((function, args, kwargs))
            job = self.submit_function(serialized_call)
            job.print_connection_info()
            return cloudpickle.loads(job.result())

        return call_remote_function

    @abstractmethod
    def submit_function(self, serialized_call: bytes) -> RemoteJob:
        """Submit an independent remote job without waiting for it to finish."""

    def endpoint(self) -> Callable:
        """Decorate a model factory to deploy a persistent inference endpoint.

        Calling the factory starts the server and returns a SocialJev client.
        The server remains available when the client exits. Call model.stop()
        to shut down the deployment explicitly.
        """

        def decorate(function):
            @wraps(function)
            def deploy_model(*args, **kwargs):
                from social_jev.model import SocialJev  # noqa: PLC0415

                from .utils import save_authentication_token  # noqa: PLC0415

                serialized_call = cloudpickle.dumps((function, args, kwargs))
                token = token_urlsafe(32)
                with ExitStack() as startup:
                    endpoint = self.deploy_endpoint(serialized_call, token, startup=startup)
                    startup.callback(delete_authentication_token, endpoint)
                    save_authentication_token(endpoint, token)
                    model = SocialJev.from_endpoint(endpoint, token=token)
                    startup.callback(model.engine.close)
                    model.engine.wait_until_ready()
                    print(
                        f"Endpoint ready: {endpoint}\nCall model.stop() to stop this deployment.",
                        flush=True,
                    )
                    startup.pop_all()
                    return model

            return deploy_model

        return decorate

    def deploy_endpoint(self, serialized_call: bytes, token: str, *, startup: ExitStack) -> str:
        """Deploy the shared inference server and return its HTTPS address."""
        raise NotImplementedError


# --- Function execution ------------------------------------------------------


def execute_decorated_user_function(serialized_call: bytes) -> bytes:
    """Execute the original function once and serialize its return value."""
    # train() launches ranks inside this process; the surrounding function runs once.
    previous_remote_job_flag = os.environ.get("SOCIAL_JEV_REMOTE_JOB")
    os.environ["SOCIAL_JEV_REMOTE_JOB"] = "1"
    try:
        function, args, kwargs = cloudpickle.loads(serialized_call)
        result = function(*args, **kwargs)
        if inspect.isawaitable(result):
            result = asyncio.run(result)
        return cloudpickle.dumps(result)
    finally:
        if previous_remote_job_flag is None:
            del os.environ["SOCIAL_JEV_REMOTE_JOB"]
        else:
            os.environ["SOCIAL_JEV_REMOTE_JOB"] = previous_remote_job_flag


def execute_from_file(
    job_directory: str, delete_arguments: Callable[[], None] | None = None
) -> None:
    """Load and delete the arguments file, then save the function's return value."""
    directory = Path(job_directory)
    arguments_file = directory / "arguments.pkl"
    serialized_call = arguments_file.read_bytes()
    if delete_arguments is None:
        arguments_file.unlink()
    else:
        delete_arguments()
    serialized_result = execute_decorated_user_function(serialized_call)
    # readers must only see a complete result, including on a mounted remote filesystem
    temporary_result = directory / "result.tmp"
    temporary_result.write_bytes(serialized_result)
    temporary_result.replace(directory / "result.pkl")


# --- Inference client --------------------------------------------------------


REQUEST_LIST = TypeAdapter(list[Request])
QUERY_RESULTS = TypeAdapter(list[list[QueryResult]])


class RemoteInferenceClient:
    """A local client for a remotely hosted SocialJev model."""

    submission_settings = (
        "MAX_OUTSTANDING_PROMPTS",
        "RESULT_BUFFER_FACTOR",
        "HTTP_BATCH_SIZE",
        "HTTP_CONCURRENCY",
    )

    def __init__(self, endpoint: str, token: str):
        self.endpoint = endpoint.rstrip("/")
        if urlsplit(self.endpoint).scheme != "https":
            message = "Remote endpoints require HTTPS"
            raise ValueError(message)
        # HF Jobs consumes Authorization before forwarding requests.
        self.submissions = SubmissionManager.from_environment(self.submission_settings)
        self.client = HttpClient(self.endpoint, headers={"X-Api-Key": token}, trust_env=True)
        self.shutdown_requested = False
        # As with the vLLM client, one loop owns reusable HTTP connections even
        # when query() and aquery() are called from different caller loops.
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    async def submit_requests(self, requests):
        body = orjson.dumps(REQUEST_LIST.dump_python(requests))
        response = await self.client.request("POST", "query", body=body)
        return QUERY_RESULTS.validate_json(response)

    async def ordered_predictions(self, requests):
        batches = http_batches(requests, self.submissions, tokenized=False)
        responses = self.submissions.ordered_results(batches, self.submit_requests)
        try:
            async with aclosing(responses):
                async for predictions in responses:
                    yield predictions
        except ExceptionGroup as errors:
            # A single failed POST retains its original HTTP exception.
            if len(errors.exceptions) == 1:
                raise errors.exceptions[0] from None
            raise

    def query(self, requests):
        return self.submissions.results(self.loop, self.ordered_predictions(requests))

    async def aquery(self, requests):
        responses = self.submissions.async_batches(self.loop, self.ordered_predictions(requests))
        async with aclosing(responses):
            async for predictions in responses:
                for prediction in predictions:
                    yield prediction

    def wait_until_ready(self, timeout: float = 1800) -> None:
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            try:
                response = asyncio.run_coroutine_threadsafe(
                    self.client.request("GET", "ready", timeout=10), self.loop
                ).result()
            except aiohttp.ClientResponseError as error:
                if error.status not in {502, 503, 504}:
                    raise
                sleep(1)
                continue
            except (aiohttp.ClientConnectionError, TimeoutError):
                sleep(1)
                continue
            if orjson.loads(response)["ready"]:
                return
            break
        message = f"Endpoint did not become ready: {self.endpoint}; check the provider logs"
        raise TimeoutError(message)

    async def close_client(self):
        await self.submissions.cancel_pending_submissions()
        await self.client.close()

    def close(self) -> None:
        """Close local HTTP resources without stopping the remote deployment."""
        if self.loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(self.close_client(), self.loop).result()
            finally:
                self.loop.call_soon_threadsafe(self.loop.stop)
                self.thread.join()
                self.loop.close()

    async def request_shutdown(self):
        await self.submissions.cancel_pending_submissions()
        try:
            await self.client.request("POST", "stop", timeout=30)
        except (aiohttp.ClientError, TimeoutError):
            # A failed stop may leave the deployment running. Allow a retry.
            self.submissions.stopping = False
            raise

    def stop(self) -> None:
        """Request shutdown without claiming that the provider has finished stopping."""
        if self.shutdown_requested:
            return
        asyncio.run_coroutine_threadsafe(self.request_shutdown(), self.loop).result()
        self.shutdown_requested = True
        self.close()
        print("Shutdown requested.", flush=True)


# --- Inference server --------------------------------------------------------


class RemoteInferenceServer:
    """One model shared by authenticated requests; shutdown belongs to its provider."""

    def __init__(self, serialized_call: bytes, token: str, stop_deployment: Callable):
        from fastapi import Depends, FastAPI, Header, HTTPException  # noqa: PLC0415

        self.serialized_call = serialized_call
        self.stop_deployment = stop_deployment
        self.model: SocialJev
        self.stopping = False
        self.query_lock = asyncio.Lock()

        def authentication(x_api_key: str = Header(default="")):
            if not compare_digest(x_api_key.encode(), token.encode()):
                raise HTTPException(status_code=401, detail="Invalid endpoint token")

        self.app = FastAPI(
            lifespan=self.lifespan,
            docs_url=None,
            redoc_url=None,
            openapi_url=None,
            dependencies=[Depends(authentication)],
        )
        self.app.get("/ready")(self.ready)
        self.app.post("/query")(self.query)
        self.app.post("/stop")(self.stop)

    @asynccontextmanager
    async def lifespan(self, _app):
        function, args, kwargs = cloudpickle.loads(self.serialized_call)
        model = await asyncio.to_thread(function, *args, **kwargs)
        self.model = await model if inspect.isawaitable(model) else model
        del self.serialized_call
        try:
            yield
        finally:
            await asyncio.to_thread(self.model.stop)

    async def ready(self):
        return {"ready": not self.stopping}

    async def query(self, requests: list[Request]):
        from fastapi import HTTPException  # noqa: PLC0415

        if self.stopping:
            raise HTTPException(status_code=503, detail="Endpoint is stopping")
        if hasattr(self.model.engine, "aprocess"):
            results = await self.model.aquery(requests)
        else:
            async with self.query_lock:
                results = await asyncio.to_thread(self.model.query, requests)
        return results

    async def stop(self):
        from fastapi import HTTPException, Response  # noqa: PLC0415

        if self.stopping:
            raise HTTPException(409, "Shutdown already in progress.")
        self.stopping = True
        try:
            await asyncio.to_thread(self.stop_deployment)
        except Exception as error:
            self.stopping = False
            raise HTTPException(503, "Shutdown failed; retry stop().") from error
        return Response(status_code=202)


def serve_endpoint(
    serialized_call: bytes,
    token: str,
    *,
    host: str = "0.0.0.0",
    port: int = 8000,
    stop_deployment: Callable | None = None,
) -> None:
    """Serve until an authenticated stop request or the provider ends the process."""
    import uvicorn  # noqa: PLC0415

    def stop():
        if stop_deployment is not None:
            stop_deployment()
        server.should_exit = True

    inference = RemoteInferenceServer(serialized_call, token, stop)
    server = uvicorn.Server(uvicorn.Config(inference.app, host=host, port=port))
    server.run()

"""Whole-function execution shared by rented compute providers."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
from abc import ABC, abstractmethod
from contextlib import ExitStack, aclosing, asynccontextmanager
from functools import wraps
from itertools import batched
from pathlib import Path
from secrets import compare_digest, token_urlsafe
from time import monotonic, sleep
from typing import TYPE_CHECKING, Protocol
from urllib.parse import urlsplit

import aiohttp
import cloudpickle
import orjson
from pydantic import TypeAdapter

from ..engine import InferenceEngine
from ..exceptions import (
    EXCEPTION_HEADER,
    ConfigurationError,
    DeploymentError,
    InferenceError,
    InvalidRequestError,
    SocialJevError,
    format_failures,
)
from ..http import HttpClient
from ..queue import InferenceQueue, Submission
from ..types import QueryResult, Request
from .utils import delete_authentication_token

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..model import SocialJev


# --- Remote jobs and compute providers ---------------------------------------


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
        """Run the decorated function remotely each time it is called.

        Args:
            function: Function to send to the provider with its arguments.

        Returns:
            A function that waits for the remote job and returns its result.

        Examples:
            >>> from social_jev.integrations import Modal
            >>> @Modal()
            ... def gpu_name():
            ...     import torch
            ...     return torch.cuda.get_device_name()
            >>> print(gpu_name())  # doctest: +SKIP
        """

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
        """Deploy a model once and reuse it across calls and clients.

        The decorated function must return a SocialJev model. Calling it
        starts a deployment and caches the endpoint token on this machine.
        The deployment can keep incurring charges after the client exits.

        Returns:
            A decorator that turns the model factory into a function returning
            a connected SocialJev client.

        Raises:
            DeploymentError: The endpoint fails to become ready during startup.

        Examples:
            Start an endpoint for several requests and shut it down after use.

            >>> from social_jev import SocialJev
            >>> from social_jev.integrations import Modal
            >>> @Modal().endpoint()
            ... def deploy():
            ...     return SocialJev.from_pretrained("social-jev/social-jev-0.6B-preview")
            >>> model = deploy()  # doctest: +SKIP
            >>> try:  # doctest: +SKIP
            ...     results = model.query(requests)
            ... finally:
            ...     model.stop()
        """

        def decorate(function):
            @wraps(function)
            def deploy_model(*args, **kwargs):
                from ..model import SocialJev  # noqa: PLC0415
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


# --- Remote function execution -----------------------------------------------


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
        "SUBMISSION_BATCH_SIZE",
        "MAX_OUTSTANDING_PROMPTS",
        "RESULT_BUFFER_FACTOR",
        "MAX_CONCURRENT_SUBMISSIONS",
    )

    def __init__(self, endpoint: str, token: str):
        self.endpoint = endpoint.rstrip("/")
        if urlsplit(self.endpoint).scheme != "https":
            message = "Remote endpoints require HTTPS"
            raise ConfigurationError(message)
        # HF Jobs consumes Authorization before forwarding requests.
        inference_config = InferenceEngine.Config.from_environment(self.submission_settings)
        self.queue = InferenceQueue(
            inference_config=inference_config, submit_fn=self.submit_requests
        )
        self.client = HttpClient(
            self.endpoint, headers={"X-Api-Key": token}, use_environment_proxy=True
        )
        self.shutdown_requested = False
        # As with the vLLM client, one loop owns reusable HTTP connections even
        # when query() and aquery() are called from different caller loops.
        self.queue.start()

    async def submit_requests(self, requests):
        """Send complete requests to the endpoint and read the answers in request order."""
        body = orjson.dumps(REQUEST_LIST.dump_python(requests))
        response = await self.client.request("POST", "query", body=body)
        return QUERY_RESULTS.validate_json(response)

    def prepare_submissions(self, requests):
        """Group requests for HTTP submission before the server tokenizes them."""
        for batch in batched(requests, self.queue.inference_config.submission_batch_size):
            yield [Submission(payload=list(batch), prompt_count=len(batch), token_count=0)]

    def query(self, requests):
        """Yield one list of answers per request in input order."""
        return self.queue.submit(self.prepare_submissions(requests))

    async def aquery(self, requests):
        """Unpack each completed HTTP batch into individual lists of answers."""
        responses = self.queue.asubmit(self.prepare_submissions(requests))
        async with aclosing(responses):
            async for predictions in responses:
                for prediction in predictions:
                    yield prediction

    def wait_until_ready(self, timeout: float = 1800) -> None:
        """Poll the endpoint until its model is ready or the startup deadline expires."""
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            try:
                response = asyncio.run_coroutine_threadsafe(
                    self.client.request("GET", "ready", timeout=10), self.queue.loop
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
            message = f"Endpoint is stopping: {self.endpoint}"
            raise DeploymentError(message)
        message = f"Endpoint {self.endpoint} was not ready within {timeout}s. Check provider logs."
        raise DeploymentError(message)

    def close(self) -> None:
        """Close local HTTP resources without stopping the remote deployment."""
        self.queue.close(self.client.close)

    async def request_shutdown(self):
        """Cancel local submissions and ask the provider to stop the deployment."""
        await self.queue.cancel_pending_submissions()
        try:
            await self.client.request("POST", "stop", timeout=30)
        except (aiohttp.ClientError, TimeoutError, SocialJevError):
            # A failed stop may leave the deployment running. Allow a retry.
            self.queue.stopping = False
            raise

    def stop(self) -> None:
        """Request deployment shutdown and close the client after acknowledgement."""
        if self.shutdown_requested:
            return
        asyncio.run_coroutine_threadsafe(self.request_shutdown(), self.queue.loop).result()
        self.shutdown_requested = True
        self.close()
        print("Shutdown requested.", flush=True)


# --- Inference server --------------------------------------------------------


def exception_response(status: int, error: SocialJevError):
    """Send the exception type and readable message while keeping private details in server logs."""
    from fastapi.responses import PlainTextResponse  # noqa: PLC0415

    message = str(error)
    if type(error) is SocialJevError and isinstance(error.__cause__, ExceptionGroup):
        logging.getLogger(__name__).error("Concurrent inference failures", exc_info=error)
        message = format_failures(error.__cause__.exceptions, remote=True)
    return PlainTextResponse(
        message, status_code=status, headers={EXCEPTION_HEADER: type(error).__name__}
    )


class RemoteInferenceServer:
    """An authenticated HTTP server that shares one model across all clients."""

    def __init__(self, serialized_call: bytes, token: str, stop_deployment: Callable):
        from fastapi import Depends, FastAPI, Header, HTTPException  # noqa: PLC0415

        self.serialized_call = serialized_call
        self.stop_deployment = stop_deployment
        self.model: SocialJev
        self.stopping = False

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

        @self.app.exception_handler(Exception)
        async def unexpected_failure(_request, _error):
            # keep the traceback in the server logs and private data out of the response
            return exception_response(
                500, InferenceError("Remote inference failed. Check the deployment logs.")
            )

        self.app.get("/ready")(self.ready)
        self.app.post("/query")(self.query)
        self.app.post("/stop")(self.stop)

    @asynccontextmanager
    async def lifespan(self, _app):
        """Load the model once at startup and release it when the server exits."""
        function, args, kwargs = cloudpickle.loads(self.serialized_call)
        model = await asyncio.to_thread(function, *args, **kwargs)
        self.model = await model if inspect.isawaitable(model) else model
        del self.serialized_call
        try:
            yield
        finally:
            await asyncio.to_thread(self.model.stop)

    async def ready(self):
        """Report whether the deployment is still accepting requests."""
        return {"ready": not self.stopping}

    async def query(self, requests: list[Request]):
        """Score a request batch and translate SocialJev failures into HTTP responses."""
        if self.stopping:
            return exception_response(503, DeploymentError("Endpoint is stopping"))
        try:
            return await self.model.aquery(requests)
        except InvalidRequestError as error:
            return exception_response(422, error)
        except SocialJevError as error:
            return exception_response(500, error)

    async def stop(self):
        """Stop accepting requests and ask the provider to shut down the deployment."""
        from fastapi import Response  # noqa: PLC0415

        if self.stopping:
            return exception_response(409, DeploymentError("Shutdown already in progress."))
        self.stopping = True
        try:
            await asyncio.to_thread(self.stop_deployment)
        except Exception:
            logging.getLogger(__name__).exception("Failed to stop the deployment")
            self.stopping = False
            return exception_response(503, DeploymentError("Shutdown failed. Retry stop()."))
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

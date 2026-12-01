"""Whole-function execution shared by rented compute providers."""

from __future__ import annotations

import asyncio
import inspect
import os
from abc import ABC, abstractmethod
from functools import wraps
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import cloudpickle

if TYPE_CHECKING:
    from collections.abc import Callable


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


def remote_requirements(requirements: list[str]) -> list[str]:
    """The matching package release plus dependencies supplied by the caller."""
    return [
        f"social-jev[train,vllm,optim]=={version('social-jev')}",
        f"cloudpickle=={version('cloudpickle')}",
        *requirements,
    ]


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

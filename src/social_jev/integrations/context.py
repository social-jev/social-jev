"""Contracts for selecting a remote query client within a Python context."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Protocol, Self

if TYPE_CHECKING:
    from types import TracebackType

    from ..types import QueryResult, Request


class RemoteClient(Protocol):
    """Send complete queries to rented compute."""

    def submit(self, requests: Request | list[Request]) -> list[list[QueryResult]]: ...

    async def asubmit(self, requests: Request | list[Request]) -> list[list[QueryResult]]: ...

    def close(self) -> None: ...


class Provider(Protocol):
    """Own remote inference resources for the duration of a with block."""

    def __enter__(self) -> Self: ...

    def train(self, **kwargs: Any) -> None: ...

    def start(self, repo: str, *, backend: str, serve: bool, **settings: Any) -> RemoteClient: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...


active_provider: ContextVar[Provider | None] = ContextVar("active_provider", default=None)

DEFAULT_IMAGE = "vastai/base-image:cuda-13.2-mini-py312-2026-10-23"


@contextmanager
def write_temporary_pickled_arguments(training_arguments):
    """A temporary argument file for upload to a training job."""
    import cloudpickle  # noqa: PLC0415  # ty: ignore[unresolved-import] -- optional compute dependency.

    with TemporaryDirectory(prefix="socialjev-arguments-") as directory:
        arguments_path = Path(directory, "arguments.pkl")
        arguments_path.write_bytes(cloudpickle.dumps(training_arguments))
        yield arguments_path


def print_training_connection_info(
    *, job_id: str, watch_command: str, dashboard_url: str | None = None
) -> None:
    """Connection details for watching training after a client disconnects."""
    print(
        f"Training submitted: {job_id}\n"
        "Streaming logs below. If this connection is lost, "
        "remote training should continue.\n"
        f"To continue watching:\n  {watch_command}",
        flush=True,
    )
    if dashboard_url is not None:
        print(f"Dashboard: {dashboard_url}", flush=True)

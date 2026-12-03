"""Shared argument staging and connection messages for compute providers."""

from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory


def remote_requirements(requirements: list[str]) -> list[str]:
    """The matching package release plus dependencies supplied by the caller."""
    return [
        f"social-jev[train,vllm,optim]=={version('social-jev')}",
        f"cloudpickle=={version('cloudpickle')}",
        *requirements,
    ]


@contextmanager
def write_temporary_pickled_arguments(serialized_call):
    """A temporary argument file for upload to a remote job."""
    with TemporaryDirectory(prefix="socialjev-arguments-") as directory:
        arguments_path = Path(directory, "arguments.pkl")
        arguments_path.write_bytes(serialized_call)
        yield arguments_path


def print_job_connection_info(
    *, job_id: str, watch_command: str, dashboard_url: str | None = None
) -> None:
    """Connection details for watching a job after a client disconnects."""
    print(
        f"Job submitted: {job_id}\n"
        "Streaming logs below. If this connection is lost, "
        "the remote job should continue.\n"
        f"To continue watching:\n  {watch_command}",
        flush=True,
    )
    if dashboard_url is not None:
        print(f"Dashboard: {dashboard_url}", flush=True)


def print_job_completion(*, job_id: str, storage: str) -> None:
    """Describe where outputs remain after successful remote execution."""
    print(f"\nJob completed: {job_id}\n{storage}", flush=True)

"""Shared argument staging and connection messages for compute providers."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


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


def print_training_completion(*, job_id: str, storage: str) -> None:
    """Describe where outputs remain after successful remote training."""
    print(f"\nTraining completed: {job_id}\n{storage}", flush=True)

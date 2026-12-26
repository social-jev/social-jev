"""Shared argument staging and connection messages for compute providers."""

from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import quote

from ..exceptions import ConfigurationException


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


def authentication_token_path(endpoint: str) -> Path:
    filename = quote(endpoint.rstrip("/"), safe="")
    return Path.home() / ".social-jev" / "endpoints" / filename


def save_authentication_token(endpoint: str, token: str) -> None:
    """Save this endpoint's token in a private file."""
    path = authentication_token_path(endpoint)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temporary:
        temporary.write(token)
    Path(temporary.name).replace(path)


def load_authentication_token(endpoint: str) -> str:
    """Read the authentication token for this exact endpoint."""
    try:
        return authentication_token_path(endpoint).read_text()
    except FileNotFoundError:
        message = "No cached token for this endpoint; pass token= explicitly"
        raise ConfigurationException(message) from None


def delete_authentication_token(endpoint: str) -> None:
    authentication_token_path(endpoint).unlink(missing_ok=True)

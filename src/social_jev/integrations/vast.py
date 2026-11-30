"""Rent a Vast.ai instance and submit SocialJev queries through SSH."""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import sys
from contextlib import ExitStack, suppress
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any, Self

from .client import HttpClient
from .context import DEFAULT_IMAGE, active_provider
from .utils import (
    print_training_completion,
    print_training_connection_info,
    write_temporary_pickled_arguments,
)

if TYPE_CHECKING:
    from contextvars import Token
    from types import TracebackType

    from .context import Provider


SSH_CONNECTION_ERROR = 255


class VastAI:
    """Run SocialJev on an on-demand Vast.ai rental for the duration of a with block.

    Prerequisites:
        - Install the compute dependencies:
          `uv pip install "social-jev[compute]"`.
        - Create a Vast.ai account and add credit.
        - Create an API key in the Vast.ai console, then configure it locally:
          `uv run vastai set api-key KEY`.
        - Add this machine's SSH public key under SSH Keys in the Vast.ai
          console. Make its matching private key available to your SSH client.

    Args:
        gpu: Vast.ai GPU name, such as "H100_SXM".
        num_gpus: Number of GPUs on one instance.
        max_hourly_price: Maximum advertised instance rate in USD per hour, if supplied.
        **kwargs: Vast instance options such as image and disk. Disk defaults
            to 10 GB and is also used to price offers.

    Examples:
        >>> with VastAI():  # doctest: +SKIP
        ...     model = SocialJev.from_pretrained(repo, backend="vllm")
        ...     results = model.query(requests)
    """

    def __init__(self, **kwargs: Any):
        max_hourly_price = kwargs.pop("max_hourly_price", None)
        if max_hourly_price is not None and (
            not math.isfinite(max_hourly_price) or max_hourly_price <= 0
        ):
            message = "max_hourly_price must be finite and positive"
            raise ValueError(message)
        self.gpu = kwargs.pop("gpu", "H100_SXM")
        self.num_gpus = kwargs.pop("num_gpus", 1)
        if self.num_gpus < 1:
            message = "num_gpus must be positive"
            raise ValueError(message)
        self.rental_options: dict[str, Any] = {
            "image": DEFAULT_IMAGE,
            "disk": 10,
            "cancel_unavail": True,
        } | kwargs
        # SSH sessions need the environment supplied when the container starts.
        onstart = self.rental_options.get("onstart_cmd") or ""
        self.rental_options["onstart_cmd"] = "env >> /etc/environment\n" + onstart
        self.max_hourly_price = max_hourly_price
        self.context_token: Token[Provider | None] | None = None
        self.session: ExitStack | None = None

    def __enter__(self) -> Self:
        if self.context_token is not None:
            message = "Use a separate VastAI instance for each nested context"
            raise RuntimeError(message)
        self.context_token = active_provider.set(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        assert self.context_token is not None
        try:
            if self.session is not None:
                self.session.__exit__(exc_type, exc, traceback)
        finally:
            active_provider.reset(self.context_token)
            self.context_token = None
            self.session = None

    def train(self, **kwargs) -> None:
        """Watch detached training; the rental stops remotely after training exits.

        The stopped rental retains files and incurs storage charges until destroyed.
        Dataset factories execute remotely; imported dependencies belong in the image.
        """
        from vastai import (  # noqa: PLC0415  # ty: ignore[unresolved-import] -- optional provider SDK.
            VastAI as VastSDK,
        )

        if self.context_token is None or self.session is not None:
            message = "Start training in a VastAI context without active inference"
            raise RuntimeError(message)
        vast = VastSDK()
        offer = self.select_offer(vast)
        with write_temporary_pickled_arguments(kwargs) as arguments_path, ExitStack() as setup:
            rental = vast.create_instance(
                id=offer["id"],
                ssh=True,
                direct=True,
                **self.rental_options,
            )
            instance_id = rental["new_contract"]
            setup.callback(destroy_instance, vast, instance_id)
            host, port = wait_for_ssh(vast, instance_id, monotonic() + 600)
            ssh = [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "ConnectTimeout=10",
                "-a",
                "-p",
                str(port),
                "--",
                f"root@{host}",
            ]
            install_command = shlex.join(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    "/tmp/socialjev/bin/python",
                    f"social-jev[train]=={version('social-jev')}",
                    f"cloudpickle=={version('cloudpickle')}",
                    f"vastai=={version('vastai')}",
                ]
            )
            setup_command = (
                "uv venv --python /venv/main/bin/python "
                "--system-site-packages /tmp/socialjev >&2 && "
                f"{install_command} >&2 && mktemp -d /tmp/socialjev-job.XXXXXXXX"
            )
            job_directory = subprocess.run(
                [*ssh, setup_command],
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            ).stdout.strip()
            quoted_directory = shlex.quote(job_directory)
            with arguments_path.open("rb") as arguments:
                subprocess.run(
                    [*ssh, f"cat > {quoted_directory}/arguments.pkl"],
                    stdin=arguments,
                    check=True,
                )
            training_command = shlex.join(
                [
                    "/tmp/socialjev/bin/python",
                    "-u",
                    "-c",
                    (
                        "from social_jev.integrations.vast import train_and_stop_instance; "
                        "import sys; train_and_stop_instance(sys.argv[1])"
                    ),
                    job_directory,
                ]
            )
            watch_command = shlex.join(
                [
                    "/tmp/socialjev/bin/python",
                    "-u",
                    "-c",
                    (
                        "from social_jev.integrations.vast import watch_training; "
                        "import sys; watch_training(sys.argv[1])"
                    ),
                    job_directory,
                ]
            )
            print_training_connection_info(
                job_id=str(instance_id),
                watch_command=shlex.join(
                    [
                        *ssh,
                        f"tail -n 100 -F {quoted_directory}/console.log",
                    ]
                ),
            )
            # submission may succeed even if its SSH response is lost
            setup.pop_all()
            result = subprocess.run(
                [
                    *ssh,
                    (
                        f": > {quoted_directory}/console.log; "
                        f"nohup {training_command} >> {quoted_directory}/console.log "
                        f"2>&1 < /dev/null & exec {watch_command}"
                    ),
                ],
                check=False,
            )
            if result.returncode != SSH_CONNECTION_ERROR:
                # stopping the instance can close this acknowledgement connection
                with suppress(subprocess.TimeoutExpired, OSError):
                    subprocess.run(
                        [*ssh, f"touch {quoted_directory}/completion-observed"],
                        check=False,
                        timeout=5,
                    )
            result.check_returncode()
            print_training_completion(
                job_id=str(instance_id),
                storage=(
                    "The instance stops automatically after training. "
                    "Checkpoints and logs remain on its disk, which continues to incur "
                    "storage charges. Restart the instance in the Vast console to "
                    "retrieve them, or destroy it to delete its files and end storage charges."
                ),
            )

    def start(self, repo: str, *, backend: str, serve: bool, **settings: Any) -> HttpClient:
        """Rent one instance and wait for its SocialJev worker to load."""
        if self.context_token is None or self.session is not None:
            message = "Load one model per VastAI context"
            raise RuntimeError(message)
        if backend == "transformers" and self.num_gpus != 1:
            message = (
                "Transformers on VastAI uses one GPU. Request one GPU or choose "
                'backend="vllm" and configure parallelism for your workload.'
            )
            raise ValueError(message)

        from vastai import VastAI as VastSDK  # noqa: PLC0415  # ty: ignore[unresolved-import]

        config = json.dumps(
            {"repo": repo, "backend": backend, "serve": serve, "settings": settings}
        )
        vast = VastSDK()
        offer = self.select_offer(vast)
        deadline = monotonic() + 600
        with ExitStack() as startup:
            rental = vast.create_instance(
                id=offer["id"],
                ssh=True,
                direct=True,
                **self.rental_options,
            )
            instance_id = rental["new_contract"]
            startup.callback(destroy_instance, vast, instance_id)

            host, port = wait_for_ssh(vast, instance_id, deadline)
            http, async_http = connect_worker(startup, (host, port), config, backend, deadline)
            session = startup.pop_all()

        self.session = session
        return HttpClient(http, async_http, session, backend=backend)

    def select_offer(self, vast: Any) -> dict:
        """Select the cheapest available offer inside the configured ceiling."""
        query = f"gpu_name={self.gpu} num_gpus={self.num_gpus} cuda_max_good>=13.2"
        ceiling = self.max_hourly_price
        if ceiling is not None:
            query += f" dph_total<={ceiling}"
        offers = vast.search_offers(
            query=query,
            order="dph_total",
            limit=1,
            storage=self.rental_options["disk"],
        )
        if not offers:
            message = "No Vast.ai offer matches the requested configuration"
            raise ValueError(message)
        if ceiling is not None and offers[0]["dph_total"] > ceiling:
            message = "No Vast.ai offer matches the requested hourly price ceiling"
            raise ValueError(message)
        return offers[0]


def destroy_instance(vast: Any, instance_id: int) -> None:
    """Destroy the owned rental, preserving its ID if cleanup fails."""
    message = f"Could not destroy Vast.ai instance {instance_id}; check the Vast.ai console"
    try:
        response = vast.destroy_instance(id=instance_id)
    except Exception as error:
        raise RuntimeError(message) from error
    if not response["success"]:
        raise RuntimeError(message)


def wait_for_ssh(vast: Any, instance_id: int, deadline: float) -> tuple[str, int]:
    """Wait until the rental accepts an authenticated SSH connection."""
    while monotonic() < deadline:
        instance = vast.show_instance(id=instance_id)
        if not instance or instance["actual_status"] != "running":
            sleep(1)
            continue

        direct = instance.get("ports", {}).get("22/tcp")
        if direct and instance.get("public_ipaddr"):
            host = instance["public_ipaddr"]
            port = int(direct[0]["HostPort"])
        elif instance.get("ssh_host") and instance.get("ssh_port"):
            host = instance["ssh_host"]
            port = int(instance["ssh_port"])
        else:
            sleep(1)
            continue

        # Vast can report "running" before SSH starts accepting connections.
        result = subprocess.run(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "ConnectTimeout=10",
                "-a",
                "-p",
                str(port),
                "--",
                f"root@{host}",
                "true",
            ],
            stdout=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode == 0:
            return host, port
        sleep(1)

    message = f"Vast.ai instance {instance_id} did not become ready for SSH"
    raise TimeoutError(message)


def connect_worker(startup: ExitStack, address, config, backend, deadline):
    """Run a worker through OpenSSH and wait for its private HTTP endpoint."""
    import httpx  # noqa: PLC0415 -- Optional compute dependency.

    host, port = address
    directory = Path(
        startup.enter_context(TemporaryDirectory(dir="/tmp", prefix="socialjev-vast-"))
    )
    socket = str(directory / "query.sock")
    log = directory / "worker.log"
    package = "social-jev[vllm]" if backend == "vllm" else "social-jev"
    install_command = shlex.join(
        [
            "uv",
            "pip",
            "install",
            "--python",
            "/tmp/socialjev/bin/python",
            f"{package}=={version('social-jev')}",
            "fastapi",
            "uvicorn",
        ]
    )
    worker_source = Path(__file__).with_name("worker.py").read_text()
    start_worker_command = shlex.join(["/tmp/socialjev/bin/python", "-c", worker_source])
    command = (
        "uv venv --python /venv/main/bin/python "
        "--system-site-packages /tmp/socialjev && "
        f"{install_command} && exec {start_worker_command}"
    )
    with log.open("wb") as output:
        worker = subprocess.Popen(
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "ExitOnForwardFailure=yes",
                "-o",
                "ConnectTimeout=10",
                "-a",
                "-L",
                f"{socket}:127.0.0.1:8000",
                "-p",
                str(port),
                "--",
                f"root@{host}",
                command,
            ],
            stdin=subprocess.PIPE,
            stdout=output,
            stderr=subprocess.STDOUT,
            text=True,
        )
    startup.callback(stop_ssh, worker)
    assert worker.stdin is not None
    with worker.stdin:
        worker.stdin.write(config)

    http = startup.enter_context(
        httpx.Client(
            base_url="http://localhost",
            transport=httpx.HTTPTransport(uds=socket),
            timeout=None,
            trust_env=False,
        )
    )

    def async_http():
        return httpx.AsyncClient(
            base_url="http://localhost",
            transport=httpx.AsyncHTTPTransport(uds=socket),
            timeout=None,
            trust_env=False,
        )

    wait_for_worker(http, worker, log, deadline)
    return http, async_http


def wait_for_worker(http, worker, log: Path, deadline: float) -> None:
    """Report SSH or model startup errors instead of waiting for an inference call."""
    import httpx  # noqa: PLC0415 -- Optional compute dependency.

    while monotonic() < deadline and worker.poll() is None:
        try:
            if http.get("/health", timeout=1).is_success:
                return
        except httpx.TransportError:
            pass  # The worker has not opened its listening socket yet.
        sleep(1)
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 4000))
        details = stream.read().decode(errors="replace").strip()
    message = f"Vast.ai worker did not start:\n{details}"
    raise RuntimeError(message)


def stop_ssh(worker: subprocess.Popen) -> None:
    """Close the query tunnel before destroying its instance."""
    if worker.poll() is None:
        worker.terminate()
        try:
            worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()


def train_and_stop_instance(job_directory: str) -> None:
    """Training supervised on the rental, independent of the SSH watcher."""
    from vastai import (  # noqa: PLC0415  # ty: ignore[unresolved-import] -- optional provider SDK.
        VastAI as VastSDK,
    )

    directory = Path(job_directory)
    vast = VastSDK(api_key=os.environ["CONTAINER_API_KEY"])
    instance_id = int(os.environ["CONTAINER_ID"])
    try:
        with (directory / "arguments.pkl").open("rb") as arguments:
            result = subprocess.run(
                [sys.executable, "-m", "social_jev.integrations.training"],
                stdin=arguments,
                check=False,
            )
        # publish the complete status atomically so the watcher cannot read an empty file
        status = directory / "exit-code.tmp"
        status.write_text(str(result.returncode))
        status.replace(directory / "exit-code")
        # training has exited; give the watcher time to report that before SSH stops
        for _ in range(10):
            if (directory / "completion-observed").exists():
                break
            sleep(1)
    finally:
        response = vast.stop_instance(id=instance_id)
        if not response["success"]:
            message = f"Could not stop Vast.ai instance {instance_id}; check the Vast.ai console"
            raise RuntimeError(message)


def watch_training(job_directory: str) -> None:
    """Stream the detached training log and exit with the training process's status."""
    directory = Path(job_directory)
    status = directory / "exit-code"
    with (directory / "console.log").open() as log:
        while not status.exists():
            print(log.read(), end="", flush=True)
            sleep(0.5)
        print(log.read(), end="", flush=True)
    raise SystemExit(int(status.read_text()))

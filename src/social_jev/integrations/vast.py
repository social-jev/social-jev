"""Execute complete Python functions on a Vast.ai rental."""

from __future__ import annotations

import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
from contextlib import ExitStack, suppress
from functools import partial
from pathlib import Path
from time import monotonic, sleep
from typing import Any, Literal

import cloudpickle

from ..exceptions import ConfigurationError, DeploymentError
from .core import ComputeProvider
from .utils import (
    print_job_completion,
    print_job_connection_info,
    remote_requirements,
    temporary_arguments_file,
)

DEFAULT_IMAGE = "vastai/base-image:cuda-13.2-mini-py312-2026-10-23"


# --- Job submission ----------------------------------------------------------


class VastAI(ComputeProvider):
    """A decorator for executing a Python function on a Vast.ai instance.

    Calling the decorated function runs its entire body remotely, streams
    its logs, and returns its result. Losing the local connection does not
    cancel the remote function.

    By default, the instance stops afterward and retains its disk. Destruction
    is optional and happens only after confirmed result delivery. Failed
    deliveries retain the result and stop the instance.

    Use @VastAI(...).endpoint() on a function returning a SocialJev model or
    Reflector to deploy an HTTPS endpoint. It remains running until
    model.stop(), which applies on_completion. This uses the base image's
    Cloudflare tunnel. Custom images must provide the cloudflared executable.

    Prerequisites:
        - Install the compute dependencies with
          `uv pip install "social-jev[compute]"`.
        - Create a Vast.ai account and add credit.
        - Create an API key in the Vast.ai console, then configure it locally with
          `uv run vastai set api-key KEY`.
        - Add this machine's SSH public key under SSH Keys in the Vast.ai
          console. Make its matching private key available to your SSH client.

    Args:
        gpu: Vast.ai GPU name, such as "H100_SXM".
        num_gpus: Number of GPUs on one instance.
        max_hourly_price: Maximum advertised instance rate in USD per hour, if supplied.
        requirements: Additional Python packages to install remotely.
            SocialJev and its workload dependencies are installed automatically.
            Include any project packages imported by the decorated function.
        instance_id: Existing rental to restart and reuse.
        on_completion: Whether to stop or destroy the instance after confirmed
            result delivery. Defaults to "stop", which retains its disk.
            "destroy" deletes the entire disk, including saved outputs and
            files on a reused instance. Failed deliveries always stop.
        **kwargs: Vast instance options such as image and disk. Disk defaults
            to 40 GB and is also used to price offers. With a custom image, set
            onstart_cmd to its startup command. SSH mode does not run the image's
            entrypoint automatically.

    Raises:
        ConfigurationError: The GPU count, price limit or completion policy is invalid.

    Examples:
        Run a batch of requests in a single remote job.

        >>> from social_jev import SocialJev
        >>> from social_jev.integrations import VastAI
        >>> @VastAI(gpu="H100_SXM", num_gpus=1)
        ... def classify(requests):
        ...     model = SocialJev.from_pretrained(
        ...         "social-jev/social-jev-0.6B-preview", backend="vllm"
        ...     )
        ...     return model.query(requests)
        >>> results = classify(requests)  # doctest: +SKIP
    """

    def __init__(
        self,
        *,
        requirements: list[str] | None = None,
        instance_id: int | None = None,
        on_completion: Literal["stop", "destroy"] = "stop",
        **kwargs: Any,
    ):
        self.requirements = requirements or []
        self.instance_id = instance_id
        if on_completion not in {"stop", "destroy"}:
            message = "on_completion must be stop or destroy"
            raise ConfigurationError(message)
        self.on_completion = on_completion
        max_hourly_price = kwargs.pop("max_hourly_price", None)
        if max_hourly_price is not None and (
            not math.isfinite(max_hourly_price) or max_hourly_price <= 0
        ):
            message = "max_hourly_price must be finite and positive"
            raise ConfigurationError(message)
        self.gpu = kwargs.pop("gpu", "H100_SXM")
        self.num_gpus = kwargs.pop("num_gpus", 1)
        if self.num_gpus < 1:
            message = "num_gpus must be positive"
            raise ConfigurationError(message)
        self.rental_options: dict[str, Any] = {
            "image": DEFAULT_IMAGE,
            "disk": 40,
            "cancel_unavail": True,
            # SSH mode skips environment and SSH-key setup; run it without optional updates.
            "onstart_cmd": (
                "/opt/instance-tools/bin/entrypoint.sh --no-update-vast --no-update-portal"
            ),
        } | kwargs
        self.max_hourly_price = max_hourly_price

    def submit_function(self, serialized_call: bytes) -> VastJob:
        """Submit a detached process that owns result delivery and rental shutdown."""
        return self.submit_process(serialized_call)

    def deploy_endpoint(self, serialized_call: bytes, token: str, *, startup: ExitStack) -> str:
        """Start the shared server and use the base image's HTTPS tunnel."""
        job = self.submit_process(cloudpickle.dumps((serialized_call, token)), startup=startup)
        print(f"Vast instance: {job.instance_id}", flush=True)
        directory = shlex.quote(job.job_directory)
        # an empty reply means the worker exited. ssh failures still raise directly.
        command = (
            f"while ! test -f {directory}/endpoint.txt; do "
            f"test ! -f {directory}/exit-code || exit 0; sleep 1; done; "
            f"cat {directory}/endpoint.txt"
        )
        endpoint = subprocess.run(
            [*job.ssh, command], check=True, capture_output=True, text=True, timeout=120
        ).stdout.strip()
        if not endpoint:
            message = (
                f"Worker on Vast.ai instance {job.instance_id} exited before publishing a URL."
            )
            raise DeploymentError(message)
        return endpoint

    def submit_process(
        self, serialized_call: bytes, *, startup: ExitStack | None = None
    ) -> VastJob:
        """Prepare the rental once, then detach the requested worker process."""
        endpoint = startup is not None
        vast = create_vast_client()
        with (
            temporary_arguments_file(serialized_call) as arguments_path,
            ExitStack() as setup,
        ):
            instance_id = self.rent_or_reuse_instance(vast, setup, endpoint=endpoint)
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
            requirements = remote_requirements(self.requirements)
            if endpoint:
                requirements.extend(["fastapi", "uvicorn"])
            install_command = shlex.join(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    "/tmp/socialjev/bin/python",
                    *requirements,
                    "vastai==1.0.9",
                ]
            )
            python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
            setup_command = (
                f"uv venv --allow-existing --python {python_version} "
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
            if endpoint:
                cleanup_command = shlex.join(
                    [
                        "/tmp/socialjev/bin/python",
                        "-c",
                        (
                            "from social_jev.integrations.vast import remove_instance_endpoint; "
                            "import sys; remove_instance_endpoint(sys.argv[1])"
                        ),
                        job_directory,
                    ]
                )
                setup.callback(subprocess.run, [*ssh, cleanup_command], check=True, timeout=30)
            with arguments_path.open("rb") as arguments:
                subprocess.run(
                    [*ssh, f"cat > {quoted_directory}/arguments.pkl"],
                    stdin=arguments,
                    check=True,
                )
            entrypoint = "serve_instance_endpoint" if endpoint else "execute_and_close_instance"
            execute_command = shlex.join(
                [
                    "/tmp/socialjev/bin/python",
                    "-u",
                    "-c",
                    (
                        f"from social_jev.integrations.vast import {entrypoint}; "
                        f"import sys; {entrypoint}(sys.argv[1], sys.argv[2])"
                    ),
                    job_directory,
                    self.on_completion,
                ]
            )
            # Jobs own cleanup after submission; endpoints only after readiness succeeds.
            if startup is None:
                setup.pop_all()
            else:
                startup.callback(setup.pop_all().close)
            launcher = "nohup setsid" if endpoint else "nohup"
            subprocess.run(
                [
                    *ssh,
                    (
                        f": > {quoted_directory}/console.log; "
                        f"{launcher} {execute_command} >> {quoted_directory}/console.log "
                        "2>&1 < /dev/null &"
                    ),
                ],
                check=True,
            )
        return VastJob(instance_id, ssh, job_directory, self.on_completion)

    def rent_or_reuse_instance(self, vast, setup: ExitStack, *, endpoint: bool) -> int:
        """Register rollback only for a rental we create or need to start."""
        if self.instance_id is None:
            offer = self.select_offer(vast)
            rental = vast.create_instance(
                id=offer["id"],
                runtype="ssh_direc ssh_proxy",
                **self.rental_options,
            )
            instance_id = rental["new_contract"]
            setup.callback(destroy_instance, vast, instance_id)
        else:
            instance_id = self.instance_id
            instance = vast.show_instance(id=instance_id)
            assert instance is not None
            if not endpoint or instance["cur_state"] == "stopped":
                setup.callback(stop_instance, vast, instance_id)
            if instance["cur_state"] == "stopped":
                response = vast.start_instance(id=instance_id)
                if not response["success"]:
                    message = f"Could not start Vast.ai instance {instance_id}"
                    raise DeploymentError(message)
        return instance_id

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
            raise DeploymentError(message)
        if ceiling is not None and offers[0]["dph_total"] > ceiling:
            message = "No Vast.ai offer matches the requested hourly price ceiling"
            raise DeploymentError(message)
        return offers[0]


# --- Instance management -----------------------------------------------------


def create_vast_client(api_key: str | None = None):
    """Create a Vast.ai client that keeps the API key out of request URLs and error messages."""
    from vastai import VastAI as VastSDK  # noqa: PLC0415
    from vastai.api.client import VastClient  # noqa: PLC0415

    vast = VastSDK(api_key=api_key)
    # vastai 1.0.9 includes the API key in both the Authorization header and
    # the request URL, which exposes the key in HTTP error messages. To prevent
    # this, we borrow the URL builder from an unauthenticated client while
    # leaving authentication via the Authorization header unchanged.
    url_builder = VastClient(server_url=vast.client.server_url)
    vast.client._build_url = url_builder._build_url  # ty: ignore[invalid-assignment]
    return vast


def destroy_instance(vast: Any, instance_id: int) -> None:
    """Destroy the owned rental, preserving its ID if cleanup fails."""
    message = f"Could not destroy Vast.ai instance {instance_id}; check the Vast.ai console"
    try:
        response = vast.destroy_instance(id=instance_id)
    except Exception as error:
        error.add_note(message)
        raise
    if not response["success"]:
        raise DeploymentError(message)


def stop_instance(vast: Any, instance_id: int) -> None:
    """Stop compute while retaining the instance's disk."""
    response = vast.stop_instance(id=instance_id)
    if not response["success"]:
        message = f"Could not stop Vast.ai instance {instance_id}; check the Vast.ai console"
        raise DeploymentError(message)


def wait_for_ssh(vast: Any, instance_id: int, deadline: float) -> tuple[str, int]:
    """Wait until the rental accepts an authenticated SSH connection."""
    while monotonic() < deadline:
        instance = vast.show_instance(id=instance_id)
        if not instance or instance["actual_status"] != "running":
            sleep(1)
            continue

        ssh_ports = instance.get("ports", {}).get("22/tcp")
        if ssh_ports and instance.get("public_ipaddr"):
            host = instance["public_ipaddr"]
            port = int(ssh_ports[0]["HostPort"])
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
    raise DeploymentError(message)


# --- Inference endpoint startup and cleanup ----------------------------------


def serve_instance_endpoint(job_directory: str, on_completion: str) -> None:
    """Serve independently of SSH, then stop or destroy the rental on shutdown."""
    import fcntl  # noqa: PLC0415

    from .core import serve_endpoint  # noqa: PLC0415

    directory = Path(job_directory)
    # Coordinate startup and cancellation so a late SSH command cannot leave an orphan.
    with (directory / "startup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not directory.exists():
            return
        (directory / "process-group").write_text(str(os.getpgrp()))
    vast = create_vast_client(api_key=os.environ["CONTAINER_API_KEY"])
    instance_id = int(os.environ["CONTAINER_ID"])
    arguments = directory / "arguments.pkl"
    completed = False

    stop_deployment = partial(
        destroy_instance if on_completion == "destroy" else stop_instance, vast, instance_id
    )

    try:
        serialized_call, token = cloudpickle.loads(arguments.read_bytes())
        arguments.unlink()
        # SSH rentals disable the image's portal service, so own the tunnel directly.
        tunnel_log = directory / "tunnel.log"
        with (
            tunnel_log.open("w") as log,
            subprocess.Popen(
                [
                    "/opt/instance-tools/bin/cloudflared",
                    "tunnel",
                    "--no-autoupdate",
                    "--protocol",
                    "http2",
                    "--url",
                    "http://127.0.0.1:8000",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            ) as tunnel,
        ):
            try:
                deadline = monotonic() + 90
                while monotonic() < deadline:
                    address = re.search(
                        r"https://[a-z0-9-]+\.trycloudflare\.com", tunnel_log.read_text()
                    )
                    if address:
                        break
                    if tunnel.poll() is not None:
                        message = f"Cloudflare tunnel failed: {tunnel_log.read_text()}"
                        raise DeploymentError(message)
                    sleep(1)
                else:
                    message = f"Cloudflare tunnel did not start; see {tunnel_log}"
                    raise DeploymentError(message)
                endpoint_file = directory / "endpoint.tmp"
                endpoint_file.write_text(address.group())
                endpoint_file.replace(directory / "endpoint.txt")
                serve_endpoint(
                    serialized_call, token, host="127.0.0.1", stop_deployment=stop_deployment
                )
            finally:
                tunnel.terminate()
        completed = True
    finally:
        arguments.unlink(missing_ok=True)
        (directory / "exit-code").write_text("0" if completed else "1")


def remove_instance_endpoint(job_directory: str) -> None:
    """Remove only this startup attempt's server, tunnel and temporary files."""
    import fcntl  # noqa: PLC0415
    import signal  # noqa: PLC0415

    directory = Path(job_directory)
    with (directory / "startup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        process_group = directory / "process-group"
        if process_group.exists():
            with suppress(ProcessLookupError):
                os.killpg(int(process_group.read_text()), signal.SIGKILL)
        shutil.rmtree(directory)


# --- Job execution and result delivery ---------------------------------------


def execute_and_close_instance(job_directory: str, on_completion: str = "stop") -> None:
    """Run the uploaded function and manage result delivery independently of the SSH client."""
    directory = Path(job_directory)
    vast = create_vast_client(api_key=os.environ["CONTAINER_API_KEY"])
    instance_id = int(os.environ["CONTAINER_ID"])
    result_received = False
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-u",
                "-c",
                (
                    "from social_jev.integrations.core import execute_from_file; "
                    "import sys; execute_from_file(sys.argv[1])"
                ),
                job_directory,
            ],
            check=False,
        )
        # publish the complete status atomically so the watcher cannot read an empty file
        status = directory / "exit-code.tmp"
        status.write_text(str(result.returncode))
        status.replace(directory / "exit-code")
        if result.returncode == 0:
            result_received = wait_for_result_receipt(directory)
    finally:
        try:
            (directory / "arguments.pkl").unlink(missing_ok=True)
            (directory / "result.tmp").unlink(missing_ok=True)
        finally:
            if result_received and on_completion == "destroy":
                print(f"Destroying Vast instance {instance_id} and its disk.", flush=True)
                destroy_instance(vast, instance_id)
            else:
                print(f"Stopping Vast instance {instance_id}; disk retained.", flush=True)
                stop_instance(vast, instance_id)


def wait_for_result_receipt(directory: Path, grace_seconds: float = 60) -> bool:
    """Allow retrieval to start, then wait for any active transfer before shutdown."""
    import fcntl  # noqa: PLC0415 -- runs on the rental, not the caller's OS.

    deadline = monotonic() + grace_seconds
    while not (directory / "transfer-started").exists() and monotonic() < deadline:
        sleep(min(0.1, max(0, deadline - monotonic())))

    with (directory / "transfer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # late retrieval must not start once the supervisor has decided to stop
        (directory / "delivery-closed").touch()
        return (directory / "result-received").exists()


def send_result(job_directory: str, acknowledgement_timeout: float = 60) -> None:
    """Send the result over SSH and delete it only after the caller acknowledges it."""
    import fcntl  # noqa: PLC0415 -- runs only on the rental.
    import select  # noqa: PLC0415

    directory = Path(job_directory)
    result_path = directory / "result.pkl"
    with (directory / "transfer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (directory / "delivery-closed").exists():
            message = "Result delivery closed; restart the instance to retrieve the saved result"
            raise RuntimeError(message)
        (directory / "transfer-started").touch()
        output = sys.stdout.buffer
        output.write(struct.pack("!Q", result_path.stat().st_size))
        with result_path.open("rb") as result:
            shutil.copyfileobj(result, output)
        output.flush()
        readable, _, _ = select.select([sys.stdin.buffer], [], [], acknowledgement_timeout)
        if readable and os.read(sys.stdin.fileno(), 1) == b"\x01":
            result_path.unlink()
            (directory / "result-received").touch()
            output.write(b"confirmed\n")
            output.flush()


def stream_job_logs(job_directory: str) -> None:
    """Stream the remote log and exit with the function process's status."""
    directory = Path(job_directory)
    status = directory / "exit-code"
    with (directory / "console.log").open() as log:
        while not status.exists():
            print(log.read(), end="", flush=True)
            sleep(0.5)
        print(log.read(), end="", flush=True)
    raise SystemExit(int(status.read_text()))


# --- Job monitoring and result retrieval -------------------------------------


class VastJob:
    """A running Vast.ai job whose logs and result are retrieved over SSH."""

    def __init__(
        self, instance_id: int, ssh: list[str], job_directory: str, on_completion: str = "stop"
    ):
        self.instance_id = instance_id
        self.ssh = ssh
        self.job_directory = job_directory
        self.on_completion = on_completion

    def print_connection_info(self) -> None:
        """Print the rental details and the SSH command for following the job."""
        directory = shlex.quote(self.job_directory)
        print_job_connection_info(
            job_id=str(self.instance_id),
            watch_command=shlex.join([*self.ssh, f"tail -n 100 -F {directory}/console.log"]),
        )
        print(f"Result on instance {self.instance_id}: {self.job_directory}/result.pkl", flush=True)

    def result(self) -> bytes:
        """Stream the job logs and acknowledge receipt of the serialized return value."""
        stream_logs_command = shlex.join(
            [
                "/tmp/socialjev/bin/python",
                "-u",
                "-c",
                (
                    "from social_jev.integrations.vast import stream_job_logs; "
                    "import sys; stream_job_logs(sys.argv[1])"
                ),
                self.job_directory,
            ]
        )
        process = subprocess.run([*self.ssh, stream_logs_command], check=False)
        process.check_returncode()
        send_result_command = shlex.join(
            [
                "/tmp/socialjev/bin/python",
                "-u",
                "-c",
                (
                    "from social_jev.integrations.vast import send_result; "
                    "import sys; send_result(sys.argv[1])"
                ),
                self.job_directory,
            ]
        )
        print("Downloading result.", flush=True)
        with subprocess.Popen(
            [*self.ssh, send_result_command],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as transfer:
            assert transfer.stdout is not None
            assert transfer.stdin is not None
            header_size = struct.calcsize("!Q")
            header = transfer.stdout.read(header_size)
            if len(header) != header_size:
                message = "Connection closed before receiving the result size"
                raise ConnectionError(message)
            result_size = struct.unpack("!Q", header)[0]
            serialized_result = transfer.stdout.read(result_size)
            if len(serialized_result) != result_size:
                message = "Connection closed before receiving the complete result"
                raise ConnectionError(message)
            transfer.stdin.write(b"\x01")
            transfer.stdin.flush()
            confirmed = transfer.stdout.readline() == b"confirmed\n"
        print("Result received.", flush=True)
        print_job_completion(
            job_id=str(self.instance_id),
            storage=(
                "The instance will be destroyed, including its disk."
                if confirmed and self.on_completion == "destroy"
                else "Receipt acknowledgement could not be confirmed; check the Vast console "
                "for the instance status."
                if not confirmed
                else "The instance stops and retains its disk."
            ),
        )
        return serialized_result

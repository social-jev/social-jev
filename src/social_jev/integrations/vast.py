"""Execute complete Python functions on a Vast.ai rental."""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import sys
from contextlib import ExitStack, suppress
from pathlib import Path
from time import monotonic, sleep
from typing import Any
from urllib.request import Request, urlopen

from .jobs import ComputeProvider, remote_requirements
from .utils import (
    print_job_completion,
    print_job_connection_info,
    write_temporary_pickled_arguments,
)

DEFAULT_IMAGE = "vastai/base-image:cuda-13.2-mini-py312-2026-10-23"


class VastAI(ComputeProvider):
    """A decorator for running a complete function on a Vast.ai rental.

    Calls stream logs and retrieve the return value. Jobs survive client disconnects.
    The rental stops after completion and retains its disk until explicitly destroyed.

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
        requirements: Additional Python requirements installed alongside SocialJev.
        instance_id: Existing rental to restart and reuse, with its disk retained.
        **kwargs: Vast instance options such as image and disk. Disk defaults
            to 40 GB and is also used to price offers. With a custom image, set
            onstart_cmd to its startup command; SSH mode does not run the image's
            entrypoint automatically.

    """

    def __init__(
        self,
        *,
        requirements: list[str] | None = None,
        instance_id: int | None = None,
        **kwargs: Any,
    ):
        self.requirements = requirements or []
        self.instance_id = instance_id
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
            "disk": 40,
            "cancel_unavail": True,
            # SSH mode skips environment and SSH-key setup; run it without optional updates.
            "onstart_cmd": (
                "/opt/instance-tools/bin/entrypoint.sh --no-update-vast --no-update-portal"
            ),
        } | kwargs
        self.max_hourly_price = max_hourly_price

    def submit_function(self, serialized_call: bytes) -> VastJob:
        """Submit a detached process; completion stops the rental remotely."""
        from vastai import (  # noqa: PLC0415
            VastAI as VastSDK,
        )

        vast = VastSDK()
        with (
            write_temporary_pickled_arguments(serialized_call) as arguments_path,
            ExitStack() as setup,
        ):
            if self.instance_id is None:
                offer = self.select_offer(vast)
                rental = vast.create_instance(
                    id=offer["id"],
                    ssh=True,
                    direct=True,
                    **self.rental_options,
                )
                instance_id = rental["new_contract"]
                setup.callback(destroy_instance, vast, instance_id)
            else:
                instance_id = self.instance_id
                setup.callback(vast.stop_instance, id=instance_id)
                instance = vast.show_instance(id=instance_id)
                assert instance is not None
                if instance["cur_state"] == "stopped":
                    response = vast.start_instance(id=instance_id)
                    if not response["success"]:
                        message = f"Could not start Vast.ai instance {instance_id}"
                        raise RuntimeError(message)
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
                    *remote_requirements(self.requirements),
                ]
            )
            python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
            setup_command = (
                f"uv venv --python {python_version} "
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
            execute_command = shlex.join(
                [
                    "/tmp/socialjev/bin/python",
                    "-u",
                    "-c",
                    (
                        "from social_jev.integrations.vast import execute_and_stop_instance; "
                        "import sys; execute_and_stop_instance(sys.argv[1])"
                    ),
                    job_directory,
                ]
            )
            # the process owns cleanup once submission starts, even if the SSH reply is lost
            setup.pop_all()
            subprocess.run(
                [
                    *ssh,
                    (
                        f": > {quoted_directory}/console.log; "
                        f"nohup {execute_command} >> {quoted_directory}/console.log "
                        "2>&1 < /dev/null &"
                    ),
                ],
                check=True,
            )
        return VastJob(instance_id, ssh, job_directory)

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


def execute_and_stop_instance(job_directory: str) -> None:
    """Function execution supervised on the rental, independent of the SSH watcher."""
    directory = Path(job_directory)
    instance_id = int(os.environ["CONTAINER_ID"])
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-u",
                "-c",
                (
                    "from social_jev.integrations.jobs import execute_from_file; "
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
        # allow a connected client to retrieve the result before stopping SSH
        for _ in range(60):
            if (directory / "completion-observed").exists():
                break
            sleep(1)
    finally:
        # the SDK's image dependencies conflict with vLLM; stopping needs only this API call
        request = Request(
            f"https://console.vast.ai/api/v0/instances/{instance_id}/",
            data=b'{"state": "stopped"}',
            headers={
                "Authorization": f"Bearer {os.environ['CONTAINER_API_KEY']}",
                "Content-Type": "application/json",
            },
            method="PUT",
        )
        with urlopen(request, timeout=30) as response:
            stopped = json.load(response)
        if not stopped["success"]:
            message = f"Could not stop Vast.ai instance {instance_id}; check the Vast.ai console"
            raise RuntimeError(message)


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


class VastJob:
    """SSH observation and result retrieval for an independently running rental."""

    def __init__(self, instance_id: int, ssh: list[str], job_directory: str):
        self.instance_id = instance_id
        self.ssh = ssh
        self.job_directory = job_directory

    def print_connection_info(self) -> None:
        directory = shlex.quote(self.job_directory)
        print_job_connection_info(
            job_id=str(self.instance_id),
            watch_command=shlex.join([*self.ssh, f"tail -n 100 -F {directory}/console.log"]),
        )
        print(f"Result on instance {self.instance_id}: {self.job_directory}/result.pkl", flush=True)

    def result(self) -> bytes:
        directory = shlex.quote(self.job_directory)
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
        serialized_result = subprocess.run(
            [*self.ssh, f"cat {directory}/result.pkl"],
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
        # a lost connection leaves the result on disk and the remote stop timer running
        with suppress(subprocess.TimeoutExpired, OSError):
            subprocess.run(
                [*self.ssh, f"touch {directory}/completion-observed"], check=False, timeout=5
            )
        print_job_completion(
            job_id=str(self.instance_id),
            storage="The instance stops automatically. Its disk remains and incurs storage "
            "charges. Restart it to retrieve files, or destroy it to delete them.",
        )
        return serialized_result

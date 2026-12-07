"""Execute complete Python functions on Hugging Face Jobs."""

from __future__ import annotations

import shlex
import sys
from secrets import token_urlsafe
from time import sleep
from typing import Any

import cloudpickle

from .core import ComputeProvider, execute_from_file
from .utils import (
    print_job_completion,
    print_job_connection_info,
    remote_requirements,
    write_temporary_pickled_arguments,
)

# --- Job submission ----------------------------------------------------------


class HuggingFaceJobs(ComputeProvider):
    """A decorator for executing a Python function on Hugging Face Jobs.

    Calling the decorated function runs its entire body remotely, streams
    its logs, and returns its result. Losing the local connection does not
    cancel the remote function.

    Arguments and return values are transferred through a private Hub bucket.
    Arguments are deleted after loading, and return values after successful
    retrieval. Failed deliveries retain their result for recovery. Files
    explicitly saved by the function are not deleted.

    Use @HuggingFaceJobs(...).endpoint() on a function returning a SocialJev
    model to deploy an HTTPS inference server instead. It remains available
    until model.stop() or the configured job timeout. Inference requests use
    the server directly; their results are not saved to the argument bucket.

    Prerequisites:
        - Install `social-jev[compute]` with `uv pip install`.
        - Enable Hugging Face Jobs billing.
        - Authenticate with `uv run hf auth login`, using a token with Jobs
          and bucket permissions.

    Args:
        requirements: Additional Python packages to install remotely.
            SocialJev and its workload dependencies are installed automatically.
            Include any project packages imported by the decorated function.
        **kwargs: Jobs options, including flavor, timeout, image, volumes and secrets.
            The default flavor is "h200". The submission credential is supplied
            remotely as HF_TOKEN unless secrets already specifies HF_TOKEN.

    Examples:
        >>> @HuggingFaceJobs(flavor="h200", timeout="1h")  # doctest: +SKIP
        ... def main(repo, requests):
        ...     model = SocialJev.from_pretrained(repo, backend="vllm")
        ...     return model.query(requests)
        >>> results = main(repo, requests)  # doctest: +SKIP
    """

    def __init__(self, *, requirements: list[str] | None = None, **kwargs: Any):
        self.requirements = requirements or []
        python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
        self.options: dict[str, Any] = {
            "image": f"python:{python_version}",
            "flavor": "h200",
        } | kwargs

    def submit_function(self, serialized_call: bytes) -> HuggingFaceJob:
        """Stage the function and submit a job with a writable result directory."""
        return self.submit_job(serialized_call)

    def deploy_endpoint(self, serialized_call: bytes, token: str) -> str:
        """Expose the shared server through the Jobs HTTPS proxy."""
        from huggingface_hub.utils import (  # noqa: PLC0415
            build_hf_headers,
            get_session,
            hf_raise_for_status,
        )

        from .core import serve_endpoint  # noqa: PLC0415

        call = cloudpickle.dumps((serve_endpoint, (serialized_call, token), {}))
        job = self.submit_job(call, endpoint=True)
        print(f"HF job: {job.job.owner.name}/{job.job.id}", flush=True)
        # HF accepts public port updates only after allocating the job.
        while True:
            status = job.api.inspect_job(job_id=job.job.id, namespace=job.job.owner.name).status
            if status.stage == "RUNNING":
                break
            if status.stage != "SCHEDULING":
                message = f"HF endpoint failed to start: {status.stage}: {status.message}"
                raise RuntimeError(message)
            sleep(2)
        # Transformers requires Hub <2; use the same REST call as Hub 2.1's
        # update_job_expose() without upgrading the model-loading dependency.
        ports = list(dict.fromkeys([*(self.options.get("expose") or []), 8000]))
        response = get_session().put(
            f"{job.api.endpoint}/api/jobs/{job.job.owner.name}/{job.job.id}/expose",
            headers=build_hf_headers(token=job.api.token),
            json={"ports": ports, "portsPublic": [8000]},
            timeout=30,
        )
        hf_raise_for_status(response)
        return f"https://{job.job.id}--8000.hf.jobs"

    def submit_job(self, serialized_call: bytes, *, endpoint: bool = False) -> HuggingFaceJob:
        """Upload a function once and start its worker with the configured resources."""
        from huggingface_hub import HfApi, get_token  # noqa: PLC0415
        from huggingface_hub.errors import HfHubHTTPError  # noqa: PLC0415

        options = self.options.copy()
        api = HfApi(token=options.pop("token", True))
        namespace = options.get("namespace") or api.whoami()["name"]
        bucket = f"{namespace}/jobs-artifacts"
        api.create_bucket(bucket_id=bucket, exist_ok=True, private=True)
        if not api.bucket_info(bucket_id=bucket).private:
            message = "The jobs-artifacts bucket must be private for serialized function calls"
            raise ValueError(message)
        folder = token_urlsafe(24)
        with write_temporary_pickled_arguments(serialized_call) as arguments_path:
            arguments_mount = api.sync_job_volume(
                str(arguments_path.parent),
                "/socialjev-job",
                namespace=namespace,
                remote_name=folder,
                read_only=False,
            )
        options["secrets"] = {
            "HF_TOKEN": api.token if isinstance(api.token, str) else get_token(),
            **(options.get("secrets") or {}),
        }
        options["volumes"] = [*(options.get("volumes") or []), arguments_mount]
        requirements = remote_requirements(self.requirements)
        entrypoint = "execute_hub_function"
        if endpoint:
            options["expose"] = list(dict.fromkeys([*(options.get("expose") or []), 8000]))
            requirements.extend(["fastapi", "uvicorn"])
            entrypoint = "serve_hub_endpoint"
        install_command = shlex.join(["uv", "pip", "install", "--system", *requirements])
        execute_command = shlex.join(
            [
                "python",
                "-u",
                "-c",
                (
                    f"from social_jev.integrations.huggingface import {entrypoint}; "
                    f"import sys; {entrypoint}('/socialjev-job', sys.argv[1], sys.argv[2])"
                ),
                bucket,
                folder,
            ]
        )
        command = [
            "sh",
            "-c",
            (f"python -m pip install uv && {install_command} && exec {execute_command}"),
        ]
        try:
            job = api.run_job(command=command, **options)
        except HfHubHTTPError as error:
            # explicit rejection means no job can still need these arguments
            if error.response.status_code in {400, 401, 402, 403, 404, 422, 429}:
                api.batch_bucket_files(bucket, delete=[f"{folder}/arguments.pkl"])
            raise
        return HuggingFaceJob(api, job, bucket, folder)


# --- Remote execution --------------------------------------------------------


def execute_hub_function(job_directory: str, bucket: str, folder: str) -> None:
    """Load the submitted call and remove its bucket copy before execution."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    api = HfApi()

    def delete_arguments():
        api.batch_bucket_files(bucket, delete=[f"{folder}/arguments.pkl"])

    execute_from_file(job_directory, delete_arguments=delete_arguments)


def serve_hub_endpoint(job_directory: str, bucket: str, folder: str) -> None:
    """Delete the uploaded factory, then serve until an explicit shutdown request."""
    from pathlib import Path  # noqa: PLC0415

    from huggingface_hub import HfApi  # noqa: PLC0415

    from .core import execute_decorated_user_function  # noqa: PLC0415

    serialized_call = Path(job_directory, "arguments.pkl").read_bytes()
    HfApi().batch_bucket_files(bucket, delete=[f"{folder}/arguments.pkl"])
    execute_decorated_user_function(serialized_call)


# --- Job monitoring and result retrieval -------------------------------------


class HuggingFaceJob:
    """Job observation and return-value retrieval through the Hub bucket."""

    def __init__(self, api, job, bucket: str, folder: str):
        self.api = api
        self.job = job
        self.bucket = bucket
        self.folder = folder

    def print_connection_info(self) -> None:
        print_job_connection_info(
            job_id=f"{self.job.owner.name}/{self.job.id}",
            watch_command=(
                f"uv run hf jobs logs {self.job.id} --namespace {self.job.owner.name} --follow"
            ),
        )
        print(f"Result: hf://buckets/{self.bucket}/{self.folder}/result.pkl", flush=True)

    def result(self) -> bytes:
        from huggingface_hub import HfFileSystem  # noqa: PLC0415

        job_id, namespace = self.job.id, self.job.owner.name
        for line in self.api.fetch_job_logs(job_id=job_id, namespace=namespace, follow=True):
            print(line, flush=True)
        finished_job = self.api.wait_for_job(job_id=job_id, namespace=namespace)
        if finished_job.status.stage != "COMPLETED":
            message = f"Remote function failed: {finished_job.status.message}"
            raise RuntimeError(message)
        filesystem = HfFileSystem(token=self.api.token)
        print("Downloading result.", flush=True)
        with filesystem.open(f"buckets/{self.bucket}/{self.folder}/result.pkl", "rb") as result:
            serialized_result = result.read()
        print("Result received.", flush=True)
        # disconnects leave the result available for later retrieval with Hub tools
        self.api.batch_bucket_files(
            self.bucket,
            delete=[f"{self.folder}/result.pkl"],
        )
        print_job_completion(
            job_id=f"{namespace}/{job_id}",
            storage="Files on persistent Hub storage remain there and may incur storage charges.",
        )
        return serialized_result

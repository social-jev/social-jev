"""Execute complete Python functions on Modal."""

from __future__ import annotations

import sys
from contextlib import ExitStack
from secrets import token_urlsafe
from typing import Any

from .core import ComputeProvider
from .utils import print_job_completion, print_job_connection_info, remote_requirements


class Modal(ComputeProvider):
    """A decorator for executing a Python function on Modal.

    Calling the decorated function runs its entire body remotely, streams
    its logs, and returns its result. Losing the local connection does not
    cancel the remote function.

    Files saved to explicitly mounted volumes remain available after the
    job finishes. No persistent volume is created automatically.

    Use @Modal(...).endpoint() on a function returning a SocialJev model to
    deploy an HTTPS inference server instead. One GPU container stays running,
    including between requests, until model.stop() stops the deployment.

    Prerequisites:
        - Install `social-jev[compute]` with `uv pip install`.
        - Enable GPU billing on Modal.
        - Authenticate with `uv run modal setup`.

    Args:
        requirements: Additional Python packages to install remotely.
            SocialJev and its workload dependencies are installed automatically.
            Include any project packages imported by the decorated function.
        **kwargs: Modal function options, including gpu, image, secrets, volumes,
            and timeout. The default GPU setting is "H100!". Use "H100:2" for two GPUs.

    Examples:
        Run a batch of requests in a single remote job.

        >>> from social_jev import SocialJev
        >>> from social_jev.integrations import Modal
        >>> @Modal(gpu="H100!")
        ... def classify(requests):
        ...     model = SocialJev.from_pretrained(
        ...         "social-jev/social-jev-0.6B-preview", backend="vllm"
        ...     )
        ...     return model.query(requests)
        >>> results = classify(requests)  # doctest: +SKIP
    """

    def __init__(self, *, requirements: list[str] | None = None, **kwargs: Any):
        self.requirements = requirements or []
        self.options: dict[str, Any] = {"gpu": "H100!", "max_containers": 1} | kwargs

    def submit_function(self, serialized_call: bytes) -> ModalJob:
        """Submit a detached function with the configured image and storage."""
        import modal  # noqa: PLC0415 -- optional provider SDK.

        options = self.function_options()
        options["retries"] = 0
        volumes = options.get("volumes", {})
        app = modal.App("social-jev")

        def execute_and_commit_volumes(serialized_call):
            from social_jev.integrations.core import (  # noqa: PLC0415
                execute_decorated_user_function,
            )

            try:
                return execute_decorated_user_function(serialized_call)
            finally:
                for volume in volumes.values():
                    volume.commit()

        function = app.function(serialized=True, include_source=False, **options)(
            execute_and_commit_volumes
        )
        with ExitStack() as startup:
            startup.enter_context(modal.enable_output())
            startup.enter_context(app.run(detach=True))
            call = function.spawn(serialized_call)
            session = startup.pop_all()
        return ModalJob(app, call, session)

    def function_options(self) -> dict:
        """Build the shared environment for functions and inference endpoints."""
        import modal  # noqa: PLC0415

        options = self.options.copy()
        python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
        image = options.pop("image", None)
        if image is None:
            image = modal.Image.debian_slim(python_version=python_version)
        options["image"] = image.uv_pip_install(*remote_requirements(self.requirements))
        return options

    def deploy_endpoint(self, serialized_call: bytes, token: str, *, startup: ExitStack) -> str:
        """Deploy one warm model behind Modal's HTTPS proxy."""
        import modal  # noqa: PLC0415

        name = f"social-jev-endpoint-{token_urlsafe(8).lower()}"
        app = modal.App(name)
        options = self.function_options()
        options["image"] = options["image"].uv_pip_install("fastapi", "uvicorn")
        options.update(min_containers=1, max_containers=1)

        def serve():
            from social_jev.integrations.core import RemoteInferenceServer  # noqa: PLC0415

            def stop():
                modal.App.lookup(name).stop()

            return RemoteInferenceServer(serialized_call, token, stop).app

        function = app.function(serialized=True, include_source=False, **options)(
            modal.concurrent(max_inputs=100)(modal.asgi_app()(serve))
        )
        try:
            with modal.enable_output():
                app.deploy()
        finally:
            if app.app_id is not None:
                startup.callback(app.stop)
        endpoint = function.get_web_url()
        assert endpoint is not None
        return endpoint


class ModalJob:
    """A detached Modal function call with its local log stream."""

    def __init__(self, app, call, session: ExitStack):
        self.app = app
        self.call = call
        self.session = session

    def print_connection_info(self) -> None:
        """Print the call ID, dashboard URL and command for following the app logs."""
        print_job_connection_info(
            job_id=self.call.object_id,
            watch_command=f"uv run modal app logs {self.app.app_id} --follow",
            dashboard_url=self.app.get_dashboard_url(),
        )

    def result(self) -> bytes:
        """Wait for the return value and close the local streaming session."""
        try:
            result = self.call.get()
        finally:
            # closing observation does not cancel a detached Modal app
            self.session.close()
        print_job_completion(
            job_id=self.call.object_id,
            storage="Files on mounted Modal volumes remain there and may incur storage charges.",
        )
        return result

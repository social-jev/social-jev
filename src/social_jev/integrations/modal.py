"""Execute complete Python functions on Modal."""

from __future__ import annotations

import sys
from contextlib import ExitStack
from typing import Any

from .jobs import ComputeProvider, remote_requirements
from .utils import print_job_completion, print_job_connection_info


class Modal(ComputeProvider):
    """A decorator for executing a Python function on Modal.

    Calling the decorated function runs its entire body remotely, streams
    its logs, and returns its result. Losing the local connection does not
    cancel the remote function.

    Files saved to explicitly mounted volumes remain available after the
    job finishes. No persistent volume is created automatically.

    Prerequisites:
        - Install `social-jev[compute]` with `uv pip install`.
        - Enable GPU billing on Modal.
        - Authenticate with `uv run modal setup`.

    Args:
        requirements: Additional Python packages to install remotely.
            SocialJev and its workload dependencies are installed automatically.
            Include any project packages imported by the decorated function.
        **kwargs: Modal function options, including gpu, image, secrets, volumes,
            and timeout. The default GPU setting is "H100!"; use "H100:2" for two GPUs.

    Examples:
        >>> @Modal()  # doctest: +SKIP
        ... def main(repo, requests):
        ...     model = SocialJev.from_pretrained(repo)
        ...     return model.query(requests)
        >>> results = main(repo, requests)  # doctest: +SKIP
    """

    def __init__(self, *, requirements: list[str] | None = None, **kwargs: Any):
        self.requirements = requirements or []
        self.options: dict[str, Any] = {"gpu": "H100!", "max_containers": 1} | kwargs

    def submit_function(self, serialized_call: bytes) -> ModalJob:
        """Submit a detached function with the configured image and storage."""
        import modal  # noqa: PLC0415 -- optional provider SDK.

        options = self.options.copy()
        python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
        image = options.pop("image", None)
        if image is None:
            image = modal.Image.debian_slim(python_version=python_version)
        options["image"] = image.uv_pip_install(*remote_requirements(self.requirements))
        options["retries"] = 0
        volumes = options.get("volumes", {})
        app = modal.App("social-jev")

        def execute_and_commit_volumes(serialized_call):
            from social_jev.integrations.jobs import (  # noqa: PLC0415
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


class ModalJob:
    """Modal's native function result and the local log-streaming session."""

    def __init__(self, app, call, session: ExitStack):
        self.app = app
        self.call = call
        self.session = session

    def print_connection_info(self) -> None:
        print_job_connection_info(
            job_id=self.call.object_id,
            watch_command=f"uv run modal app logs {self.app.app_id} --follow",
            dashboard_url=self.app.get_dashboard_url(),
        )

    def result(self) -> bytes:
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

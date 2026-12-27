"""Exercise job submission and persisted results without calling Hugging Face."""

import os
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import cloudpickle
import pytest

from social_jev.exceptions import ConfigurationError
from social_jev.integrations import HuggingFaceJobs
from social_jev.integrations.core import execute_decorated_user_function


@pytest.fixture
def hub(monkeypatch):
    import huggingface_hub  # noqa: PLC0415

    api = create_autospec(huggingface_hub.HfApi, instance=True)
    api.endpoint = "https://huggingface.co"
    api.token = "test-token"
    api.bucket_info.return_value.private = True
    api.run_job.return_value = SimpleNamespace(id="job", owner=SimpleNamespace(name="org"))
    api.wait_for_job.return_value.status = SimpleNamespace(stage="COMPLETED", message="")
    api.fetch_job_logs.return_value = iter(["remote output", "next line"])
    filesystem = Mock()

    def sync(directory, mount, **kwargs):
        assert mount == "/socialjev-job"
        assert kwargs["read_only"] is False
        result = execute_decorated_user_function(Path(directory, "arguments.pkl").read_bytes())
        filesystem.open.return_value = BytesIO(result)
        return SimpleNamespace(source="org/jobs-artifacts", path=kwargs["remote_name"])

    api.sync_job_volume.side_effect = sync
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_kwargs: api)
    monkeypatch.setattr(huggingface_hub, "HfFileSystem", lambda **_kwargs: filesystem)
    return api, filesystem


def test_hub_returns_result_and_removes_transport_files(hub, capsys):
    api, filesystem = hub
    assert HuggingFaceJobs(namespace="org")(lambda: {"accuracy": 0.8})() == {"accuracy": 0.8}
    command = api.run_job.call_args.kwargs["command"][-1]
    assert "execute_hub_function" in command
    assert "/socialjev-job" in command
    deleted = api.batch_bucket_files.call_args.kwargs["delete"]
    assert [name.split("/")[-1] for name in deleted] == ["result.pkl"]
    assert filesystem.open.call_args.args[0].endswith("/result.pkl")
    assert "remote output\nnext line\n" in capsys.readouterr().out
    api.cancel_job.assert_not_called()


@pytest.mark.parametrize("error", [KeyboardInterrupt, ConnectionError])
def test_hub_disconnect_preserves_job_and_result(hub, error):
    api, _filesystem = hub
    api.fetch_job_logs.side_effect = error
    with pytest.raises(error):
        HuggingFaceJobs(namespace="org")(lambda: 1)()
    api.cancel_job.assert_not_called()
    api.batch_bucket_files.assert_not_called()


def test_hub_failed_job_reports_error_without_reading_result(hub):
    api, filesystem = hub
    api.wait_for_job.return_value.status = SimpleNamespace(stage="ERROR", message="worker died")
    with pytest.raises(RuntimeError, match="worker died"):
        HuggingFaceJobs(namespace="org")(lambda: None)()
    filesystem.open.assert_not_called()


def test_hub_refuses_public_argument_bucket(hub):
    api, _filesystem = hub
    api.bucket_info.return_value.private = False
    with pytest.raises(ConfigurationError, match="private"):
        HuggingFaceJobs(namespace="org").submit_function(cloudpickle.dumps((print, (), {})))
    api.sync_job_volume.assert_not_called()


def test_hub_removes_arguments_before_function_runs(monkeypatch, tmp_path, hub):
    from social_jev.integrations import huggingface  # noqa: PLC0415

    api, _filesystem = hub
    monkeypatch.setenv("HF_TOKEN", "test-token")
    (tmp_path / "arguments.pkl").write_bytes(b"call")

    def execute(serialized_call):
        assert serialized_call == b"call"
        assert os.environ["HF_TOKEN"] == "test-token"
        api.batch_bucket_files.assert_called_once_with(
            "org/jobs-artifacts", delete=["job/arguments.pkl"]
        )
        return b"result"

    monkeypatch.setattr("social_jev.integrations.core.execute_decorated_user_function", execute)
    huggingface.execute_hub_function(str(tmp_path), "org/jobs-artifacts", "job")
    assert (tmp_path / "result.pkl").read_bytes() == b"result"


def test_failed_download_does_not_delete_result(hub):
    api, filesystem = hub
    filesystem.open.side_effect = ConnectionError("download failed")
    with pytest.raises(ConnectionError, match="download failed"):
        HuggingFaceJobs(namespace="org")(lambda: None)()
    api.batch_bucket_files.assert_not_called()


@pytest.mark.parametrize("remote_token", [None, "explicit-remote-token"])
def test_hub_uses_standard_token_without_overriding_user_secrets(hub, remote_token):
    api, _filesystem = hub
    secrets = {"OTHER_SECRET": "preserved"}
    if remote_token is not None:
        secrets["HF_TOKEN"] = remote_token
    HuggingFaceJobs(namespace="org", secrets=secrets)(lambda: None)()
    assert api.run_job.call_args.kwargs["secrets"] == {
        "HF_TOKEN": remote_token or "test-token",
        "OTHER_SECRET": "preserved",
    }


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 422, 429, 408, 500, 503])
def test_submission_cleans_arguments_only_after_definitive_rejection(hub, status):
    from huggingface_hub.errors import HfHubHTTPError  # noqa: PLC0415
    from huggingface_hub.utils import httpx  # noqa: PLC0415

    api, _filesystem = hub
    response = httpx.Response(status, request=httpx.Request("POST", "https://example.invalid/jobs"))
    error = HfHubHTTPError("submission failed", response=response)
    api.run_job.side_effect = error
    with pytest.raises(HfHubHTTPError) as caught:
        HuggingFaceJobs(namespace="org").submit_function(cloudpickle.dumps((str, (), {})))
    assert caught.value is error
    if status in {408, 500, 503}:
        api.batch_bucket_files.assert_not_called()
    else:
        folder = api.sync_job_volume.call_args.kwargs["remote_name"]
        api.batch_bucket_files.assert_called_once_with(
            "org/jobs-artifacts", delete=[f"{folder}/arguments.pkl"]
        )


def test_submission_connection_failure_preserves_arguments(hub):
    api, _filesystem = hub
    api.run_job.side_effect = ConnectionError("connection lost")
    with pytest.raises(ConnectionError, match="connection lost"):
        HuggingFaceJobs(namespace="org").submit_function(cloudpickle.dumps((str, (), {})))
    api.batch_bucket_files.assert_not_called()


def test_hub_endpoint_exposes_authenticated_server_without_result_download(hub):
    api, filesystem = hub
    staged = []

    def stage(directory, _mount, **_kwargs):
        staged.append(Path(directory, "arguments.pkl").read_bytes())
        return "mount"

    api.sync_job_volume.side_effect = stage
    endpoint = HuggingFaceJobs(namespace="org").deploy_endpoint(
        b"factory", "endpoint-token", startup=ExitStack()
    )
    assert endpoint == "https://job--8000.hf.jobs"
    options = api.run_job.call_args.kwargs
    assert options["expose_public"] == [8000]
    assert "serve_hub_endpoint" in options["command"][-1]
    function, args, _kwargs = cloudpickle.loads(staged[0])
    assert function.__name__ == "serve_endpoint"
    assert args == (b"factory", "endpoint-token")
    filesystem.open.assert_not_called()
    api.wait_for_job.assert_not_called()


def test_hub_endpoint_deletes_arguments_and_does_not_save_a_return(tmp_path, hub):
    from social_jev.integrations import huggingface  # noqa: PLC0415

    api, _filesystem = hub
    (tmp_path / "arguments.pkl").write_bytes(cloudpickle.dumps((str, (), {})))
    huggingface.serve_hub_endpoint(str(tmp_path), "org/jobs-artifacts", "job")
    api.batch_bucket_files.assert_called_once_with(
        "org/jobs-artifacts", delete=["job/arguments.pkl"]
    )
    assert not (tmp_path / "result.pkl").exists()


@pytest.mark.parametrize("stage", ["upload", "submit", "ready", "success"])
def test_endpoint_startup_cleans_job_and_arguments(hub, monkeypatch, tmp_path, stage):
    from social_jev.integrations.core import RemoteInferenceClient  # noqa: PLC0415

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    api, _filesystem = hub
    failure = RuntimeError("setup failed")
    api.sync_job_volume.side_effect = failure if stage == "upload" else None
    api.sync_job_volume.return_value = "mount"
    if stage == "submit":
        api.run_job.side_effect = failure
    monkeypatch.setattr(
        RemoteInferenceClient,
        "wait_until_ready",
        Mock(side_effect=failure if stage == "ready" else None),
    )
    if stage == "success":
        model = HuggingFaceJobs().endpoint()(lambda: None)()
        api.cancel_job.assert_not_called()
        api.batch_bucket_files.assert_not_called()
        model.engine.close()
    else:
        with pytest.raises(RuntimeError, match="setup failed"):
            HuggingFaceJobs().endpoint()(lambda: None)()
        api.batch_bucket_files.assert_called_once()
        assert api.batch_bucket_files.call_args.kwargs["delete"][0].endswith("/arguments.pkl")
        if stage == "ready":
            api.cancel_job.assert_called_once_with(job_id="job", namespace="org")
        else:
            api.cancel_job.assert_not_called()

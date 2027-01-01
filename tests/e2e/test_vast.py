"""Exercise rental ownership and result transport without renting compute."""

import os
import struct
import subprocess
import sys
from contextlib import ExitStack
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import requests

from social_jev.exceptions import ConfigurationError, DeploymentError
from social_jev.integrations import VastAI, vast
from social_jev.integrations.core import execute_decorated_user_function


@pytest.fixture
def rental(monkeypatch):
    sdk = Mock()
    sdk.search_offers.return_value = [{"id": 5, "dph_total": 0.5}]
    sdk.create_instance.return_value = {"new_contract": 12}
    sdk.destroy_instance.return_value = {"success": True}
    sdk.start_instance.return_value = {"success": True}
    sdk.stop_instance.return_value = {"success": True}
    sdk.show_instance.return_value = {"cur_state": "stopped"}
    monkeypatch.setattr(vast, "create_vast_client", lambda **_kwargs: sdk)
    monkeypatch.setattr(vast, "wait_for_ssh", lambda *_args: ("host", 22))
    result = []

    def ssh(command, **kwargs):
        output = None
        if "mktemp" in command[-1]:
            output = "/tmp/socialjev-job.example\n"
        elif "cat >" in command[-1]:
            result.append(execute_decorated_user_function(kwargs["stdin"].read()))
        return subprocess.CompletedProcess(command, 0, stdout=output)

    run = Mock(side_effect=ssh)
    monkeypatch.setattr(subprocess, "run", run)

    def download(command, **_kwargs):
        if "send_result" not in command[-1]:
            raise AssertionError(command)
        process = Mock()
        process.stdout = BytesIO(struct.pack("!Q", len(result[0])) + result[0] + b"confirmed\n")
        process.stdin = BytesIO()
        process.__enter__ = Mock(return_value=process)
        process.__exit__ = Mock(return_value=False)
        return process

    monkeypatch.setattr(subprocess, "Popen", download)
    return sdk, run


def test_vast_api_key_stays_out_of_request_urls(monkeypatch):
    monkeypatch.setenv("VAST_API_KEY", "test-key")
    monkeypatch.setenv("VAST_URL", "https://vast.test")

    def reject_request(_session, request, **_kwargs):
        assert request.headers["Authorization"] == "Bearer test-key"
        assert "test-key" not in request.url
        response = requests.Response()
        response.status_code = 403
        response.url = request.url
        response.request = request
        return response

    monkeypatch.setattr(requests.Session, "send", reject_request)
    with pytest.raises(requests.HTTPError) as error:
        VastAI(instance_id=12).submit_function(b"factory")

    assert "test-key" not in str(error.value)


def test_vast_submits_function_and_retrieves_result(rental):
    sdk, run = rental
    assert VastAI(max_hourly_price=1.0)(lambda: {"result": 7})() == {"result": 7}
    sdk.destroy_instance.assert_not_called()
    assert (
        sdk.create_instance.call_args.kwargs["onstart_cmd"]
        == "/opt/instance-tools/bin/entrypoint.sh --no-update-vast --no-update-portal"
    )
    assert any("nohup" in call.args[0][-1] for call in run.call_args_list)
    assert any("uv venv --allow-existing" in call.args[0][-1] for call in run.call_args_list)
    assert "stream_job_logs" in run.call_args.args[0][-1]


@pytest.mark.parametrize("stage", ["setup", "upload", "submit", "watch"])
def test_vast_disconnect_only_destroys_unsubmitted_rental(rental, stage):
    sdk, run = rental
    original = run.side_effect
    marker = {
        "setup": "mktemp",
        "upload": "cat >",
        "submit": "nohup",
        "watch": "stream_job_logs",
    }[stage]

    def disconnect(command, **kwargs):
        if marker in command[-1]:
            raise subprocess.CalledProcessError(255, command)
        return original(command, **kwargs)

    run.side_effect = disconnect
    with pytest.raises(subprocess.CalledProcessError):
        VastAI()(lambda: 1)()
    if stage in {"setup", "upload"}:
        sdk.destroy_instance.assert_called_once_with(id=12)
    else:
        sdk.destroy_instance.assert_not_called()


def test_vast_reuses_and_restarts_existing_rental(rental):
    sdk, _run = rental
    assert VastAI(instance_id=42)(lambda: "resumed")() == "resumed"
    sdk.start_instance.assert_called_once_with(id=42)
    sdk.create_instance.assert_not_called()
    sdk.search_offers.assert_not_called()
    sdk.destroy_instance.assert_not_called()


def test_vast_reused_rental_is_stopped_not_destroyed_on_startup_failure(rental):
    sdk, run = rental
    run.side_effect = ConnectionError("SSH unavailable")
    with pytest.raises(ConnectionError, match="SSH unavailable"):
        VastAI(instance_id=42)(lambda: None)()
    sdk.stop_instance.assert_called_once_with(id=42)
    sdk.destroy_instance.assert_not_called()


@pytest.mark.parametrize("exit_code", [0, 3])
@pytest.mark.parametrize("acknowledged", [False, True])
@pytest.mark.parametrize("on_completion", ["stop", "destroy"])
def test_remote_supervisor_closes_after_delivery(
    monkeypatch, tmp_path, exit_code, acknowledged, on_completion
):
    sdk = Mock()
    sdk.stop_instance.return_value = {"success": True}
    sdk.destroy_instance.return_value = {"success": True}
    monkeypatch.setattr(vast, "create_vast_client", lambda **_kwargs: sdk)
    monkeypatch.setenv("CONTAINER_API_KEY", "test-key")
    monkeypatch.setenv("CONTAINER_ID", "12")
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **_kwargs: subprocess.CompletedProcess(args, exit_code)
    )
    receipt = Mock(return_value=acknowledged)
    monkeypatch.setattr(vast, "wait_for_result_receipt", receipt)
    (tmp_path / "arguments.pkl").write_bytes(b"arguments")
    (tmp_path / "result.tmp").write_bytes(b"partial")
    (tmp_path / "user-checkpoint").write_bytes(b"keep")
    vast.execute_and_close_instance(str(tmp_path), on_completion)
    assert (tmp_path / "exit-code").read_text() == str(exit_code)
    assert not (tmp_path / "arguments.pkl").exists()
    assert not (tmp_path / "result.tmp").exists()
    assert (tmp_path / "user-checkpoint").read_bytes() == b"keep"
    if exit_code == 0 and acknowledged and on_completion == "destroy":
        sdk.destroy_instance.assert_called_once_with(id=12)
        sdk.stop_instance.assert_not_called()
    else:
        sdk.stop_instance.assert_called_once_with(id=12)
        sdk.destroy_instance.assert_not_called()
    assert receipt.call_count == (exit_code == 0)


def test_watcher_returns_remote_failure(tmp_path, capsys):
    (tmp_path / "console.log").write_text("function failed\n")
    (tmp_path / "exit-code").write_text("3")
    with pytest.raises(SystemExit) as error:
        vast.stream_job_logs(str(tmp_path))
    assert error.value.code == 3
    assert capsys.readouterr().out == "function failed\n"


@pytest.mark.parametrize("direct", [False, True])
def test_ssh_readiness_retries_until_authenticated(monkeypatch, direct):
    sdk = Mock()
    sdk.show_instance.return_value = (
        {
            "actual_status": "running",
            "public_ipaddr": "host",
            "ports": {"22/tcp": [{"HostPort": "22"}]},
        }
        if direct
        else {"actual_status": "running", "ssh_host": "host", "ssh_port": 22}
    )
    connection = Mock(side_effect=[SimpleNamespace(returncode=255), SimpleNamespace(returncode=0)])
    monkeypatch.setattr(subprocess, "run", connection)
    monkeypatch.setattr(vast, "sleep", lambda _seconds: None)
    assert vast.wait_for_ssh(sdk, 12, vast.monotonic() + 10) == ("host", 22)
    assert connection.call_count == 2
    assert connection.call_args.args[0][-1] == "true"


def test_ssh_readiness_times_out_without_connecting(monkeypatch):
    sdk = Mock()
    connection = Mock()
    monkeypatch.setattr(subprocess, "run", connection)
    with pytest.raises(DeploymentError, match="did not become ready"):
        vast.wait_for_ssh(sdk, 12, vast.monotonic() - 1)
    connection.assert_not_called()


def test_offer_selection_respects_price_and_disk():
    sdk = Mock()
    sdk.search_offers.return_value = [{"id": 5, "dph_total": 0.5}]
    provider = VastAI(max_hourly_price=1, disk=80)
    assert provider.select_offer(sdk)["id"] == 5
    assert "dph_total<=1" in sdk.search_offers.call_args.kwargs["query"]
    assert sdk.search_offers.call_args.kwargs["storage"] == 80
    sdk.search_offers.return_value = []
    with pytest.raises(DeploymentError, match=r"No Vast\.ai offer"):
        provider.select_offer(sdk)


def test_custom_image_startup_command_is_preserved():
    provider = VastAI(image="custom/image", onstart_cmd="/app/start.sh", disk=80)
    assert provider.rental_options["onstart_cmd"] == "/app/start.sh"
    assert provider.rental_options["disk"] == 80


@pytest.mark.parametrize("acknowledge", [True, False])
def test_result_transfer_keeps_shutdown_waiting_until_delivery_finishes(tmp_path, acknowledge):
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    payload = b"result" * 100_000
    (tmp_path / "result.pkl").write_bytes(payload)
    command = [
        sys.executable,
        "-u",
        "-c",
        (
            "from social_jev.integrations.vast import send_result; "
            "import sys; send_result(sys.argv[1], acknowledgement_timeout=0.2)"
        ),
        str(tmp_path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as sender:
        assert sender.stdout is not None
        assert sender.stdin is not None
        size = struct.unpack("!Q", sender.stdout.read(8))[0]
        assert size == len(payload)
        with ThreadPoolExecutor(max_workers=1) as executor:
            receipt = executor.submit(vast.wait_for_result_receipt, tmp_path, grace_seconds=0.01)
            # The pipe fills while the laptop is slow to read. Shutdown must still wait.
            with pytest.raises(TimeoutError):
                receipt.result(timeout=0.1)
            assert sender.stdout.read(size) == payload
            if acknowledge:
                sender.stdin.write(b"\x01")
                sender.stdin.flush()
                assert sender.stdout.readline() == b"confirmed\n"
            assert receipt.result(timeout=5) is acknowledge
        assert sender.wait(timeout=5) == 0
    assert (tmp_path / "result.pkl").exists() is not acknowledge


def test_disconnected_transfer_preserves_result(tmp_path):
    (tmp_path / "result.pkl").write_bytes(b"saved result")
    command = [
        sys.executable,
        "-u",
        "-c",
        (
            "from social_jev.integrations.vast import send_result; "
            "import sys; send_result(sys.argv[1])"
        ),
        str(tmp_path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as sender:
        assert sender.stdout is not None
        assert sender.stdin is not None
        size = struct.unpack("!Q", sender.stdout.read(8))[0]
        assert sender.stdout.read(size) == b"saved result"
        sender.stdin.close()
        assert sender.wait(timeout=5) == 0
    assert vast.wait_for_result_receipt(tmp_path, grace_seconds=0) is False
    assert (tmp_path / "result.pkl").read_bytes() == b"saved result"


def test_no_download_closes_delivery_without_deleting_result(tmp_path):
    (tmp_path / "result.pkl").write_bytes(b"saved result")
    assert vast.wait_for_result_receipt(tmp_path, grace_seconds=0) is False
    assert (tmp_path / "result.pkl").exists()
    with pytest.raises(RuntimeError, match="delivery closed"):
        vast.send_result(str(tmp_path))


def test_existing_environment_can_be_prepared_again(tmp_path):
    environment = tmp_path / "venv"
    command = [
        "uv",
        "venv",
        "--offline",
        "--allow-existing",
        "--python",
        sys.executable,
        "--system-site-packages",
        str(environment),
    ]
    subprocess.run(command, check=True, capture_output=True)
    saved_file = environment / "existing-file"
    saved_file.write_text("preserved")
    subprocess.run(command, check=True, capture_output=True)
    assert saved_file.read_text() == "preserved"


def test_unrecognized_acknowledgement_does_not_block_or_delete_result(tmp_path):
    (tmp_path / "result.pkl").write_bytes(b"saved result")
    command = [
        sys.executable,
        "-u",
        "-c",
        (
            "from social_jev.integrations.vast import send_result; "
            "import sys; send_result(sys.argv[1], acknowledgement_timeout=0.1)"
        ),
        str(tmp_path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as sender:
        assert sender.stdout is not None
        assert sender.stdin is not None
        size = struct.unpack("!Q", sender.stdout.read(8))[0]
        assert sender.stdout.read(size) == b"saved result"
        sender.stdin.write(b"r")
        sender.stdin.flush()
        assert sender.wait(timeout=5) == 0
    assert (tmp_path / "result.pkl").read_bytes() == b"saved result"


def test_vast_endpoint_runs_server_in_detached_process(rental):
    import cloudpickle  # noqa: PLC0415

    sdk, run = rental
    uploaded = []

    def ssh(command, **kwargs):
        output = ""
        if "mktemp" in command[-1]:
            output = "/tmp/endpoint\n"
        elif "cat >" in command[-1]:
            uploaded.append(kwargs["stdin"].read())
        elif "endpoint.txt" in command[-1]:
            output = "https://model.trycloudflare.com\n"
        return subprocess.CompletedProcess(command, 0, stdout=output)

    run.side_effect = ssh
    assert (
        VastAI().deploy_endpoint(b"factory", "token", startup=ExitStack())
        == "https://model.trycloudflare.com"
    )
    assert cloudpickle.loads(uploaded[0]) == (b"factory", "token")
    assert any(
        "nohup" in call.args[0][-1] and "serve_instance_endpoint" in call.args[0][-1]
        for call in run.call_args_list
    )
    sdk.stop_instance.assert_not_called()
    sdk.destroy_instance.assert_not_called()


@pytest.mark.parametrize("on_completion", ["stop", "destroy"])
def test_vast_endpoint_shutdown_closes_rental_without_saving_result(
    monkeypatch, tmp_path, on_completion
):
    import cloudpickle  # noqa: PLC0415

    sdk = Mock()
    sdk.stop_instance.return_value = {"success": True}
    sdk.destroy_instance.return_value = {"success": True}
    monkeypatch.setattr(vast, "create_vast_client", lambda **_kwargs: sdk)
    monkeypatch.setenv("CONTAINER_API_KEY", "container-key")
    monkeypatch.setenv("CONTAINER_ID", "12")
    (tmp_path / "arguments.pkl").write_bytes(cloudpickle.dumps((b"factory", "token")))
    tunnel = Mock()

    def start_tunnel(command, **kwargs):
        assert command[0] == "/opt/instance-tools/bin/cloudflared"
        kwargs["stdout"].write("https://model.trycloudflare.com\n")
        kwargs["stdout"].flush()
        context = MagicMock()
        context.__enter__.return_value = tunnel
        return context

    monkeypatch.setattr(subprocess, "Popen", start_tunnel)

    def serve(call, token, **kwargs):
        assert call == b"factory"
        assert token == "token"
        assert kwargs["host"] == "127.0.0.1"
        assert not (tmp_path / "arguments.pkl").exists()
        sdk.stop_instance.assert_not_called()
        sdk.destroy_instance.assert_not_called()
        kwargs["stop_deployment"]()

    monkeypatch.setattr("social_jev.integrations.core.serve_endpoint", serve)
    vast.serve_instance_endpoint(str(tmp_path), on_completion)
    if on_completion == "stop":
        sdk.stop_instance.assert_called_once_with(id=12)
    else:
        sdk.destroy_instance.assert_called_once_with(id=12)
    assert not (tmp_path / "result.pkl").exists()


@pytest.mark.parametrize("ownership", ["new", "stopped", "running"])
@pytest.mark.parametrize("stage", ["setup", "upload", "submit", "url", "ready", "success"])
def test_endpoint_startup_respects_instance_ownership(
    rental, monkeypatch, tmp_path, ownership, stage
):
    from pathlib import Path  # noqa: PLC0415

    from social_jev.integrations.core import RemoteInferenceClient  # noqa: PLC0415

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    sdk, run = rental
    sdk.show_instance.return_value = {"cur_state": ownership}
    markers = {"setup": "mktemp", "upload": "cat >", "submit": "nohup", "url": "endpoint.txt"}

    def ssh(command, **_kwargs):
        if stage in markers and markers[stage] in command[-1]:
            message = "setup failed"
            raise ConnectionError(message)
        output = ""
        if "mktemp" in command[-1]:
            output = "/tmp/new-endpoint\n"
        elif "endpoint.txt" in command[-1]:
            output = "https://endpoint.test\n"
        return subprocess.CompletedProcess(command, 0, stdout=output)

    run.side_effect = ssh
    monkeypatch.setattr(
        RemoteInferenceClient,
        "wait_until_ready",
        Mock(side_effect=ConnectionError("setup failed") if stage == "ready" else None),
    )
    provider = VastAI(instance_id=None if ownership == "new" else 42)
    if stage == "success":
        model = provider.endpoint()(lambda: None)()
        model.engine.close()
    else:
        with pytest.raises(ConnectionError, match="setup failed"):
            provider.endpoint()(lambda: None)()
    assert sdk.destroy_instance.call_count == int(stage != "success" and ownership == "new")
    assert sdk.stop_instance.call_count == int(stage != "success" and ownership == "stopped")
    cleanup_calls = [
        call for call in run.call_args_list if "remove_instance_endpoint" in call.args[0][-1]
    ]
    assert len(cleanup_calls) == int(stage not in {"setup", "success"})
    assert sdk.start_instance.call_count == int(ownership == "stopped")


def test_endpoint_rollback_kills_only_its_process_group(tmp_path):
    import signal  # noqa: PLC0415

    directory = tmp_path / "endpoint"
    directory.mkdir()
    script = (
        "import os, subprocess, sys, time; from pathlib import Path; "
        "directory = Path(sys.argv[1]); "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "(directory / 'process-group').write_text(str(os.getpgrp())); "
        "print('ready', flush=True); time.sleep(60)"
    )
    with (
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as existing,
        subprocess.Popen(
            [sys.executable, "-c", script, str(directory)],
            start_new_session=True,
            stdout=subprocess.PIPE,
            text=True,
        ) as server,
    ):
        try:
            assert server.stdout is not None
            assert server.stdout.readline().strip() == "ready"
            vast.remove_instance_endpoint(str(directory))
            server.communicate(timeout=5)
            assert server.returncode == -signal.SIGKILL
            assert existing.poll() is None
            assert not directory.exists()
        finally:
            existing.terminate()
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGKILL)


def test_vast_configuration_and_deployment_errors(rental):
    sdk, _ = rental
    with pytest.raises(ConfigurationError, match="num_gpus"):
        VastAI(num_gpus=0)
    sdk.destroy_instance.return_value = {"success": False}
    with pytest.raises(DeploymentError, match="instance 12"):
        vast.destroy_instance(sdk, 12)
    sdk.destroy_instance.side_effect = ConnectionError("offline")
    with pytest.raises(ConnectionError, match="offline") as failure:
        vast.destroy_instance(sdk, 12)
    assert "instance 12" in failure.value.__notes__[0]


def test_vast_worker_exits_before_publishing_endpoint(tmp_path):
    # run the endpoint check locally in place of ssh
    job = SimpleNamespace(instance_id=12, job_directory=str(tmp_path), ssh=["sh", "-c"])
    provider = VastAI()
    provider.submit_process = Mock(return_value=job)
    (tmp_path / "exit-code").write_text("1")
    with ExitStack() as startup, pytest.raises(DeploymentError, match="instance 12"):
        provider.deploy_endpoint(b"factory", "token", startup=startup)

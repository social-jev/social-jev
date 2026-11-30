"""Exercise rental ownership and result transport without renting compute."""

import subprocess
import sys
from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from social_jev.integrations import VastAI, vast
from social_jev.integrations.jobs import execute_function


@pytest.fixture
def rental(monkeypatch):
    sdk = Mock()
    sdk.search_offers.return_value = [{"id": 5, "dph_total": 0.5}]
    sdk.create_instance.return_value = {"new_contract": 12}
    sdk.destroy_instance.return_value = {"success": True}
    sdk.start_instance.return_value = {"success": True}
    sdk.show_instance.return_value = {"cur_state": "stopped"}
    monkeypatch.setitem(sys.modules, "vastai", SimpleNamespace(VastAI=lambda **_kwargs: sdk))
    monkeypatch.setattr(vast, "wait_for_ssh", lambda *_args: ("host", 22))
    result = []

    def ssh(command, **kwargs):
        output = None
        if "mktemp" in command[-1]:
            output = "/tmp/socialjev-job.example\n"
        elif "cat >" in command[-1]:
            result.append(execute_function(kwargs["stdin"].read()))
        elif "cat " in command[-1]:
            output = result[0]
        return subprocess.CompletedProcess(command, 0, stdout=output)

    run = Mock(side_effect=ssh)
    monkeypatch.setattr(subprocess, "run", run)
    return sdk, run


def test_vast_submits_function_and_retrieves_result(rental):
    sdk, run = rental
    assert VastAI(max_hourly_price=1.0)(lambda: {"result": 7})() == {"result": 7}
    sdk.destroy_instance.assert_not_called()
    assert (
        sdk.create_instance.call_args.kwargs["onstart_cmd"]
        == "/opt/instance-tools/bin/entrypoint.sh --no-update-vast --no-update-portal"
    )
    assert any("nohup" in call.args[0][-1] for call in run.call_args_list)
    assert "completion-observed" in run.call_args.args[0][-1]


@pytest.mark.parametrize("stage", ["setup", "upload", "submit", "watch", "retrieve"])
def test_vast_disconnect_only_destroys_unsubmitted_rental(rental, stage):
    sdk, run = rental
    original = run.side_effect
    marker = {
        "setup": "mktemp",
        "upload": "cat >",
        "submit": "nohup",
        "watch": "stream_job_logs",
        "retrieve": "cat /",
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
def test_remote_supervisor_stops_after_completion(monkeypatch, tmp_path, exit_code, acknowledged):
    if acknowledged:
        (tmp_path / "completion-observed").touch()
    stop = Mock(return_value=nullcontext(BytesIO(b'{"success": true}')))
    monkeypatch.setattr(vast, "urlopen", stop)
    monkeypatch.setenv("CONTAINER_API_KEY", "test-key")
    monkeypatch.setenv("CONTAINER_ID", "12")
    monkeypatch.setattr(
        subprocess, "run", lambda *args, **_kwargs: subprocess.CompletedProcess(args, exit_code)
    )
    sleep = Mock()
    monkeypatch.setattr(vast, "sleep", sleep)
    vast.execute_and_stop_instance(str(tmp_path))
    assert (tmp_path / "exit-code").read_text() == str(exit_code)
    assert sleep.call_count == (0 if acknowledged else 60)
    request = stop.call_args.args[0]
    assert request.full_url == "https://console.vast.ai/api/v0/instances/12/"
    assert request.data == b'{"state": "stopped"}'
    assert request.get_header("Authorization") == "Bearer test-key"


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
    with pytest.raises(TimeoutError, match="did not become ready"):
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
    with pytest.raises(ValueError, match=r"No Vast\.ai offer"):
        provider.select_offer(sdk)


def test_custom_image_startup_command_is_preserved():
    provider = VastAI(image="custom/image", onstart_cmd="/app/start.sh", disk=80)
    assert provider.rental_options["onstart_cmd"] == "/app/start.sh"
    assert provider.rental_options["disk"] == 80

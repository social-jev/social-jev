"""Exercise remote training transports without renting compute."""

import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cloudpickle  # ty: ignore[unresolved-import] -- optional compute dependency.
import pytest

from social_jev import SocialJev
from social_jev.data import Sample
from social_jev.integrations import HuggingFaceJobs, Modal, VastAI, training, vast
from social_jev.training import TrainConfig


def test_modal_training_transports_config_and_commits_volume_on_failure(monkeypatch):
    sdk = Mock()
    sdk.enable_output.return_value = nullcontext()
    sdk.App.return_value.run.return_value = nullcontext()
    sdk.App.return_value.function.side_effect = lambda **_kwargs: (
        lambda fn: SimpleNamespace(
            spawn=lambda arguments: SimpleNamespace(
                object_id="call",
                get=lambda: fn(arguments),
            )
        )
    )
    monkeypatch.setitem(sys.modules, "modal", sdk)
    volume = Mock()
    received = []

    def launch(payload):
        inputs = cloudpickle.loads(payload)
        received.append(inputs)
        assert list(inputs["trainset"]()) == [Sample([]), Sample([])]
        message = "rank failed"
        raise RuntimeError(message)

    monkeypatch.setattr(training, "with_torchrun_run_training", launch)
    with (
        Modal(image=object(), volumes={"/runs": volume}),
        pytest.raises(RuntimeError, match="rank failed"),
    ):
        SocialJev.train(
            repo="model",
            trainset=lambda: iter([Sample([]), Sample([])]),
            config=TrainConfig(steps=2),
        )
    assert received[0]["config"].steps == 2
    volume.commit.assert_called_once()
    sdk.App.return_value.run.assert_called_once_with(detach=True)
    assert "max_inputs" not in sdk.App.return_value.function.call_args.kwargs


@pytest.mark.parametrize("disconnect_stage", ["setup", "upload", "watch"])
def test_vast_training_only_destroys_rental_before_submission(monkeypatch, disconnect_stage):
    sdk = Mock()
    sdk.search_offers.return_value = [{"id": 5}]
    sdk.create_instance.return_value = {"new_contract": 12}
    sdk.destroy_instance.return_value = {"success": True}
    monkeypatch.setitem(sys.modules, "vastai", SimpleNamespace(VastAI=lambda: sdk))
    monkeypatch.setattr(vast, "version", lambda _package: "1.0")
    monkeypatch.setattr(vast, "wait_for_ssh", lambda *_args: ("host", 22))
    uploaded = []

    def ssh(command, **kwargs):
        if "mktemp" in command[-1]:
            stage = "setup"
        elif "cat >" in command[-1]:
            stage = "upload"
            uploaded.append(cloudpickle.load(kwargs["stdin"]))
        else:
            stage = "watch"
            assert "nohup" in command[-1]
            assert "exec" in command[-1]
        if stage == disconnect_stage:
            raise subprocess.CalledProcessError(255, command)
        return subprocess.CompletedProcess(command, 0, stdout="/tmp/socialjev-job.example\n")

    monkeypatch.setattr(subprocess, "run", ssh)
    with VastAI(), pytest.raises(subprocess.CalledProcessError):
        SocialJev.train(
            repo="model", trainset=lambda: iter([Sample([])]), config=TrainConfig(steps=1)
        )
    if disconnect_stage == "watch":
        sdk.destroy_instance.assert_not_called()
        assert list(uploaded[0]["trainset"]()) == [Sample([])]
    else:
        sdk.destroy_instance.assert_called_once_with(id=12)


@pytest.mark.parametrize("stage", ["COMPLETED", "ERROR"])
def test_hf_training_mounts_inputs_checks_status_and_cleans_its_file(monkeypatch, stage):
    import huggingface_hub  # noqa: PLC0415

    api = Mock()
    api.bucket_info.return_value.private = True
    api.run_job.return_value = SimpleNamespace(id="job", owner=SimpleNamespace(name="org"))
    api.wait_for_job.return_value.status = SimpleNamespace(stage=stage, message="rank failed")
    api.fetch_job_logs.return_value = iter(["training\n"])
    captured = []

    def sync(directory, mount, **kwargs):
        captured.append(cloudpickle.loads(Path(directory, "arguments.pkl").read_bytes()))
        assert mount == "/socialjev-arguments"
        return SimpleNamespace(source="org/jobs-artifacts", path=kwargs["remote_name"])

    api.sync_job_volume.side_effect = sync
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_kwargs: api)
    outcome = (
        pytest.raises(RuntimeError, match="rank failed") if stage == "ERROR" else nullcontext()
    )
    with HuggingFaceJobs(namespace="org"), outcome:
        SocialJev.train(
            repo="model", trainset=lambda: iter([Sample([])]), config=TrainConfig(steps=1)
        )
    assert list(captured[0]["trainset"]()) == [Sample([])]
    assert "social_jev.integrations.training" in api.run_job.call_args.kwargs["command"][-1]
    deleted = api.batch_bucket_files.call_args.kwargs["delete"]
    assert len(deleted) == 1
    assert deleted[0].endswith("/arguments.pkl")
    api.cancel_job.assert_not_called()


@pytest.mark.parametrize("error", [KeyboardInterrupt, ConnectionError])
def test_hf_training_leaves_interrupted_job_and_arguments_intact(monkeypatch, error):
    import huggingface_hub  # noqa: PLC0415

    api = Mock()
    api.bucket_info.return_value.private = True
    api.run_job.return_value = SimpleNamespace(id="job", owner=SimpleNamespace(name="org"))
    api.fetch_job_logs.side_effect = error
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_kwargs: api)
    with HuggingFaceJobs(namespace="org"), pytest.raises(error):
        SocialJev.train(repo="model", trainset=lambda: iter([]), config=TrainConfig(steps=1))
    api.cancel_job.assert_not_called()
    api.batch_bucket_files.assert_not_called()


def test_launcher_spawns_ranks_and_passes_training_arguments(tmp_path):
    script = tmp_path / "launch.py"
    script.write_text("""
import json
import os
import sys
from pathlib import Path

import cloudpickle
import torch
from social_jev import SocialJev
from social_jev.integrations import training
from social_jev.integrations.context import active_provider
from social_jev.training import TrainConfig


def capture_rank(payload):
    def capture(**kwargs):
        assert active_provider.get() is None
        rank = os.environ["RANK"]
        output = {
            "rank": rank,
            "local_rank": os.environ["LOCAL_RANK"],
            "world_size": os.environ["WORLD_SIZE"],
            "steps": kwargs["config"].steps,
            "samples": list(kwargs["trainset"]()),
            "final_save_to": str(kwargs["final_save_to"]),
        }
        (kwargs["run_dir"] / f"rank-{rank}.json").write_text(json.dumps(output))
    SocialJev.train = capture
    training.train_on_rank(payload)


if __name__ == "__main__":
    torch.cuda.device_count = lambda: 2
    training.train_on_rank = capture_rank
    # keep the real rank entry point in the children; replace it only in this parent
    inputs = cloudpickle.dumps({
        "config": TrainConfig(steps=3),
        "repo": "model",
        "trainset": lambda: iter(["sample"]),
        "run_dir": Path(sys.argv[1]),
        "final_save_to": Path("/runs/model"),
    })
    training.with_torchrun_run_training(inputs)
""")
    subprocess.run([sys.executable, str(script), str(tmp_path)], check=True, timeout=90)
    import json  # noqa: PLC0415

    for rank in range(2):
        output = json.loads((tmp_path / f"rank-{rank}.json").read_text())
        assert output == {
            "rank": str(rank),
            "local_rank": str(rank),
            "world_size": "2",
            "steps": 3,
            "samples": ["sample"],
            "final_save_to": "/runs/model",
        }


@pytest.mark.parametrize("exit_code", [0, 3])
@pytest.mark.parametrize("acknowledged", [False, True])
def test_vast_supervisor_records_status_then_stops(monkeypatch, tmp_path, exit_code, acknowledged):
    (tmp_path / "arguments.pkl").write_bytes(b"arguments")
    if acknowledged:
        (tmp_path / "completion-observed").touch()
    api = Mock()
    api.stop_instance.return_value = {"success": True}
    monkeypatch.setitem(sys.modules, "vastai", SimpleNamespace(VastAI=lambda **_kwargs: api))
    monkeypatch.setenv("CONTAINER_API_KEY", "test-key")
    monkeypatch.setenv("CONTAINER_ID", "12")

    def train(command, **kwargs):
        api.stop_instance.assert_not_called()
        assert kwargs["stdin"].read() == b"arguments"
        return subprocess.CompletedProcess(command, exit_code)

    monkeypatch.setattr(subprocess, "run", train)
    grace_period = Mock()
    monkeypatch.setattr(vast, "sleep", grace_period)
    vast.train_and_stop_instance(str(tmp_path))
    assert (tmp_path / "exit-code").read_text() == str(exit_code)
    assert grace_period.call_count == (0 if acknowledged else 10)
    api.stop_instance.assert_called_once_with(id=12)


@pytest.mark.parametrize("exit_code", [0, 7])
def test_vast_watcher_streams_log_and_reports_training_status(tmp_path, capsys, exit_code):
    (tmp_path / "console.log").write_text("training completed\n")
    (tmp_path / "exit-code").write_text(str(exit_code))
    with pytest.raises(SystemExit) as error:
        vast.watch_training(str(tmp_path))
    assert error.value.code == exit_code
    assert capsys.readouterr().out == "training completed\n"


def test_modal_monitoring_failure_does_not_cancel_submitted_call(monkeypatch):
    sdk = Mock()
    sdk.enable_output.return_value = nullcontext()
    sdk.App.return_value.run.return_value = nullcontext()
    training_call = sdk.App.return_value.function.return_value.return_value.spawn.return_value
    training_call.get.side_effect = ConnectionError("watch connection lost")
    monkeypatch.setitem(sys.modules, "modal", sdk)
    with Modal(image=object()), pytest.raises(ConnectionError, match="watch connection lost"):
        SocialJev.train(repo="model", trainset=lambda: iter([]), config=TrainConfig(steps=1))
    sdk.App.return_value.run.assert_called_once_with(detach=True)
    training_call.cancel.assert_not_called()


def test_vast_training_finishes_after_watcher_disconnects(tmp_path):
    script = tmp_path / "detached.py"
    script.write_text("""
import os
import subprocess
import sys
from pathlib import Path
from time import sleep
from types import SimpleNamespace

from social_jev.integrations import vast


def stop_instance(**kwargs):
    (directory / "stopped").write_text(str(kwargs["id"]))
    return {"success": True}


def train(command, **kwargs):
    while not (directory / "continue").exists():
        sleep(0.02)
    print("training completed", flush=True)
    return subprocess.CompletedProcess(command, 0)


directory = Path(sys.argv[2])
if sys.argv[1] == "supervise":
    sys.modules["vastai"] = SimpleNamespace(
        VastAI=lambda **kwargs: SimpleNamespace(stop_instance=stop_instance)
    )
    os.environ["CONTAINER_API_KEY"] = "test-key"
    os.environ["CONTAINER_ID"] = "12"
    vast.subprocess.run = train
    vast.sleep = lambda seconds: sleep(0.01)
    vast.train_and_stop_instance(str(directory))
else:
    print("watching", flush=True)
    vast.watch_training(str(directory))
""")
    (tmp_path / "arguments.pkl").write_bytes(b"arguments")
    with (tmp_path / "console.log").open("w") as log:
        supervisor = subprocess.Popen(
            [sys.executable, str(script), "supervise", str(tmp_path)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        watcher = subprocess.Popen(
            [sys.executable, "-u", str(script), "watch", str(tmp_path)],
            stdout=subprocess.PIPE,
            text=True,
        )
        assert watcher.stdout is not None
        try:
            assert watcher.stdout.readline() == "watching\n"
            watcher.terminate()
            watcher.wait(timeout=10)
            assert supervisor.poll() is None
            (tmp_path / "continue").touch()
            assert supervisor.wait(timeout=30) == 0
        finally:
            for process in (watcher, supervisor):
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=10)
            watcher.stdout.close()
    assert (tmp_path / "exit-code").read_text() == "0"
    assert (tmp_path / "stopped").read_text() == "12"
    assert "training completed" in (tmp_path / "console.log").read_text()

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
        lambda fn: SimpleNamespace(remote=fn)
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

    monkeypatch.setattr(training, "launch_training", launch)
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
    assert "max_inputs" not in sdk.App.return_value.function.call_args.kwargs


def test_vast_training_transports_arguments_and_releases_failed_rental(monkeypatch):
    sdk = Mock()
    sdk.search_offers.return_value = [{"id": 5}]
    sdk.create_instance.return_value = {"new_contract": 12}
    sdk.destroy_instance.return_value = {"success": True}
    monkeypatch.setitem(sys.modules, "vastai", SimpleNamespace(VastAI=lambda: sdk))
    monkeypatch.setattr(vast, "wait_for_ssh", lambda *_args: ("host", 22))
    launch = Mock(side_effect=subprocess.CalledProcessError(1, ["ssh"]))
    monkeypatch.setattr(subprocess, "run", launch)
    with VastAI(), pytest.raises(subprocess.CalledProcessError):
        SocialJev.train(
            repo="model", trainset=lambda: iter([Sample([])]), config=TrainConfig(steps=1)
        )
    inputs = cloudpickle.loads(launch.call_args.kwargs["input"])
    assert list(inputs["trainset"]()) == [Sample([])]
    assert "StrictHostKeyChecking=yes" in launch.call_args.args[0]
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
        captured.append(cloudpickle.loads(Path(directory, "inputs.pkl").read_bytes()))
        assert mount == "/socialjev-inputs"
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
    assert deleted[0].endswith("/inputs.pkl")
    api.cancel_job.assert_not_called()


def test_hf_training_cancels_interrupted_job_before_removing_inputs(monkeypatch):
    import huggingface_hub  # noqa: PLC0415

    api = Mock()
    api.bucket_info.return_value.private = True
    api.run_job.return_value = SimpleNamespace(id="job", owner=SimpleNamespace(name="org"))
    api.fetch_job_logs.side_effect = KeyboardInterrupt
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **_kwargs: api)
    with HuggingFaceJobs(namespace="org"), pytest.raises(KeyboardInterrupt):
        SocialJev.train(repo="model", trainset=lambda: iter([]), config=TrainConfig(steps=1))
    operations = [call[0] for call in api.mock_calls]
    assert operations.index("cancel_job") < operations.index("wait_for_job")
    assert operations.index("wait_for_job") < operations.index("batch_bucket_files")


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
    training.train_rank(payload)


if __name__ == "__main__":
    torch.cuda.device_count = lambda: 2
    training.train_rank = capture_rank
    # keep the real rank entry point in the children; replace it only in this parent
    inputs = cloudpickle.dumps({
        "config": TrainConfig(steps=3),
        "repo": "model",
        "trainset": lambda: iter(["sample"]),
        "run_dir": Path(sys.argv[1]),
        "final_save_to": Path("/runs/model"),
    })
    training.launch_training(inputs)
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

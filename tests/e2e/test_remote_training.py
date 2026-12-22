"""Process-level checks for detached execution and distributed training."""

import subprocess
import sys


def test_remote_function_finishes_after_watcher_disconnects(tmp_path):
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
    wait_for_receipt = vast.wait_for_result_receipt
    vast.wait_for_result_receipt = lambda directory: wait_for_receipt(directory, grace_seconds=0.1)
    vast.execute_and_close_instance(str(directory))
else:
    print("watching", flush=True)
    vast.stream_job_logs(str(directory))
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


def test_decorated_workflow_launches_training_ranks_only(tmp_path):
    script = tmp_path / "workflow.py"
    script.write_text("""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from social_jev import SocialJev, SocialJevSpec
from social_jev.integrations.core import ComputeProvider, execute_decorated_user_function
from social_jev.integrations import training


class CaptureTrainer:
    def __init__(self, **kwargs):
        self.inputs = kwargs

    def run(self, *, final_save_to):
        rank = os.environ["RANK"]
        head = self.inputs["model"].decision_head.load_class()(8)
        (self.inputs["run_dir"] / f"rank-{rank}.json").write_text(json.dumps({
            "rank": rank,
            "world_size": os.environ["WORLD_SIZE"],
            "samples": list(self.inputs["trainset"]()),
            "model": self.inputs["model"].backbone,
            "head_shape": list(head(torch.ones(4, 8)).shape),
            "final_save_to": final_save_to,
        }))


# Each spawned rank imports this test module and gets the lightweight trainer.
sys.modules["social_jev.training.trainer"] = SimpleNamespace(Trainer=CaptureTrainer)


class LocalJob:
    def __init__(self, call):
        self.call = call

    def print_connection_info(self):
        pass

    def result(self):
        return execute_decorated_user_function(self.call)


class LocalProvider(ComputeProvider):
    def submit_function(self, call):
        return LocalJob(call)


@LocalProvider()
def workflow(directory, model):
    with (directory / "workflow.log").open("a") as output:
        output.write("before training\\n")
    SocialJev.train(model=model, config=None, trainset=lambda: iter(["sample"]),
                    run_dir=directory, final_save_to="org/repo")
    with (directory / "workflow.log").open("a") as output:
        output.write("after training\\n")
    return "finished"


if __name__ == "__main__":
    torch.cuda.device_count = lambda: int(sys.argv[2])
    class LocalHead(torch.nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.linear = torch.nn.Linear(hidden_size, 1)

        def forward(self, x):
            return self.linear(x).squeeze(-1)

    spec = SocialJevSpec(backbone="model", decision_head=LocalHead)
    assert workflow(Path(sys.argv[1]), spec) == "finished"
""")
    for count in (1, 2):
        directory = tmp_path / str(count)
        directory.mkdir()
        subprocess.run(
            [sys.executable, str(script), str(directory), str(count)], check=True, timeout=90
        )
        assert (directory / "workflow.log").read_text() == "before training\nafter training\n"
        import json  # noqa: PLC0415

        for rank in range(count):
            assert json.loads((directory / f"rank-{rank}.json").read_text()) == {
                "rank": str(rank),
                "world_size": str(count),
                "samples": ["sample"],
                "model": "model",
                "head_shape": [4],
                "final_save_to": "org/repo",
            }


def test_file_executor_returns_async_function_result(tmp_path):
    import cloudpickle  # noqa: PLC0415

    async def calculate(number):
        return {"answer": number * 2}

    (tmp_path / "arguments.pkl").write_bytes(cloudpickle.dumps((calculate, (7,), {})))
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from social_jev.integrations.core import execute_from_file; "
                "import sys; execute_from_file(sys.argv[1])"
            ),
            str(tmp_path),
        ],
        check=True,
        timeout=30,
    )
    assert cloudpickle.loads((tmp_path / "result.pkl").read_bytes()) == {"answer": 14}
    assert not (tmp_path / "result.tmp").exists()

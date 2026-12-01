"""Execute training on the GPUs available to a remote job."""

import cloudpickle
import torch
from torch.distributed.launcher.api import LaunchConfig, elastic_launch


def train_on_rank(serialized_training_arguments: bytes) -> None:
    """Run the existing training entry point on one GPU."""
    from social_jev.training.trainer import Trainer  # noqa: PLC0415 -- spawned GPU rank.

    training_arguments, final_save_to = cloudpickle.loads(serialized_training_arguments)
    Trainer(**training_arguments).run(final_save_to=final_save_to)


def run_training_with_torchrun(serialized_training_arguments: bytes) -> None:
    """Wait for training to finish across the rented machine's GPUs."""
    config = LaunchConfig(
        min_nodes=1,
        max_nodes=1,
        nproc_per_node=torch.cuda.device_count(),
        rdzv_backend="c10d",
        rdzv_endpoint="localhost:0",
        local_addr="127.0.0.1",
        start_method="spawn",
        max_restarts=0,
    )
    elastic_launch(config, train_on_rank)(serialized_training_arguments)

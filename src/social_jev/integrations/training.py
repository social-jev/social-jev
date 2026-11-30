"""Execute training on the GPUs available to a remote job."""

import sys

import cloudpickle  # ty: ignore[unresolved-import] -- optional compute dependency.
import torch
from torch.distributed.launcher.api import LaunchConfig, elastic_launch


def train_on_rank(pickled_training_arguments: bytes) -> None:
    """Run the existing training entry point on one GPU."""
    from social_jev import SocialJev  # noqa: PLC0415 -- import inside the spawned rank.

    # spawned processes have no active remote-provider context
    SocialJev.train(**cloudpickle.loads(pickled_training_arguments))


def with_torchrun_run_training(pickled_training_arguments: bytes) -> None:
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
    elastic_launch(config, train_on_rank)(pickled_training_arguments)


if __name__ == "__main__":
    with_torchrun_run_training(sys.stdin.buffer.read())

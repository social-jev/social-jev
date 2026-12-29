"""Configure training and run it from a pretrained or resumable checkpoint."""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from unittest.mock import patch

import torch
import torch.distributed as dist

from ..model import SocialJevSpec
from .loss import FocalLoss, Loss
from .lr_schedule import LRSchedule, WarmupStableDecay

if TYPE_CHECKING:
    from ..evaluation import OnlineEval


class Trainer:
    """A training run with its starting checkpoint, datasets and output directory."""

    @dataclass(kw_only=True, frozen=True)
    class Config:
        """The settings for a SocialJev training run.

        By default, only the decision head is trained. Set backbone_lr to
        fine-tune the backbone as well.

        Args:
            steps: Total optimizer updates, including any restored from a checkpoint.
            seq_len: Maximum number of tokens in a packed sequence.
            local_batch_size: Packed sequences per device per forward pass.
            global_batch_size: Packed sequences per optimizer update across all
                devices. Leave at -1 for TorchTitan's default.
            data_parallel_replicate_degree: Number of model replicas. Defaults
                to the number of processes divided by the shard count.
            data_parallel_shard_degree: Processes sharing each sharded replica.
            dtype: Precision for training and validation.
            head_lr: Base learning rate for the decision head.
            backbone_lr: Base learning rate for the backbone, or None to freeze it.
            weight_decay: AdamW weight decay.
            betas: AdamW decay rates for the first and second moments.
            eps: Constant added to the AdamW denominator.
            clip_grad_norm: Maximum gradient norm before an update.
            log_steps: Updates between training logs.
            val_steps: Updates between validation passes. None runs only at
                the beginning and end when a validation set is supplied.
            eval_steps: Same interval for the benchmarks supplied in evals.
            checkpoint_steps: Updates between resumable checkpoints. Defaults
                to the full run length.
            shuffle_buffer_size: Samples available to draw from when shuffling.
            loss_fn: Loss per question. Defaults to FocalLoss().
            lr_schedule: Function of the zero-based update and total updates.
                Its return value multiplies both base learning rates.

        Raises:
            ValueError: A sequence length, local batch size or update interval
                is zero or negative.

        Examples:
            >>> from social_jev.training import TrainConfig
            >>> config = TrainConfig(steps=100, head_lr=1e-3, backbone_lr=1e-5)
            >>> config.steps
            100
        """

        steps: int
        seq_len: int = 4096
        local_batch_size: int = 1
        global_batch_size: int = -1
        data_parallel_replicate_degree: int | None = None
        data_parallel_shard_degree: int = 1
        dtype: Literal["bfloat16", "float32"] = "bfloat16"
        """Precision for model computation during training and validation."""
        head_lr: float = 1e-3
        backbone_lr: float | None = None
        weight_decay: float = 0.1
        """AdamW weight decay for trainable head and backbone parameters."""
        betas: tuple[float, float] = (0.9, 0.95)
        """AdamW decay factors for the first and second gradient moments."""
        eps: float = 1e-8
        """AdamW denominator constant for numerical stability."""
        clip_grad_norm: float = 1.0
        """Maximum gradient norm across trainable parameters before an update."""
        log_steps: int = 1
        """Number of optimizer updates between training logs."""
        val_steps: int | None = 10
        """Number of updates between validation runs, in addition to the initial and final runs."""
        eval_steps: int | None = 10
        """Number of updates between benchmark runs, in addition to the initial and final runs."""
        checkpoint_steps: int | None = None
        shuffle_buffer_size: int = 256
        loss_fn: Loss = field(default_factory=FocalLoss)
        lr_schedule: LRSchedule = field(default_factory=WarmupStableDecay)
        """Multiply each parameter group's learning rate for the current update."""

        def __post_init__(self):
            """Require positive sizes and intervals used by our pipeline."""
            for name in (
                "steps",
                "seq_len",
                "local_batch_size",
                "data_parallel_shard_degree",
                "shuffle_buffer_size",
                "log_steps",
                "val_steps",
                "eval_steps",
                "checkpoint_steps",
            ):
                value = getattr(self, name)
                if value is not None and value < 1:
                    message = f"{name} must be positive."
                    raise ValueError(message)

    def __init__(  # noqa: PLR0913 -- training inputs.
        self,
        config: Trainer.Config,
        *,
        model: str | Path | SocialJevSpec,
        trust_remote_code: bool = False,
        trainset,
        valset=None,
        evals: dict[str, OnlineEval] | None = None,
        revision=None,
        run_dir: str | Path | None = None,
    ):
        self.config = config
        self.model = model if isinstance(model, SocialJevSpec) else SocialJevSpec(model)
        self.trust_remote_code = trust_remote_code
        self.revision = revision
        self.trainset = trainset
        self.valset = valset
        self.evals = {} if evals is None else evals
        self.run_dir = "artifacts/train-%Y-%m-%d--%H-%M" if run_dir is None else run_dir

    def run(self, *, final_save_to: str | Path | None = None) -> None:  # noqa: C901 -- own the training process and cleanup.
        """Train, optionally export the final model, and release resources."""
        # keep training settings importable on machines without torchtitan
        from huggingface_hub import snapshot_download  # noqa: PLC0415
        from torchtitan.tools.logging import init_logger, logger  # noqa: PLC0415

        from .titan import TitanTrainer  # noqa: PLC0415

        init_logger()
        if not torch.cuda.is_available():
            message = "TorchTitan training requires a CUDA device."
            raise RuntimeError(message)

        backbone = self.model.backbone
        checkpoint = (
            backbone.expanduser().resolve()
            if isinstance(backbone, Path)
            else Path(snapshot_download(backbone, revision=self.revision))
        )
        environment = {}
        if "LOCAL_RANK" not in os.environ:
            # torchtitan expects torchrun's process settings even with one GPU;
            # supply them temporarily when the caller starts training directly
            with socket.socket() as server:
                server.bind(("127.0.0.1", 0))
                port = str(server.getsockname()[1])
            environment = {
                "LOCAL_RANK": "0",
                "RANK": "0",
                "WORLD_SIZE": "1",
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": port,
            }

        with patch.dict(os.environ, environment):
            owns_process_group = not dist.is_initialized()
            trainer = None
            trained = None
            try:
                trainer = TitanTrainer.from_checkpoint(
                    checkpoint=checkpoint,
                    config=self.config,
                    trainset=self.trainset,
                    valset=self.valset,
                    evals=self.evals,
                    run_dir=self.run_dir,
                    decision_head=self.model.decision_head,
                    trust_remote_code=self.trust_remote_code,
                )
                trainer.checkpointer.load()
                if final_save_to is None and dist.get_rank() == 0:
                    logger.warning(
                        "No final HF export is configured. "
                        "The final checkpoint will be saved in DCP format under %s.",
                        trainer.config.dump_folder,
                    )
                if trainer.config.validator.is_enabled:
                    trainer.validator.validate(trainer.model_parts, trainer.step)
                trainer.train()
                if trainer.config.validator.is_enabled and trainer.validator.should_validate(
                    trainer.step
                ):
                    trainer.validator.validate(trainer.model_parts, trainer.step)
                if final_save_to is not None:
                    # collecting sharded weights requires every process to participate;
                    # only the main process receives the complete model for saving
                    trained = trainer.model_parts[0].to_hf(trainer.tokenizer.tokenizer)
                    if trained is not None:
                        if isinstance(final_save_to, Path):
                            trained.save_pretrained(
                                final_save_to.expanduser(), max_shard_size="5GB"
                            )
                        else:
                            trained.push_to_hub(final_save_to, private=True, max_shard_size="5GB")
            finally:
                if trainer is not None:
                    trainer.close()
                del trained
                del trainer
                if owns_process_group and dist.is_initialized():
                    dist.destroy_process_group()
                torch.cuda.empty_cache()

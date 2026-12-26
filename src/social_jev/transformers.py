"""Batch execution with the Transformers model."""

from __future__ import annotations

import asyncio
from threading import Lock
from typing import TYPE_CHECKING, cast, override

import torch

from .data import InferenceBatch, TokenizedSample
from .engine import InferenceEngine
from .exceptions import InferenceException
from .model import SocialJevModel

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class TransformersEngine(InferenceEngine):
    """Run candidate sequences in bounded padded batches.

    Args:
        model: Self-contained checkpoint path or Hugging Face repository.

    Examples:
        >>> engine = TransformersEngine(model)  # doctest: +SKIP
    """

    @classmethod
    def inference_config(cls, batch_size: int):
        return cls.Config.from_environment(
            ("TOKENIZATION_BATCH_SIZE",),
            submission_batch_size=batch_size,
            max_concurrent_submissions=1,
        )

    def __init__(self, model, *, inference_config=None, **kwargs):
        super().__init__(inference_config or self.inference_config(1))
        self.forward_lock = Lock()
        self.model = SocialJevModel.from_pretrained(model, **kwargs).eval()
        self.tokenizer = cast("PreTrainedTokenizerBase", self.model.tokenizer)
        self.max_model_len = self.model.config.backbone_config.max_position_embeddings
        self.pad_id = self.tokenizer.pad_token_id
        self.queue.start()

    @override
    async def submit_prompts(self, prompts) -> list[float]:
        return await asyncio.to_thread(self.process_batch, prompts)

    @torch.inference_mode()
    def process_batch(self, inputs: list[TokenizedSample]) -> list[float]:
        # Cancelling an asyncio task cannot interrupt a forward pass already running in PyTorch.
        with self.forward_lock:
            if self.queue.stopping:
                message = "Inference has stopped"
                raise InferenceException(message)
            assert self.model is not None
            batch = InferenceBatch.from_inputs([sample.ids for sample in inputs], self.pad_id).to(
                self.model.device
            )
            return self.model(batch).squeeze(-1).float().tolist()

    async def release_model(self):
        with self.forward_lock:
            self.model = None

    @override
    def stop(self):
        """Wait for an active forward pass before releasing the model weights."""
        self.queue.close(self.release_model)

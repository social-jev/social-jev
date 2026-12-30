"""Batch execution with the Transformers model."""

from __future__ import annotations

import asyncio
from threading import Lock
from typing import TYPE_CHECKING, cast, override

import torch

from .data import InferenceBatch, TokenizedSample
from .engine import InferenceEngine
from .exceptions import InferenceError
from .model import SocialJevModel

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class TransformersEngine(InferenceEngine):
    """A local inference engine that scores padded batches of option prompts.

    The queue can prepare the next batch while the model runs one forward pass.
    """

    @classmethod
    def inference_config(cls, batch_size: int):
        """Allow one forward pass at a time with up to batch_size option prompts."""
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
        """Run the blocking model call outside the queue's event loop."""
        return await asyncio.to_thread(self.process_batch, prompts)

    @torch.inference_mode()
    def process_batch(self, inputs: list[TokenizedSample]) -> list[float]:
        """Pad option prompts to the longest sequence and score them together."""
        # Cancelling an asyncio task cannot interrupt a forward pass already running in PyTorch.
        with self.forward_lock:
            if self.queue.stopping:
                message = "Inference has stopped"
                raise InferenceError(message)
            assert self.model is not None
            batch = InferenceBatch.from_inputs([sample.ids for sample in inputs], self.pad_id).to(
                self.model.device
            )
            return self.model(batch).squeeze(-1).float().tolist()

    async def release_model(self):
        """Wait for any running forward pass before dropping the model reference."""
        with self.forward_lock:
            self.model = None

    @override
    def stop(self):
        """Close the submission queue and release the model."""
        self.queue.close(self.release_model)

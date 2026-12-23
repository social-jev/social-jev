"""Batch execution with the Transformers model."""

from __future__ import annotations

import asyncio
from threading import Lock
from typing import TYPE_CHECKING, cast

import torch

from .data import CollateStep, InferenceBatch, PromptBatch, TokenizedSample
from .model import SocialJevModel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from transformers import PreTrainedTokenizerBase


class TransformersEngine:
    """Run candidate sequences in bounded padded batches.

    Args:
        model: Self-contained checkpoint path or Hugging Face repository.

    Examples:
        >>> engine = TransformersEngine(model)  # doctest: +SKIP
    """

    def __init__(self, model, **kwargs):
        self.forward_lock = Lock()
        self.model = SocialJevModel.from_pretrained(model, **kwargs).eval()
        self.tokenizer = cast("PreTrainedTokenizerBase", self.model.tokenizer)
        self.max_model_len = self.model.config.backbone_config.max_position_embeddings
        self.pad_id = self.tokenizer.pad_token_id

    def process(self, batches: CollateStep[PromptBatch]) -> Iterator[float]:
        """Lists and one-shot sources use the same bounded forward passes."""
        for scores in self.score_batches(batches):
            yield from scores

    async def aprocess(self, batches: CollateStep[PromptBatch]) -> AsyncIterator[list[float]]:
        score_batches = self.score_batches(batches)

        def next_scores():
            return next(score_batches, None)

        while True:
            scores = await asyncio.to_thread(next_scores)
            if scores is None:
                return
            yield scores

    def score_batches(self, batches: CollateStep[PromptBatch]) -> Iterator[list[float]]:
        while (batch := batches.next()) is not None:
            # Concurrent callers share one model and its forward-pass memory budget.
            with self.forward_lock:
                scores = self.process_batch(batch.prompts)
            yield scores

    @torch.inference_mode()
    def process_batch(self, inputs: list[TokenizedSample]) -> list[float]:
        assert self.model is not None
        batch = InferenceBatch.from_inputs([sample.ids for sample in inputs], self.pad_id).to(
            self.model.device
        )
        return self.model(batch).squeeze(-1).float().tolist()

    def stop(self):
        """Release the model weights."""
        with self.forward_lock:
            self.model = None

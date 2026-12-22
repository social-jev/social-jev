"""Batch execution with the Transformers model."""

from __future__ import annotations

import asyncio
from itertools import batched
from threading import Lock
from typing import TYPE_CHECKING, cast

import torch

from .data import InferenceBatch, TokenizedSample
from .model import SocialJevModel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable, Iterator

    from transformers import PreTrainedTokenizerBase


class TransformersEngine:
    """Run candidate sequences in bounded padded batches.

    Args:
        model: Self-contained checkpoint path or Hugging Face repository.
        batch_size: Maximum number of option sequences per forward pass.

    Examples:
        >>> engine = TransformersEngine(model)  # doctest: +SKIP
        >>> list(engine.process([]))  # doctest: +SKIP
        []
    """

    def __init__(self, model, *, batch_size: int = 1, **kwargs):
        self.batch_size = batch_size
        self.forward_lock = Lock()
        self.model = SocialJevModel.from_pretrained(model, **kwargs).eval()
        self.tokenizer = cast("PreTrainedTokenizerBase", self.model.tokenizer)
        self.max_model_len = self.model.config.backbone_config.max_position_embeddings
        self.pad_id = self.tokenizer.pad_token_id

    def process(self, inputs: Iterable[TokenizedSample]) -> Iterator[float]:
        """Lists and one-shot sources use the same bounded forward passes."""
        for scores in self.score_batches(inputs):
            yield from scores

    async def aprocess(self, inputs: Iterable[TokenizedSample]) -> AsyncIterator[list[float]]:
        batches = self.score_batches(inputs)
        while (scores := await asyncio.to_thread(lambda: next(batches, None))) is not None:
            yield scores

    def score_batches(self, inputs: Iterable[TokenizedSample]) -> Iterator[list[float]]:
        for batch in batched(inputs, self.batch_size):
            # Concurrent callers share one model and its forward-pass memory budget.
            with self.forward_lock:
                scores = self.process_batch(batch)
            yield scores

    @torch.inference_mode()
    def process_batch(self, inputs: tuple[TokenizedSample, ...]) -> list[float]:
        assert self.model is not None
        batch = InferenceBatch.from_inputs([sample.ids for sample in inputs], self.pad_id).to(
            self.model.device
        )
        return self.model(batch).squeeze(-1).float().tolist()

    def stop(self):
        """Release the model weights."""
        with self.forward_lock:
            self.model = None

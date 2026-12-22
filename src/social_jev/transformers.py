"""Batch execution with the Transformers model."""

from __future__ import annotations

from itertools import batched
from typing import TYPE_CHECKING, cast

import torch

from .data import InferenceBatch, TokenizedSample
from .model import SocialJevModel

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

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
        self.model = SocialJevModel.from_pretrained(model, **kwargs).eval()
        self.tokenizer = cast("PreTrainedTokenizerBase", self.model.tokenizer)
        self.pad_id = self.tokenizer.pad_token_id

    def process(self, inputs: Iterable[TokenizedSample]) -> Iterator[float]:
        """Lists and one-shot sources use the same bounded forward passes."""
        for batch in batched(inputs, self.batch_size):
            yield from self.process_batch(batch)

    @torch.inference_mode()
    def process_batch(self, inputs: tuple[TokenizedSample, ...]) -> list[float]:
        assert self.model is not None
        maximum = self.model.config.backbone_config.max_position_embeddings
        if any(len(sample) > maximum for sample in inputs):
            message = "Candidate sequence exceeds model context capacity"
            raise ValueError(message)
        batch = InferenceBatch.from_inputs([sample.ids for sample in inputs], self.pad_id).to(
            self.model.device
        )
        return self.model(batch).squeeze(-1).float().tolist()

    def stop(self):
        """Release the model weights."""
        self.model = None

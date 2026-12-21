"""Batch execution with the Transformers model."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from .data import InferenceBatch, TokenizedSample
from .model import SocialJevModel

if TYPE_CHECKING:
    from collections.abc import Iterable

    from transformers import PreTrainedTokenizerBase


class TransformersEngine:
    """Run a collection of candidate sequences as one padded batch.

    Args:
        model: Self-contained checkpoint path or Hugging Face repository.

    Examples:
        >>> engine = TransformersEngine(model)  # doctest: +SKIP
        >>> engine.process([])  # doctest: +SKIP
        []
    """

    def __init__(self, model, **kwargs):
        self.model = SocialJevModel.from_pretrained(model, **kwargs).eval()
        self.tokenizer = cast("PreTrainedTokenizerBase", self.model.tokenizer)
        self.pad_id = self.tokenizer.pad_token_id

    @torch.inference_mode()
    def process(self, inputs: Iterable[TokenizedSample]) -> list[float]:
        """Process token sequences synchronously and return scalar scores in input order."""
        inputs = list(inputs)
        if not inputs:
            return []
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

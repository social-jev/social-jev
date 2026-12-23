"""Shared submission and ordered scoring for local inference engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from .queue import InferenceQueue, Submission

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator

    from .data import CollateStep, PromptBatch


class InferenceEngine(ABC):
    """Preparation can run ahead while completed scores return in input order."""

    def __init__(self, config: InferenceQueue.Config):
        self.queue = InferenceQueue(config=config, submit_fn=self.submit_prompts)

    def prepare_requests(self, batches):
        """Submit each batch together by default."""
        while (batch := batches.next()) is not None:
            yield [Submission(batch.prompts, len(batch.prompts), batch.num_tokens)]

    @abstractmethod
    async def submit_prompts(self, prompts, /) -> list[float]:
        """Each submission returns scores in prompt order."""

    @abstractmethod
    def stop(self):
        """Release the engine and its background event loop."""

    def process(self, batches: CollateStep[PromptBatch]) -> Iterator[float]:
        return self.queue.submit(self.prepare_requests(batches))

    def aprocess(self, batches: CollateStep[PromptBatch]) -> AsyncGenerator[list[float]]:
        return self.queue.asubmit(self.prepare_requests(batches))

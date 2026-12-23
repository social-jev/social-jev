"""Shared vLLM execution for direct calls and local HTTP serving."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from ..queue import InferenceQueue

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator

    from ..data import CollateStep, PromptBatch


class VLLMEngine(ABC):
    """Preparation can run ahead while completed scores return in input order."""

    submission_settings = (
        "MAX_OUTSTANDING_PROMPTS",
        "MAX_OUTSTANDING_TOKENS",
        "RESULT_BUFFER_FACTOR",
    )

    def __init__(self, splitting_strategy: str, config: InferenceQueue.Config):
        self.splitting_strategy = splitting_strategy
        self.queue = InferenceQueue(config=config, submit_fn=self.submit_prompts)

    @abstractmethod
    def prepare_requests(self, batches):
        """Each prepared request carries its prompt count and token count."""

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

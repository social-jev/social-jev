"""Shared vLLM execution for direct calls and local HTTP serving."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterable, Iterator

    from ..data import TokenizedSample
    from ..submission import SubmissionManager


class VLLMEngine(ABC):
    """Preparation can run ahead while completed scores return in input order."""

    submission_settings = (
        "SUBMISSION_BATCH_SIZE",
        "MAX_OUTSTANDING_PROMPTS",
        "MAX_OUTSTANDING_TOKENS",
        "RESULT_BUFFER_FACTOR",
    )

    def __init__(self, splitting_strategy: str, submissions: SubmissionManager):
        self.splitting_strategy = splitting_strategy
        self.submissions = submissions

    @abstractmethod
    def prepare_requests(self, prompts):
        """Each prepared request carries its prompt count and token count."""

    @abstractmethod
    async def submit(self, request, /) -> list[float]:
        """Each submission returns scores in prompt order."""

    @abstractmethod
    def stop(self):
        """Release the engine and its background event loop."""

    def process_prompts_in_order(self, prompts):
        return self.submissions.ordered_results(self.prepare_requests(prompts), self.submit)

    def process(self, inputs: Iterable[TokenizedSample]) -> Iterator[float]:
        return self.submissions.results(self.process_prompts_in_order(inputs))

    def aprocess(self, inputs: Iterable[TokenizedSample]) -> AsyncGenerator[list[float]]:
        return self.submissions.async_batches(self.process_prompts_in_order(inputs))

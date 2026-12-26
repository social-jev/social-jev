"""Shared submission and ordered scoring for local inference engines."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

from .exceptions import ConfigurationException
from .queue import InferenceQueue, Submission

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator

    from .data import CollateStep, PromptBatch


class InferenceEngine(ABC):
    """Preparation can run ahead while completed scores return in input order."""

    @dataclass(frozen=True, kw_only=True)
    class Config:
        """Preparation and submission limits shared by the processor and queue."""

        tokenization_batch_size: int = 64
        submission_batch_size: int = 64
        max_outstanding_prompts: int | None = None
        max_outstanding_tokens: int | None = None
        result_buffer_factor: int = 2
        max_concurrent_submissions: int | None = None

        def __post_init__(self):
            if self.max_concurrent_submissions is None and self.max_outstanding_prompts is None:
                message = "Set max_concurrent_submissions or max_outstanding_prompts."
                raise ConfigurationException(message)
            for setting in fields(self):
                value = getattr(self, setting.name)
                if value is not None and value <= 0:
                    message = f"Set SOCIAL_JEV_{setting.name.upper()} to a positive integer."
                    raise ConfigurationException(message)

            # The queue must be able to admit a whole batch even when empty.
            if self.max_outstanding_prompts is not None:
                size = min(self.submission_batch_size, self.max_outstanding_prompts)
                object.__setattr__(self, "submission_batch_size", size)

        @classmethod
        def from_environment(cls, settings, **overrides):
            defaults = {
                "TOKENIZATION_BATCH_SIZE": cls.tokenization_batch_size,
                "SUBMISSION_BATCH_SIZE": cls.submission_batch_size,
                "MAX_OUTSTANDING_PROMPTS": 2048,
                "MAX_OUTSTANDING_TOKENS": 2**21,
                "MAX_CONCURRENT_SUBMISSIONS": 32,
                "RESULT_BUFFER_FACTOR": cls.result_buffer_factor,
            }
            limits = {}
            for setting in settings:
                name = f"SOCIAL_JEV_{setting}"
                value = os.getenv(name, str(defaults[setting]))
                if not value.isdecimal():
                    message = f"Set {name} to a positive integer. Got {value!r}."
                    raise ConfigurationException(message)
                limits[setting.lower()] = int(value)
            return cls(**(limits | overrides))

    def __init__(self, inference_config: InferenceEngine.Config):
        self.queue = InferenceQueue(
            inference_config=inference_config, submit_fn=self.submit_prompts
        )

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

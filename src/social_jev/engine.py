"""Shared submission and ordered scoring for local inference engines."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

from .exceptions import ConfigurationError
from .queue import InferenceQueue, Submission

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator

    from .data import CollateStep, PromptBatch


class InferenceEngine(ABC):
    """The shared interface for scoring prompt batches with a local model."""

    @dataclass(frozen=True, kw_only=True)
    class Config:
        """Preparation and submission limits shared by the processor and queue."""

        tokenization_batch_size: int = 64
        """Maximum number of samples passed to the tokenizer at once."""
        submission_batch_size: int = 64
        """Maximum prompts per batch, or documents per HTTP call to a remote model."""
        max_outstanding_prompts: int | None = None
        """Total prompts allowed across all unfinished submissions."""
        max_outstanding_tokens: int | None = None
        """Token budget shared by unfinished submissions. A larger prompt can run alone."""
        result_buffer_factor: int = 2
        """Multiply the concurrency limit by this factor to cap undelivered submissions per call."""
        max_concurrent_submissions: int | None = None
        """Maximum simultaneous calls to the backend across all callers."""

        def __post_init__(self):
            """Check submission limits and cap each batch at the queue's prompt capacity."""
            if self.max_concurrent_submissions is None and self.max_outstanding_prompts is None:
                message = "Set max_concurrent_submissions or max_outstanding_prompts."
                raise ConfigurationError(message)
            for setting in fields(self):
                value = getattr(self, setting.name)
                if value is not None and value <= 0:
                    message = f"Set SOCIAL_JEV_{setting.name.upper()} to a positive integer."
                    raise ConfigurationError(message)

            # The queue must be able to admit a whole batch even when empty.
            if self.max_outstanding_prompts is not None:
                size = min(self.submission_batch_size, self.max_outstanding_prompts)
                object.__setattr__(self, "submission_batch_size", size)

        @classmethod
        def from_environment(cls, settings, **overrides):
            """Read only the limits used by this backend, then apply explicit overrides."""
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
                    raise ConfigurationError(message)
                limits[setting.lower()] = int(value)
            return cls(**(limits | overrides))

    def __init__(self, inference_config: InferenceEngine.Config):
        self.queue = InferenceQueue(
            inference_config=inference_config, submit_fn=self.submit_prompts
        )

    def prepare_submissions(self, batches):
        """Prepare one submission per batch unless the backend schedules prompts individually."""
        while (batch := batches.next()) is not None:
            yield [Submission(batch.prompts, len(batch.prompts), batch.num_tokens)]

    @abstractmethod
    async def submit_prompts(self, prompts, /) -> list[float]:
        """Score a single submission and return its option scores in prompt order."""

    @abstractmethod
    def stop(self):
        """Release the engine and its background event loop."""

    def process(self, batches: CollateStep[PromptBatch]) -> Iterator[float]:
        """Stream individual option scores in input order."""
        return self.queue.submit(self.prepare_submissions(batches))

    def aprocess(self, batches: CollateStep[PromptBatch]) -> AsyncGenerator[list[float]]:
        """Stream batches of option scores asynchronously in input order."""
        return self.queue.asubmit(self.prepare_submissions(batches))

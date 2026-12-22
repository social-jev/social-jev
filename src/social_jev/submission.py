"""Bounded concurrent submission with ordered result delivery."""

from __future__ import annotations

import asyncio
import os
import threading
from collections import deque
from functools import partial
from typing import NamedTuple

SUBMISSION_DEFAULTS = {
    "MAX_OUTSTANDING_PROMPTS": 2048,
    "MAX_OUTSTANDING_TOKENS": 2**21,
    "RESULT_BUFFER_FACTOR": 2,
    "HTTP_BATCH_SIZE": 64,
    "HTTP_CONCURRENCY": 32,
}


class Submission[T](NamedTuple):
    payload: T
    prompt_count: int
    token_count: int


class SubmissionManager:
    """Calls share capacity. Each call retains its own result order."""

    @classmethod
    def from_environment(cls, settings):
        limits = {}
        for setting in settings:
            name = f"SOCIAL_JEV_{setting}"
            value = os.getenv(name, str(SUBMISSION_DEFAULTS[setting]))
            if not value.isdecimal() or int(value) <= 0:
                message = f"Set {name} to a positive integer. Got {value!r}."
                raise ValueError(message)
            limits[setting.lower()] = int(value)
        return cls(**limits)

    def __init__(
        self,
        *,
        max_outstanding_prompts: int,
        result_buffer_factor: int,
        max_outstanding_tokens: int | None = None,
        http_batch_size: int = 1,
        http_concurrency: int | None = None,
    ):
        self.max_outstanding_prompts = max_outstanding_prompts
        self.max_outstanding_tokens = max_outstanding_tokens
        self.prompts_per_request = min(http_batch_size, max_outstanding_prompts)
        self.max_concurrent_requests = min(
            http_concurrency or max_outstanding_prompts, max_outstanding_prompts
        )
        self.max_undelivered_submissions = result_buffer_factor * self.max_concurrent_requests
        self.outstanding_requests = 0
        self.outstanding_prompts = 0
        self.outstanding_tokens = 0
        self.capacity_changed = asyncio.Event()
        self.active_submissions: set[asyncio.Task] = set()
        self.stopping = False
        self.shutdown_lock = threading.Lock()

    async def cancel_pending_submissions(self):
        """Cancel each call's producer and wait for its entire task group."""
        # No caller can schedule another read or cleanup after shutdown starts.
        with self.shutdown_lock:
            self.stopping = True
        tasks = tuple(self.active_submissions)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def acquire_submission_capacity(self, prompt_count: int, token_count: int):
        # One oversized prompt can run alone.
        while (
            self.outstanding_requests >= self.max_concurrent_requests
            or self.outstanding_prompts + prompt_count > self.max_outstanding_prompts
            or (
                self.max_outstanding_tokens is not None
                and self.outstanding_tokens
                and self.outstanding_tokens + token_count > self.max_outstanding_tokens
            )
        ):
            self.capacity_changed.clear()
            await self.capacity_changed.wait()
        self.outstanding_requests += 1
        self.outstanding_prompts += prompt_count
        self.outstanding_tokens += token_count

    def release_submission_capacity(self, prompt_count, token_count, submission_task, completed):
        self.outstanding_requests -= 1
        self.outstanding_prompts -= prompt_count
        self.outstanding_tokens -= token_count
        self.capacity_changed.set()
        # TaskGroup ignores a cancelled child, but its missing result invalidates this call.
        if completed.cancelled() and not submission_task.cancelling():
            submission_task.cancel()

    def start_submission_task(self, submit_requests):
        if self.stopping:
            message = "Inference has stopped"
            raise RuntimeError(message)
        submission_task = asyncio.create_task(submit_requests())
        self.active_submissions.add(submission_task)
        submission_task.add_done_callback(self.active_submissions.discard)
        return submission_task

    async def ordered_results(self, prepared_requests, submit):
        """Each preparation step can supply several independently submitted requests."""
        submitted_requests = deque()
        submission_available = asyncio.Event()
        # Bound retained results when an earlier request or the consumer is slow.
        available_result_slots = asyncio.Semaphore(self.max_undelivered_submissions)

        async def submit_requests():
            async with asyncio.TaskGroup() as group:
                while batch := await asyncio.to_thread(lambda: next(prepared_requests, None)):
                    for request in batch:
                        await available_result_slots.acquire()
                        await self.acquire_submission_capacity(
                            request.prompt_count, request.token_count
                        )
                        submission = group.create_task(submit(request.payload))
                        # Waiting for ordered delivery to free capacity would let one
                        # slow request block new work even after other requests finish.
                        submission.add_done_callback(
                            partial(
                                self.release_submission_capacity,
                                request.prompt_count,
                                request.token_count,
                                submission_task,
                            )
                        )
                        submitted_requests.append(submission)
                        submission_available.set()

        submission_task = self.start_submission_task(submit_requests)
        submission_task.add_done_callback(lambda _: submission_available.set())
        try:
            while submitted_requests or not submission_task.done():
                if not submitted_requests:
                    submission_available.clear()
                    await submission_available.wait()
                    continue
                yield await self.collect_completed_results(
                    submitted_requests, available_result_slots, submission_task
                )
            await submission_task
        finally:
            submission_task.cancel()
            await asyncio.gather(submission_task, return_exceptions=True)

    @staticmethod
    async def collect_completed_results(
        submitted_requests, available_result_slots, submission_task
    ):
        """Only consecutive completed results can be delivered in order."""
        if not submitted_requests[0].done():
            await asyncio.wait((submitted_requests[0],))
        results = []
        while submitted_requests and submitted_requests[0].done():
            completed = submitted_requests.popleft()
            if completed.cancelled() or completed.exception() is not None:
                # The submission task reports the original error if a sibling failed.
                await submission_task
            results.extend(completed.result())
            available_result_slots.release()
        return results

    def next_response(self, loop, responses):
        async def receive():
            return await anext(responses, None)

        with self.shutdown_lock:
            if self.stopping:
                message = "Inference has stopped"
                raise RuntimeError(message)
            return asyncio.run_coroutine_threadsafe(receive(), loop)

    def close_responses(self, loop, responses):
        async def close():
            # Cancellation also closes a receive already running on the owning loop.
            if not responses.ag_running:
                await responses.aclose()

        with self.shutdown_lock:
            if self.stopping:
                return None
            return asyncio.run_coroutine_threadsafe(close(), loop)

    def results(self, loop, responses):
        """One transfer between threads carries all consecutive available results."""
        try:
            while (batch := self.next_response(loop, responses).result()) is not None:
                yield from batch
        finally:
            cleanup = self.close_responses(loop, responses)
            if cleanup is not None:
                cleanup.result()

    async def async_batches(self, loop, responses):
        try:
            while (
                batch := await asyncio.wrap_future(self.next_response(loop, responses))
            ) is not None:
                yield batch
        finally:
            cleanup = self.close_responses(loop, responses)
            if cleanup is not None:
                await asyncio.wrap_future(cleanup)

"""Bounded concurrent submission with ordered result delivery."""

from __future__ import annotations

import asyncio
import os
from collections import deque
from functools import partial


class SubmissionQueue:
    """Calls share capacity. Each call retains its own result order."""

    def __init__(self, *, http: bool):
        defaults = {
            "MAX_OUTSTANDING_PROMPTS": 2048,
            "MAX_OUTSTANDING_TOKENS": 2**21,
        }
        if http:
            defaults.update(HTTP_BATCH_SIZE=64, HTTP_CONCURRENCY=32)

        limits = {}
        for setting, default in defaults.items():
            name = f"SOCIAL_JEV_{setting}"
            value = os.getenv(name, str(default))
            if not value.isdecimal() or int(value) <= 0:
                message = f"Set {name} to a positive integer. Got {value!r}."
                raise ValueError(message)
            limits[setting] = int(value)

        self.max_outstanding_prompts = limits["MAX_OUTSTANDING_PROMPTS"]
        self.max_outstanding_tokens = limits["MAX_OUTSTANDING_TOKENS"]
        self.prompts_per_request = min(
            limits.get("HTTP_BATCH_SIZE", 1), self.max_outstanding_prompts
        )
        self.max_concurrent_requests = min(
            limits.get("HTTP_CONCURRENCY", self.max_outstanding_prompts),
            self.max_outstanding_prompts,
        )
        self.outstanding_requests = 0
        self.outstanding_prompts = 0
        self.outstanding_tokens = 0
        self.capacity_changed = asyncio.Event()

    async def acquire_submission_capacity(self, prompt_count: int, token_count: int):
        # One oversized prompt can run alone.
        while (
            self.outstanding_requests >= self.max_concurrent_requests
            or self.outstanding_prompts + prompt_count > self.max_outstanding_prompts
            or (
                self.outstanding_tokens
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

    async def ordered_results(self, prepared_requests, submit):
        """Each preparation step can supply several independently submitted requests."""
        submitted_requests = deque()
        submission_available = asyncio.Event()
        # One additional window of results can wait behind a slow first request.
        available_result_slots = asyncio.Semaphore(2 * self.max_concurrent_requests)

        async def submit_requests():
            async with asyncio.TaskGroup() as group:
                while batch := await asyncio.to_thread(lambda: next(prepared_requests, None)):
                    for request, prompt_count, token_count in batch:
                        await available_result_slots.acquire()
                        await self.acquire_submission_capacity(prompt_count, token_count)
                        submission = group.create_task(submit(request))
                        submission.add_done_callback(
                            partial(
                                self.release_submission_capacity,
                                prompt_count,
                                token_count,
                                submission_task,
                            )
                        )
                        submitted_requests.append(submission)
                        submission_available.set()

        submission_task = asyncio.create_task(submit_requests())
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

    @staticmethod
    def next_response(loop, responses):
        async def receive():
            return await anext(responses, None)

        return asyncio.run_coroutine_threadsafe(receive(), loop)

    @staticmethod
    def close_responses(loop, responses):
        async def close():
            # Cancellation also closes a receive already running on the owning loop.
            if not responses.ag_running:
                await responses.aclose()

        return asyncio.run_coroutine_threadsafe(close(), loop)

    def results(self, loop, responses):
        """One transfer between threads carries all consecutive available results."""
        try:
            while (batch := self.next_response(loop, responses).result()) is not None:
                yield from batch
        finally:
            self.close_responses(loop, responses).result()

    async def async_batches(self, loop, responses):
        try:
            while (
                batch := await asyncio.wrap_future(self.next_response(loop, responses))
            ) is not None:
                yield batch
        finally:
            await asyncio.wrap_future(self.close_responses(loop, responses))

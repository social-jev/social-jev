"""Bounded concurrent submission with ordered result delivery."""

from __future__ import annotations

import asyncio
import threading
import weakref
from collections import deque
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

from .exceptions import InferenceError, combine_failures

if TYPE_CHECKING:
    from .engine import InferenceEngine


class Submission[T](NamedTuple):
    payload: T
    prompt_count: int
    token_count: int


class InferenceQueue:
    """Calls share capacity. Each call retains its own result order."""

    def __init__(self, inference_config: InferenceEngine.Config, submit_fn):
        self.inference_config = inference_config
        self.submit_fn = submit_fn
        limits = (
            inference_config.max_concurrent_submissions,
            inference_config.max_outstanding_prompts,
        )
        self.max_concurrent_submissions = min(limit for limit in limits if limit is not None)
        self.max_undelivered_submissions = (
            inference_config.result_buffer_factor * self.max_concurrent_submissions
        )
        self.outstanding_requests = 0
        self.outstanding_prompts = 0
        self.outstanding_tokens = 0
        self.capacity_changed = asyncio.Event()
        self.active_submissions: set[asyncio.Task] = set()
        self.stopping = False
        self.shutdown_lock = threading.Lock()

    # --- Startup and shutdown ------------------------------------------------

    @staticmethod
    def run_event_loop(loop):
        try:
            loop.run_forever()
        finally:
            loop.close()

    def start(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.run_event_loop, args=(self.loop,), daemon=True)
        self.thread.start()
        # if someone replaces a model without calling stop(), its thread would
        # wait forever. stop only this loop and leave any remote deployment running.
        self.request_loop_stop = weakref.finalize(
            self, self.loop.call_soon_threadsafe, self.loop.stop
        )
        self.request_loop_stop.atexit = False

    def stop_event_loop(self):
        self.request_loop_stop()
        self.thread.join()

    def close(self, release_resources):
        async def shutdown():
            await self.cancel_pending_submissions()
            await release_resources()
            await self.loop.shutdown_asyncgens()

        if not self.loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(shutdown(), self.loop).result()
            finally:
                self.stop_event_loop()

    async def cancel_pending_submissions(self):
        """Cancel each call's producer and wait for its entire task group."""
        # No caller can schedule another read or cleanup after shutdown starts.
        with self.shutdown_lock:
            self.stopping = True
        tasks = tuple(self.active_submissions)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # --- Submission limits ---------------------------------------------------

    async def acquire_submission_capacity(self, prompt_count: int, token_count: int):
        # One oversized prompt can run alone.
        while (
            self.outstanding_requests >= self.max_concurrent_submissions
            or (
                self.inference_config.max_outstanding_prompts is not None
                and self.outstanding_prompts + prompt_count
                > self.inference_config.max_outstanding_prompts
            )
            or (
                self.inference_config.max_outstanding_tokens is not None
                and self.outstanding_tokens
                and self.outstanding_tokens + token_count
                > self.inference_config.max_outstanding_tokens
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

    # --- Concurrent submission and ordered delivery --------------------------

    def start_submission_task(self, submit_requests):
        if self.stopping:
            message = "Inference has stopped"
            raise InferenceError(message)

        async def run_submissions():
            try:
                await submit_requests()
            except ExceptionGroup as errors:
                if len(errors.exceptions) == 1:
                    raise errors.exceptions[0] from None
                raise combine_failures(errors.exceptions) from errors

        submission_task = asyncio.create_task(run_submissions())
        self.active_submissions.add(submission_task)
        submission_task.add_done_callback(self.active_submissions.discard)
        return submission_task

    async def ordered_results(self, prepared_requests):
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
                        submission = group.create_task(self.submit_fn(request.payload))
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

    # --- Synchronous and asynchronous iteration ------------------------------

    def next_response(self, responses):
        async def receive():
            return await anext(responses, None)

        with self.shutdown_lock:
            if self.stopping:
                message = "Inference has stopped"
                raise InferenceError(message)
            return asyncio.run_coroutine_threadsafe(receive(), self.loop)

    def close_responses(self, responses):
        async def close():
            # Cancellation also closes a receive already running on the owning loop.
            if not responses.ag_running:
                await responses.aclose()

        with self.shutdown_lock:
            if self.stopping:
                return None
            return asyncio.run_coroutine_threadsafe(close(), self.loop)

    def submit(self, requests):
        """One transfer between threads carries all consecutive available results."""
        responses = self.ordered_results(requests)
        try:
            while (batch := self.next_response(responses).result()) is not None:
                yield from batch
        finally:
            cleanup = self.close_responses(responses)
            if cleanup is not None:
                cleanup.result()

    async def asubmit(self, requests):
        responses = self.ordered_results(requests)
        try:
            while (batch := await asyncio.wrap_future(self.next_response(responses))) is not None:
                yield batch
        finally:
            cleanup = self.close_responses(responses)
            if cleanup is not None:
                await asyncio.wrap_future(cleanup)

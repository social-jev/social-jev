"""Exercise the local async adapter with CPU scoring at the native vLLM boundary."""

import asyncio
import os
import sys
from types import SimpleNamespace

import pytest
import torch

from social_jev import Query, Request, SocialJev
from social_jev.engine import InferenceEngine
from social_jev.transformers import TransformersEngine


async def start_pending_query(model, request, active):
    model.engine.llm.hold = True
    task = asyncio.create_task(model.aquery(request))
    while not active:
        await asyncio.sleep(0.001)
    return task


def test_local_queries_share_engine_and_keep_results_with_their_call(  # noqa: C901 -- Exercise one complete local engine lifecycle.
    checkpoint, monkeypatch
):
    monkeypatch.setattr("social_jev.vllm.resolve_attention_backend", lambda _: "flex")
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    reference = SocialJev.from_pretrained(checkpoint)
    items = [
        Request(state="S", queries=[Query(text="Q", options=["A", "B"])]),
        Request(state="S S", queries=[Query(text="R", options=["C", "B", "A"])]),
    ]
    expected = [reference.query(item) for item in items]
    samples = {
        tuple(sample.ids): sample
        for batch in iter(reference.processor.encode(items).inputs.next, None)
        for sample in batch.prompts
    }
    reference.stop()
    seen = set()
    active = set()
    overlap = []
    cancelled = asyncio.Event()

    class CpuAsyncLLM:
        def __init__(self, args):
            self.model = TransformersEngine(args.model)
            self.args = args
            self.model_config = SimpleNamespace(max_model_len=256)
            self.hold = False

        @classmethod
        def from_engine_args(cls, args):
            assert "VLLM_WORKER_MULTIPROC_METHOD" not in os.environ
            return cls(args)

        async def encode(self, prompt, params, request_id):
            assert request_id not in seen
            seen.add(request_id)
            active.add(request_id)
            try:
                assert params.task == "embed"
                assert params is model.engine.pooling_params
                assert not hasattr(params, "extra_kwargs")
                if self.hold:
                    await asyncio.sleep(60)
                await asyncio.sleep(0.01)
                overlap.append(len(active))
                sample = samples[tuple(prompt["prompt_token_ids"])]
                [score] = self.model.process_batch([sample])
                yield SimpleNamespace(
                    finished=True, outputs=SimpleNamespace(data=torch.tensor(score))
                )
            except asyncio.CancelledError:
                cancelled.set()
                raise
            finally:
                active.remove(request_id)

        def shutdown(self):
            assert not active
            self.model.stop()

    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(
            AsyncEngineArgs=SimpleNamespace,
            PoolingParams=SimpleNamespace,
        ),
    )
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(PoolerConfig=SimpleNamespace))
    monkeypatch.setitem(
        sys.modules, "vllm.v1.engine.async_llm", SimpleNamespace(AsyncLLM=CpuAsyncLLM)
    )
    # Import this adapter against the substituted optional dependency for this test only.
    monkeypatch.delitem(sys.modules, "social_jev.vllm.offline", raising=False)
    monkeypatch.setenv("SOCIAL_JEV_MAX_OUTSTANDING_PROMPTS", "2")
    model = SocialJev.from_pretrained(
        checkpoint, backend="vllm", splitting_strategy="option", tensor_parallel_size=2
    )

    async def concurrent():
        assert [result async for result in model.aquery(iter(items), streaming=True)] == expected[
            0
        ] + expected[1]
        actual = await asyncio.gather(
            model.aquery(items[0]),
            model.aquery(items[1]),
            asyncio.to_thread(model.query, items[1]),
        )
        assert actual == [expected[0], expected[1], expected[1]]
        assert await model.aquery([]) == []
        task = await start_pending_query(model, items[0], active)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        while not cancelled.is_set() or active:
            await asyncio.sleep(0.001)
        model.engine.llm.hold = False
        assert await model.aquery(items[1]) == expected[1]

        pending = await start_pending_query(model, items[0], active)
        model.stop()
        with pytest.raises(asyncio.CancelledError):
            await pending

    try:
        assert model.processor.inference_config is model.engine.queue.inference_config
        assert model.processor.inference_config.submission_batch_size == 2
        assert model.query(items[0]) == expected[0]
        assert list(model.query(iter(items), streaming=True)) == expected[0] + expected[1]
        assert model.query([]) == []
        assert model.engine.llm.args.tensor_parallel_size == 2
        asyncio.run(asyncio.wait_for(concurrent(), timeout=10))
        assert max(overlap) > 1
    finally:
        model.stop()
        monkeypatch.delitem(sys.modules, "social_jev.vllm.offline", raising=False)
    assert not model.engine.queue.thread.is_alive()
    assert model.engine.queue.loop.is_closed()


@pytest.mark.parametrize("factor", [2, 3])
def test_preparing_prompts_together_does_not_tie_their_completion(monkeypatch, factor):
    from social_jev.queue import InferenceQueue, Submission  # noqa: PLC0415

    monkeypatch.setenv("SOCIAL_JEV_MAX_OUTSTANDING_PROMPTS", "2")
    monkeypatch.setenv("SOCIAL_JEV_MAX_OUTSTANDING_TOKENS", "8")
    monkeypatch.setenv("SOCIAL_JEV_RESULT_BUFFER_FACTOR", str(factor))
    config = InferenceEngine.Config.from_environment(
        ("MAX_OUTSTANDING_PROMPTS", "MAX_OUTSTANDING_TOKENS", "RESULT_BUFFER_FACTOR")
    )
    buffer_full = asyncio.Event()
    submitted = []

    async def submit(prompt_id):
        submitted.append(prompt_id)
        if prompt_id == 0:
            await buffer_full.wait()
        if prompt_id == 2 * factor - 1:
            buffer_full.set()
        return [prompt_id]

    async def run():
        submission_batches = iter([[Submission(prompt_id, 1, 4) for prompt_id in range(6)]])
        queue = InferenceQueue(config, submit_fn=submit)
        responses = queue.ordered_results(submission_batches)
        async with asyncio.timeout(5):
            scores = [score async for batch in responses for score in batch]
        assert scores == submitted == list(range(6))
        assert queue.outstanding_tokens == 0

    asyncio.run(run())


def test_shutdown_cancels_concurrent_calls_and_rejects_new_work():
    from social_jev.queue import InferenceQueue, Submission  # noqa: PLC0415

    async def run():
        config = InferenceEngine.Config(max_outstanding_prompts=2)
        both_running = asyncio.Event()
        active = set()

        async def submit(prompt):
            active.add(prompt)
            if len(active) == 2:
                both_running.set()
            try:
                await asyncio.Event().wait()
            finally:
                active.remove(prompt)

        queue = InferenceQueue(config, submit_fn=submit)

        def results(prompt):
            return queue.ordered_results(iter([[Submission(prompt, 1, 4)]]))

        calls = [asyncio.create_task(anext(results(prompt))) for prompt in range(2)]
        async with asyncio.timeout(5):
            await both_running.wait()
            await queue.cancel_pending_submissions()
            assert not active
            assert queue.outstanding_tokens == 0
            for call in calls:
                with pytest.raises(asyncio.CancelledError):
                    await call
            with pytest.raises(RuntimeError, match="stopped"):
                await anext(results(3))

    asyncio.run(run())

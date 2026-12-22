"""Offline vLLM pooling for the fixed scalar classification method."""

import asyncio
from itertools import batched, count
from typing import override

from vllm import (  # ty: ignore[unresolved-import] -- Optional Linux GPU dependency.
    AsyncEngineArgs,
    PoolingParams,
)
from vllm.config import PoolerConfig  # ty: ignore[unresolved-import]
from vllm.v1.engine.async_llm import AsyncLLM  # ty: ignore[unresolved-import]

from ..data import TokenizedSample
from ..submission import Submission, SubmissionManager
from . import state_pooling_params
from .engine import VLLMEngine


class OfflineVLLM(VLLMEngine):
    """Load a local vLLM model for synchronous or asynchronous inference.

    Args:
        model: Self-contained scalar checkpoint.

    Examples:
        >>> from social_jev.vllm import engine_settings
        >>> engine = OfflineVLLM(model, **engine_settings())  # doctest: +SKIP
        >>> engine.stop()  # doctest: +SKIP
    """

    def __init__(self, model, *, splitting_strategy="option", submissions=None, **settings):
        super().__init__(
            splitting_strategy,
            submissions or SubmissionManager.from_environment(self.submission_settings),
        )
        self.attention_backend = settings["hf_overrides"].get("state_split_attention_backend")
        settings["pooler_config"] = PoolerConfig(**settings["pooler_config"])
        self.pooling_params = PoolingParams(task="embed")
        self.request_ids = count()
        self.llm = None
        self.start_event_loop()
        try:
            asyncio.run_coroutine_threadsafe(self.start(model, settings), self.loop).result()
        except BaseException:
            self.stop()
            raise

    async def start(self, model, settings):
        self.llm = AsyncLLM.from_engine_args(AsyncEngineArgs(model=str(model), **settings))

    @override
    def prepare_requests(self, prompts):
        """Tokenization and layout construction run outside the vLLM event loop."""
        for batch in batched(prompts, 64):
            yield [
                Submission(
                    payload=(prompt.ids, self.parameters(prompt)),
                    prompt_count=1,
                    token_count=len(prompt),
                )
                for prompt in batch
            ]

    def parameters(self, prompt: TokenizedSample):
        if self.splitting_strategy == "state":
            return state_pooling_params(prompt, self.attention_backend)
        return self.pooling_params

    @override
    async def submit(self, request) -> list[float]:
        token_ids, params = request
        assert self.llm is not None
        output = None
        async for result in self.llm.encode(
            {"prompt_token_ids": token_ids},
            params,
            request_id=str(next(self.request_ids)),
        ):
            output = result
        assert output is not None
        assert output.finished
        return output.outputs.data.reshape(-1).tolist()

    async def shutdown(self):
        await self.submissions.cancel_pending_submissions()
        if self.llm is not None:
            self.llm.shutdown()
            self.llm = None
        await self.loop.shutdown_asyncgens()

    @override
    def stop(self):
        """Stop the engine, release its workers, and close its event-loop thread."""
        if self.loop.is_running():
            try:
                asyncio.run_coroutine_threadsafe(self.shutdown(), self.loop).result()
            finally:
                self.stop_event_loop()

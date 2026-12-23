"""Offline vLLM pooling for the fixed scalar classification method."""

import asyncio
from itertools import count
from typing import override

from vllm import (  # ty: ignore[unresolved-import] -- Optional Linux GPU dependency.
    AsyncEngineArgs,
    PoolingParams,
)
from vllm.config import PoolerConfig  # ty: ignore[unresolved-import]
from vllm.v1.engine.async_llm import AsyncLLM  # ty: ignore[unresolved-import]

from ..data import TokenizedSample
from ..engine import InferenceEngine
from ..queue import InferenceQueue, Submission
from . import SUBMISSION_SETTINGS, state_pooling_params


class OfflineVLLM(InferenceEngine):
    """Load a local vLLM model for synchronous or asynchronous inference.

    Args:
        model: Self-contained scalar checkpoint.

    Examples:
        >>> from social_jev.vllm import engine_settings
        >>> engine = OfflineVLLM(model, **engine_settings())  # doctest: +SKIP
        >>> engine.stop()  # doctest: +SKIP
    """

    submission_settings = SUBMISSION_SETTINGS

    def __init__(self, model, *, splitting_strategy="state", queue_config=None, **settings):
        self.splitting_strategy = splitting_strategy
        super().__init__(
            queue_config or InferenceQueue.Config.from_environment(self.submission_settings),
        )
        self.attention_backend = settings["hf_overrides"].get("state_split_attention_backend")
        settings["pooler_config"] = PoolerConfig(**settings["pooler_config"])
        self.pooling_params = PoolingParams(task="embed")
        self.request_ids = count()
        self.llm = None
        self.queue.start()
        try:
            asyncio.run_coroutine_threadsafe(self.start(model, settings), self.queue.loop).result()
        except BaseException:
            self.stop()
            raise

    async def start(self, model, settings):
        self.llm = AsyncLLM.from_engine_args(AsyncEngineArgs(model=str(model), **settings))

        self.max_model_len = self.llm.model_config.max_model_len

    @override
    def prepare_requests(self, batches):
        """Tokenization and layout construction run outside the vLLM event loop."""
        while (batch := batches.next()) is not None:
            yield [
                Submission(
                    payload=(prompt.ids, self.parameters(prompt)),
                    prompt_count=1,
                    token_count=len(prompt),
                )
                for prompt in batch.prompts
            ]

    def parameters(self, prompt: TokenizedSample):
        if self.splitting_strategy == "state":
            return state_pooling_params(prompt, self.attention_backend)
        return self.pooling_params

    @override
    async def submit_prompts(self, request) -> list[float]:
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

    async def release_model(self):
        if self.llm is not None:
            self.llm.shutdown()
            self.llm = None

    @override
    def stop(self):
        self.queue.close(self.release_model)

"""Local inference through the vLLM Python API."""

import asyncio
from itertools import count
from typing import override

from vllm import (
    AsyncEngineArgs,
    PoolingParams,
)
from vllm.config import PoolerConfig
from vllm.v1.engine.async_llm import AsyncLLM

from ..data import TokenizedSample
from ..engine import InferenceEngine
from ..queue import Submission
from . import SUBMISSION_SETTINGS, state_pooling_params


class OfflineVLLM(InferenceEngine):
    """A local vLLM engine that schedules each prompt independently."""

    submission_settings = SUBMISSION_SETTINGS

    def __init__(self, model, *, splitting_strategy="state", inference_config=None, **settings):
        self.splitting_strategy = splitting_strategy
        super().__init__(inference_config or self.Config.from_environment(self.submission_settings))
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
        """Create the async engine and read the context limit resolved by vLLM."""
        self.llm = AsyncLLM.from_engine_args(AsyncEngineArgs(model=str(model), **settings))

        self.max_model_len = self.llm.model_config.max_model_len

    @override
    def prepare_submissions(self, batches):
        """Prepare prompts together and give each its own submission to the scheduler."""
        while (batch := batches.next()) is not None:
            yield [
                Submission(
                    payload=(prompt.ids, self.pooling_params_for_prompt(prompt)),
                    prompt_count=1,
                    token_count=len(prompt),
                )
                for prompt in batch.prompts
            ]

    def pooling_params_for_prompt(self, prompt: TokenizedSample):
        """Attach the document layout for state splitting or reuse the option parameters."""
        if self.splitting_strategy == "state":
            return state_pooling_params(prompt, self.attention_backend)
        return self.pooling_params

    @override
    async def submit_prompts(self, request) -> list[float]:
        """Submit one prompt to vLLM and return its option scores."""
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
        """Shut down the local vLLM engine on its event loop."""
        if self.llm is not None:
            self.llm.shutdown()
            self.llm = None

    @override
    def stop(self):
        """Cancel pending submissions and shut down the engine."""
        self.queue.close(self.release_model)

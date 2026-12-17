"""Register the native pooling implementation in vLLM worker processes."""

from contextvars import ContextVar
from itertools import pairwise
from re import fullmatch
from typing import override

from vllm.plugins.io_processors.interface import IOProcessor  # ty: ignore[unresolved-import]

from ..data import TokenizedSample
from . import state_pooling_params


def register_io_processor():
    """Expose state prompts through vLLM's existing /pooling endpoint."""
    return "social_jev.vllm.plugin.StateSplitIOProcessor"


class StateSplitIOProcessor(IOProcessor):
    """Translate one HTTP state into the same inputs used by local inference."""

    def __init__(self, vllm_config, renderer):
        super().__init__(vllm_config, renderer)
        config = vllm_config.model_config
        self.backend = config.hf_config.state_split_attention_backend
        self.max_length = config.max_model_len
        # vLLM requests the tokens and pooling parameters in separate calls.
        # Keep the parameters local to each asynchronous request so concurrent
        # requests cannot overwrite one another's attention layouts.
        self.pending = ContextVar("state_pooling_params")

    @override
    def parse_data(self, data):
        ids, ends, roles = data["ids"], data["message_boundaries"], data["roles"]
        if (
            not 0 < len(ids) <= self.max_length
            or len(ends) != len(roles)
            or not fullmatch(r"state(?: query(?: option)+)+", " ".join(roles))
            or any(type(end) is not int for end in ends)
            or ends[-1] != len(ids) - 1
            or any(a >= b for a, b in pairwise([-1, *ends]))
        ):
            message = "Supply one complete tokenized state with matching roles and boundaries."
            raise ValueError(message)
        return TokenizedSample(ids, ends, roles)

    @override
    def pre_process(self, prompt, request_id=None, **kwargs):
        self.pending.set(state_pooling_params(prompt, self.backend))
        return {"prompt_token_ids": prompt.ids}

    @override
    def merge_pooling_params(self, params=None):
        pooling_params = self.pending.get()
        self.pending.set(None)
        return pooling_params

    @override
    def post_process(self, model_output, request_id=None, **kwargs):
        [result] = model_output
        return result.outputs.data.reshape(-1).tolist()


def register():
    """Make the fixed SocialJev architecture available to vLLM."""
    from vllm import (  # ty: ignore[unresolved-import]  # noqa: PLC0415
        ModelRegistry,
    )
    from vllm.v1.attention.backends.registry import (  # noqa: PLC0415  # ty: ignore[unresolved-import]
        AttentionBackendEnum,
        register_backend,
    )

    # vLLM worker processes read their configuration before loading our
    # plugin. We therefore register our implementation under the built-in
    # CUSTOM backend name, which they already recognize.
    register_backend(AttentionBackendEnum.CUSTOM, "social_jev.vllm.attention.StateSplitBackend")
    ModelRegistry.register_model("SocialJevPoolingModel", "social_jev.vllm.pooling:PoolingModel")

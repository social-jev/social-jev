"""Register the native pooling implementation in vLLM worker processes."""

from contextvars import ContextVar
from itertools import pairwise
from re import fullmatch
from typing import override

from vllm.plugins.io_processors.interface import IOProcessor

from ..data import TokenizedSample
from ..exceptions import InvalidRequestError
from . import state_pooling_params


def register_io_processor():
    """Expose state prompts through vLLM's existing /pooling endpoint."""
    return "social_jev.vllm.plugin.StateSplitIOProcessor"


# vLLM checks the task and validates the whole HTTP request before
# assigning one set of pooling parameters to each prompt.
class StatePoolingParams(list):
    """Pooling parameters for the states in one HTTP request."""

    task = "embed"

    def verify(self, model_config):
        """Validate every prompt in the HTTP request against the loaded model."""
        for params in self:
            params.verify(model_config)


class StateSplitIOProcessor(IOProcessor):
    """The vLLM plugin that reconstructs document prompts received over HTTP."""

    def __init__(self, vllm_config, renderer):
        super().__init__(vllm_config, renderer)
        config = vllm_config.model_config
        self.backend = config.hf_config.state_split_attention_backend
        self.max_model_len = config.max_model_len
        # vLLM requests the tokens and pooling parameters in separate calls.
        # Keep the parameters local to each asynchronous request so concurrent
        # requests cannot overwrite one another's attention layouts.
        self.pending = ContextVar("state_pooling_params")

    @override
    def parse_data(self, data):
        """Rebuild each tokenized document in request order."""
        return [self.parse_state(state) for state in data]

    def parse_state(self, data):
        """Check the token count, message roles and boundaries of one document."""
        sample = TokenizedSample.from_dict(data, max_model_len=self.max_model_len)
        ids, ends, roles = sample.ids, sample.message_boundaries, sample.roles
        if (
            not ids
            or len(ends) != len(roles)
            or not fullmatch(r"state(?: query(?: option)+)+", " ".join(roles))
            or any(type(end) is not int for end in ends)
            or ends[-1] != len(ids) - 1
            or any(a >= b for a, b in pairwise([-1, *ends]))
        ):
            message = "Supply one complete tokenized state with matching roles and boundaries."
            raise InvalidRequestError(message)
        return sample

    @override
    def pre_process(self, prompt, request_id=None, **kwargs):
        """Return token IDs and keep the corresponding layouts local to this request."""
        samples = prompt
        self.pending.set(
            StatePoolingParams(state_pooling_params(sample, self.backend) for sample in samples)
        )
        return [{"prompt_token_ids": sample.ids} for sample in samples]

    @override
    def merge_pooling_params(self, params=None):
        """Retrieve the layouts saved for this request and clear the pending reference."""
        pooling_params = self.pending.get()
        self.pending.set(None)
        return pooling_params

    @override
    def post_process(self, model_output, request_id=None, **kwargs):
        """Flatten scores into document, question and option order for the HTTP response."""
        return [
            score for result in model_output for score in result.outputs.data.reshape(-1).tolist()
        ]


def register():
    """Register the SocialJev pooling model and attention backend with vLLM."""
    from vllm import (  # noqa: PLC0415
        ModelRegistry,
    )
    from vllm.v1.attention.backends.registry import (  # noqa: PLC0415
        AttentionBackendEnum,
        register_backend,
    )

    # vLLM worker processes read their configuration before loading our
    # plugin. We therefore register our implementation under the built-in
    # CUSTOM backend name, which they already recognize.
    register_backend(AttentionBackendEnum.CUSTOM, "social_jev.vllm.attention.StateSplitBackend")
    ModelRegistry.register_model("SocialJevPoolingModel", "social_jev.vllm.pooling:PoolingModel")

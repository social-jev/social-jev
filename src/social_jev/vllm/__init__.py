"""Optional vLLM execution settings shared by offline and online inference."""

import os
from dataclasses import asdict, is_dataclass

from ..attention import AttentionLayout
from ..data import TokenizedSample
from ..exceptions import ConfigurationError

SUBMISSION_SETTINGS = (
    "TOKENIZATION_BATCH_SIZE",
    "SUBMISSION_BATCH_SIZE",
    "MAX_OUTSTANDING_PROMPTS",
    "MAX_OUTSTANDING_TOKENS",
    "RESULT_BUFFER_FACTOR",
)


def resolve_attention_backend(attention_backend):  # noqa: C901 -- keep backend selection in one place.
    """Choose the first supported kernel in the order FA4, FA3, Flex."""
    if attention_backend == "flex":
        return "flex"

    try:
        from vllm.vllm_flash_attn.flash_attn_interface import (  # noqa: PLC0415
            is_fa_version_supported,
        )
    except ImportError:
        if attention_backend == "auto":
            return "flex"
        raise

    for backend, version in (("fa4", 4), ("fa3", 3)):
        if attention_backend in ("auto", backend) and is_fa_version_supported(version):
            return backend

    if attention_backend == "auto":
        return "flex"

    message = (
        f"Attention backend {attention_backend!r} is unavailable. "
        "Set attention_backend='auto' to select an available backend."
    )
    raise ConfigurationError(message)


def config_dict(config):
    """Copy vLLM settings from a dataclass or mapping into a dictionary."""
    return asdict(config) if is_dataclass(config) else dict(config or {})


def batch_invariance_enabled() -> bool:
    """Read whether vLLM should produce batch-invariant results."""
    try:
        return bool(int(os.getenv("VLLM_BATCH_INVARIANT", "0")))
    except ValueError as error:
        message = "Set VLLM_BATCH_INVARIANT to 0 or 1."
        raise ConfigurationError(message) from error


def engine_settings(*, splitting_strategy="state", attention_backend="auto", **kwargs) -> dict:
    """Combine caller settings with the required classification integration."""
    state_split = splitting_strategy == "state"
    if state_split and batch_invariance_enabled():
        message = (
            "State splitting does not yet guarantee batch-invariant results. "
            "Use splitting_strategy='option' or set VLLM_BATCH_INVARIANT=0 before starting vLLM."
        )
        raise ConfigurationError(message)
    hf_overrides = kwargs.get("hf_overrides") or {}
    if "state_split_attention_backend" in hf_overrides:
        message = (
            "SocialJev manages state_split_attention_backend internally. "
            "Remove it from hf_overrides and configure splitting_strategy "
            "and attention_backend directly in SocialJev.from_pretrained()."
        )
        raise ConfigurationError(message)
    attention_backend = resolve_attention_backend(attention_backend)
    settings = dict(kwargs)
    settings.setdefault("async_scheduling", True)
    settings["splitting_strategy"] = splitting_strategy
    settings["hf_overrides"] = {
        **hf_overrides,
        "architectures": ["SocialJevPoolingModel"],
    }
    pooler = config_dict(settings.get("pooler_config"))
    settings["pooler_config"] = {
        **pooler,
        "seq_pooling_type": "LAST",
    }
    attention = config_dict(settings.get("attention_config"))
    if attention.get("backend_per_kind"):
        message = (
            "attention_config.backend_per_kind overrides the attention backend "
            "selected by SocialJev. Remove backend_per_kind and select the "
            "attention implementation with attention_backend."
        )
        raise ConfigurationError(message)
    settings["runner"] = "pooling"
    if state_split:
        settings["hf_overrides"]["state_split_attention_backend"] = attention_backend
        settings.update(
            attention_config={
                **attention,
                "backend": "CUSTOM",
            },
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
        )
    else:
        attention["backend"] = "FLEX_ATTENTION" if attention_backend == "flex" else "FLASH_ATTN"
        if attention_backend != "flex":
            attention["flash_attn_version"] = int(attention_backend[-1])
        settings["attention_config"] = attention
    return settings


def state_pooling_params(sample: TokenizedSample, attention_backend: str):
    """Build pooling parameters for one document and all its questions.

    Both local inference and the HTTP server derive the attention layout
    and option positions from the same tokenized sample.
    """
    from vllm import PoolingParams  # noqa: PLC0415

    # We measured that sending the full attention layout over HTTP took
    # longer than rebuilding it here from token IDs, message boundaries and
    # roles. Both local and remote inference therefore build the layout here
    # instead of in Processor.encode().
    layout = AttentionLayout(sample, attention_backend)
    return PoolingParams(
        task="embed",
        extra_kwargs={
            "attention_layout": layout.visibility,
            "position_ids": sample.position_ids.tobytes(),
            "option_positions": [end for query in sample.option_positions for end in query],
        },
    )

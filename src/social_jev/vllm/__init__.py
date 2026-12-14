"""Optional vLLM execution settings shared by offline and online inference."""

import warnings
from dataclasses import asdict, is_dataclass

from ..data import AttentionLayoutStep, TokenizedSample


def resolve_attention_backend(attention_backend):  # noqa: C901 -- keep fallback order and warnings together.
    """Choose the first supported kernel in the order FA4, FA3, Flex."""
    if attention_backend == "flex":
        return "flex"

    try:
        from vllm.vllm_flash_attn.flash_attn_interface import (  # noqa: PLC0415  # ty: ignore[unresolved-import]
            is_fa_version_supported,
        )
    except ImportError:
        if attention_backend != "auto":
            raise
        warnings.warn("Could not import FlashAttention. Using FlexAttention.", stacklevel=2)
        return "flex"

    if attention_backend == "auto":
        if is_fa_version_supported(4):
            return "fa4"
        if is_fa_version_supported(3):
            warnings.warn("FA4 is unavailable. Using FA3.", stacklevel=2)
            return "fa3"
        warnings.warn("FA4 and FA3 are unavailable. Using FlexAttention.", stacklevel=2)
        return "flex"

    if attention_backend in ("fa4", "fa3") and is_fa_version_supported(int(attention_backend[-1])):
        return attention_backend
    message = f"Unsupported attention_backend {attention_backend!r} on this device"
    raise ValueError(message)


def engine_settings(*, splitting_strategy="option", attention_backend="auto", **kwargs) -> dict:
    """Combine caller settings with the required classification integration."""
    attention_backend = resolve_attention_backend(attention_backend)
    settings = dict(kwargs)
    state_split = splitting_strategy == "state"
    settings["hf_overrides"] = {
        **(settings.get("hf_overrides") or {}),
        "architectures": ["SocialJevPoolingModel"],
    }
    pooler = settings.get("pooler_config") or {}
    if is_dataclass(pooler):
        pooler = asdict(pooler)
    settings["pooler_config"] = {
        **pooler,
        "seq_pooling_type": "LAST",
    }
    attention = settings.get("attention_config") or {}
    if is_dataclass(attention):
        attention = asdict(attention)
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
        config = dict(attention)
        config["backend"] = "FLEX_ATTENTION" if attention_backend == "flex" else "FLASH_ATTN"
        if attention_backend != "flex":
            config["flash_attn_version"] = int(attention_backend[-1])
        settings["attention_config"] = config
    return settings


def state_pooling_params(sample: TokenizedSample, attention_backend: str):
    """Prepare one complete passage for the local or HTTP engine."""
    from vllm import PoolingParams  # noqa: PLC0415  # ty: ignore[unresolved-import]

    # We measured that sending the full attention layout over HTTP took
    # longer than rebuilding it here from token IDs, message boundaries and
    # roles. Both local and remote inference therefore build the layout here
    # instead of in Processor.encode().
    prompt = AttentionLayoutStep([sample], attention_backend).next()
    assert prompt is not None
    assert prompt.attention_layout is not None
    return PoolingParams(
        task="embed",
        extra_kwargs={
            "attention_layout": prompt.attention_layout.visibility,
            "position_ids": prompt.position_ids.tobytes(),
            "option_positions": [end for query in prompt.option_positions for end in query],
        },
    )

"""Optional vLLM execution settings shared by offline and online inference."""

from dataclasses import asdict, is_dataclass

from ..data import AttentionLayoutStep, TokenizedSample


def engine_settings(*, splitting_strategy="option", attention_backend="flex", **kwargs) -> dict:
    """Combine caller settings with the required classification integration."""
    settings = dict(kwargs)
    state_split = splitting_strategy == "state"
    settings["hf_overrides"] = {
        **(settings.get("hf_overrides") or {}),
        "architectures": [
            "SocialJevStateSplitPoolingModel" if state_split else "SocialJevPoolingModel"
        ],
    }
    pooler = settings.get("pooler_config") or {}
    if is_dataclass(pooler):
        pooler = asdict(pooler)
    settings["pooler_config"] = {
        **pooler,
        "seq_pooling_type": "LAST",
    }
    settings["runner"] = "pooling"
    if state_split:
        settings["hf_overrides"]["state_split_attention_backend"] = attention_backend
        settings.update(
            attention_config={
                **(settings.get("attention_config") or {}),
                "backend": "CUSTOM",
            },
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
        )
    return settings


def state_pooling_params(sample: TokenizedSample, attention_backend: str):
    """Prepare one complete passage for the local or HTTP engine."""
    from vllm import PoolingParams  # noqa: PLC0415  # ty: ignore[unresolved-import]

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

"""Optional vLLM execution settings shared by offline and online inference."""

from dataclasses import asdict, is_dataclass

import numpy as np

from ..data import AttentionLayoutStep, TokenizedSample


def engine_settings(**kwargs) -> dict:
    """Combine caller settings with the required classification integration."""
    settings = dict(kwargs)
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
    settings["runner"] = "pooling"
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
            "position_ids": np.asarray(prompt.position_ids, dtype=np.int32).tobytes(),
            "option_positions": [end for query in prompt.option_positions for end in query],
        },
    )

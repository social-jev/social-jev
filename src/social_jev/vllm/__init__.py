"""Optional vLLM execution settings shared by offline and online inference."""

from dataclasses import asdict, is_dataclass


def engine_settings(*, splitting_strategy="option", attention_backend="flex", **kwargs) -> dict:
    """Combine caller settings with the required classification integration."""
    settings = dict(kwargs)
    state_split = splitting_strategy == "state"
    settings["hf_overrides"] = {
        **(settings.get("hf_overrides") or {}),
        "architectures": ["SocialJevStatePoolingModel" if state_split else "SocialJevPoolingModel"],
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
        # vLLM validates attention_config before AsyncEngineArgs loads general plugins.
        from vllm.plugins import (  # ty: ignore[unresolved-import]  # noqa: PLC0415
            load_general_plugins,
        )

        load_general_plugins()
        settings["hf_overrides"]["social_jev_attention_backend"] = attention_backend
        settings.update(
            attention_config={
                **(settings.get("attention_config") or {}),
                "backend": "SOCIAL_JEV_STATE",
            },
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
        )
    return settings

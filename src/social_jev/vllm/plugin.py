"""Register the native pooling implementation in vLLM worker processes."""


def register():
    """Make the fixed SocialJev architecture available to vLLM."""
    from vllm import (  # ty: ignore[unresolved-import]  # noqa: PLC0415
        ModelRegistry,
    )
    from vllm.v1.attention.backends.registry import (  # noqa: PLC0415  # ty: ignore[unresolved-import]
        AttentionBackendEnum,
        register_backend,
    )

    # Spawned processes deserialize the backend before loading plugins.
    register_backend(AttentionBackendEnum.CUSTOM, "social_jev.vllm.pooling.StateSplitBackend")
    ModelRegistry.register_model("SocialJevPoolingModel", "social_jev.vllm.pooling:PoolingModel")

    ModelRegistry.register_model(
        "SocialJevStateSplitPoolingModel", "social_jev.vllm.pooling:StateSplitModel"
    )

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

    # vLLM worker processes read their configuration before loading our
    # plugin. We therefore register our implementation under the built-in
    # CUSTOM backend name, which they already recognize.
    register_backend(AttentionBackendEnum.CUSTOM, "social_jev.vllm.attention.StateSplitBackend")
    ModelRegistry.register_model("SocialJevPoolingModel", "social_jev.vllm.pooling:PoolingModel")

"""Native vLLM Qwen3 execution with a replicated trained scalar pooler."""

from vllm.model_executor.layers.pooler import (  # ty: ignore[unresolved-import]
    Pooler,
)
from vllm.model_executor.model_loader.weight_utils import (  # ty: ignore[unresolved-import]
    default_weight_loader,
)
from vllm.model_executor.models.adapters import (  # ty: ignore[unresolved-import]
    as_embedding_model,
)
from vllm.model_executor.models.qwen3 import (  # ty: ignore[unresolved-import]
    Qwen3ForCausalLM,
)

from ..model import DecisionHead


class ScalarPooler(Pooler):
    """Apply the trained decision head to completed candidates' terminal tokens.

    Args:
        config: Checkpoint backbone and trained head settings.
        trust_remote_code: Allow execution of the saved head definition.

    Examples:
        >>> pooler = ScalarPooler(config)  # doctest: +SKIP
    """

    def __init__(self, config, *, trust_remote_code=False):
        """Create the replicated scalar head on the worker's allocation device."""
        super().__init__()
        decision_head = DecisionHead.load_saved_class(config, trust_remote_code=trust_remote_code)
        self.decision_head = decision_head(config.backbone_config.hidden_size)

    def get_supported_tasks(self):
        """Expose scalar logits through vLLM's pooling transport."""
        return {"embed"}

    def forward(self, hidden_states, pooling_metadata):
        """Select the final token and return raw logits without normalization."""
        cursor = pooling_metadata.get_pooling_cursor()
        hidden = hidden_states[cursor.last_token_indices_gpu]
        dtype = next(self.decision_head.parameters(), hidden).dtype
        logits = self.decision_head(hidden.to(dtype)).float().unsqueeze(-1)
        return list(logits.unbind())


class PoolingModel(as_embedding_model(Qwen3ForCausalLM)):
    """Use vLLM's native Qwen3 backbone and the checkpoint's decision head.

    Args:
        vllm_config: Engine-supplied model configuration.
        prefix: Engine-supplied parameter prefix.

    Examples:
        >>> from social_jev.vllm.plugin import register
        >>> register()  # doctest: +SKIP
    """

    def __init__(self, *, vllm_config, prefix=""):
        """Replace the embedding wrapper's default pooler with scalar scoring."""
        config = vllm_config.model_config.hf_config
        backbone_view = vllm_config.with_hf_config(
            config.backbone_config, architectures=["Qwen3ForCausalLM"]
        )
        super().__init__(vllm_config=backbone_view, prefix=prefix)
        self.pooler = ScalarPooler(
            config, trust_remote_code=vllm_config.model_config.trust_remote_code
        )

    def load_weights(self, weights):
        """Route backbone weights to native loading and head weights to the pooler."""
        loaded_head = set()
        remaining = self.pooler.decision_head.state_dict(keep_vars=True)

        def backbone_weights():
            """Consume the checkpoint once while loading the trained head parameters."""
            for name, value in weights:
                if name.startswith("decision_head."):
                    suffix = name.removeprefix("decision_head.")
                    default_weight_loader(remaining.pop(suffix), value)
                    loaded_head.add(f"pooler.decision_head.{suffix}")
                else:
                    yield name.replace("backbone.", "model.", 1), value

        loaded = super().load_weights(backbone_weights())
        if remaining:
            message = f"Missing decision head tensors: {sorted(remaining)}"
            raise ValueError(message)
        return loaded | loaded_head

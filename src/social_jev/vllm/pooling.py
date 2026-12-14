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
from vllm.v1.worker.gpu.model_states.default import (  # ty: ignore[unresolved-import]
    DefaultModelState,
)

from ..model import DecisionHead
from .batching import StateSplitModelState


class ScalarPooler(Pooler):
    """Apply the trained decision head to completed candidates' terminal tokens.

    Args:
        config: Checkpoint backbone and trained head settings.

    Examples:
        >>> pooler = ScalarPooler(config)  # doctest: +SKIP
    """

    def __init__(self, config):
        """Create the replicated scalar head on the worker's allocation device."""
        super().__init__()
        self.state_split_metadata = None
        self.decision_head = DecisionHead(config.backbone_config.hidden_size)

    def get_supported_tasks(self):
        """Expose scalar logits through vLLM's pooling transport."""
        return {"embed"}

    def forward(self, hidden_states, pooling_metadata):
        """Select the final token and return raw logits without normalization."""
        batch = self.state_split_metadata
        self.state_split_metadata = None
        if batch is None:
            indices = pooling_metadata.get_pooling_cursor().last_token_indices_gpu
        else:
            indices = batch.option_positions
        hidden = hidden_states[indices]
        dtype = next(self.decision_head.parameters()).dtype
        scores = self.decision_head(hidden.to(dtype)).float()
        return list(scores.split(1 if batch is None else batch.option_counts))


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
        state_split = getattr(config, "state_split_attention_backend", None) is not None
        if state_split and not vllm_config.use_v2_model_runner:
            message = "State splitting requires the vLLM V2 model runner."
            raise ValueError(message)

        backbone_view = vllm_config.with_hf_config(
            config.backbone_config, architectures=["Qwen3ForCausalLM"]
        )
        super().__init__(vllm_config=backbone_view, prefix=prefix)
        self.pooler = ScalarPooler(config)
        self.state_split = state_split

    def get_model_state_cls(self):
        """Select batch preparation once when vLLM initializes the model."""
        return StateSplitModelState if self.state_split else DefaultModelState

    def load_weights(self, weights):
        """Route backbone weights to native loading and head weights to the pooler."""
        loaded_head = set()
        parameters = dict(self.pooler.decision_head.named_parameters())

        def backbone_weights():
            """Consume the checkpoint once while loading the trained head parameters."""
            for name, value in weights:
                if name.startswith("decision_head."):
                    suffix = name.removeprefix("decision_head.")
                    default_weight_loader(parameters[suffix], value)
                    loaded_head.add(f"pooler.decision_head.{suffix}")
                else:
                    yield name.replace("backbone.", "model.", 1), value

        loaded = super().load_weights(backbone_weights())
        return loaded | loaded_head

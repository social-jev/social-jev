"""Option scoring with vLLM's Qwen3 backbone and the checkpoint's decision head."""

from vllm.model_executor.layers.pooler import (
    Pooler,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
)
from vllm.model_executor.models.adapters import (
    as_embedding_model,
)
from vllm.model_executor.models.qwen3 import (
    Qwen3ForCausalLM,
)
from vllm.v1.worker.gpu.model_states.default import (
    DefaultModelState,
)

from ..exceptions import ConfigurationError
from ..model import DecisionHead
from .batching import StateSplitModelState


class DecisionHeadPooler(Pooler):
    """The component of SocialJev's vLLM model that scores answer options.

    Each option is represented by the hidden state of its final token.
    """

    def __init__(self, config, *, trust_remote_code: bool = False):
        super().__init__()
        self.state_split_metadata = None
        head_config = config.decision_head_config
        head_class = head_config.load_saved_class(trust_remote_code=trust_remote_code)
        self.decision_head = DecisionHead.from_config(head_config, head_class=head_class)

    def get_supported_tasks(self):
        """Expose scalar logits through vLLM's pooling transport."""
        return {"embed"}

    def forward(self, hidden_states, pooling_metadata):
        """Apply the decision head to all options in one pass.

        Return one tensor per prompt, with scores in option order.
        """
        batch = self.state_split_metadata
        self.state_split_metadata = None
        if batch is None:
            indices = pooling_metadata.get_pooling_cursor().last_token_indices_gpu
        else:
            indices = batch.option_positions
        hidden = hidden_states[indices]
        dtype = next(self.decision_head.parameters(), hidden).dtype
        scores = self.decision_head(hidden.to(dtype)).float()
        return list(scores.split(1 if batch is None else batch.option_counts))


# vLLM creates the embedding model class at runtime.
class PoolingModel(as_embedding_model(Qwen3ForCausalLM)):  # ty: ignore[unsupported-base]
    """SocialJev's vLLM model, with a Qwen3 backbone and a decision head on each device."""

    def __init__(self, *, vllm_config, prefix=""):
        """Replace the default embedding pooler with the checkpoint's decision head."""
        config = vllm_config.model_config.hf_config
        state_split = getattr(config, "state_split_attention_backend", None) is not None
        if state_split and not vllm_config.use_v2_model_runner:
            message = "State splitting requires the vLLM V2 model runner."
            raise ConfigurationError(message)

        backbone_view = vllm_config.with_hf_config(
            config.backbone_config, architectures=["Qwen3ForCausalLM"]
        )
        super().__init__(vllm_config=backbone_view, prefix=prefix)
        self.pooler = DecisionHeadPooler(
            config, trust_remote_code=vllm_config.model_config.trust_remote_code
        )
        self.state_split = state_split

    def get_model_state_cls(self):
        """Select batch preparation once when vLLM initializes the model."""
        return StateSplitModelState if self.state_split else DefaultModelState

    def load_weights(self, weights):
        """Route backbone weights to native loading and head weights to the pooler."""
        loaded_head = set()
        # custom heads can store persistent buffers alongside their parameters
        head_tensors = self.pooler.decision_head.state_dict(keep_vars=True)

        def backbone_weights():
            """Consume the checkpoint once while loading the trained head parameters."""
            for name, value in weights:
                if name.startswith("decision_head."):
                    suffix = name.removeprefix("decision_head.")
                    default_weight_loader(head_tensors.pop(suffix), value)
                    loaded_head.add(f"pooler.decision_head.{suffix}")
                else:
                    yield name.replace("backbone.", "model.", 1), value

        loaded = super().load_weights(backbone_weights())
        if head_tensors:
            message = f"Missing decision head tensors: {sorted(head_tensors)}"
            raise ConfigurationError(message)
        return loaded | loaded_head

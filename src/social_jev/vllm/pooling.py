"""Native vLLM Qwen3 execution with a replicated trained scalar pooler."""

from dataclasses import dataclass

import numpy as np
import torch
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
        self.state_batch = None
        self.decision_head = DecisionHead(config.backbone_config.hidden_size)

    def get_supported_tasks(self):
        """Expose scalar logits through vLLM's pooling transport."""
        return {"embed"}

    def forward(self, hidden_states, pooling_metadata):
        """Select the final token and return raw logits without normalization."""
        batch = self.state_batch
        self.state_batch = None
        if batch is None:
            indices = pooling_metadata.get_pooling_cursor().last_token_indices_gpu
        else:
            indices = batch.option_end_indices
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
        backbone_view = vllm_config.with_hf_config(
            config.backbone_config, architectures=["Qwen3ForCausalLM"]
        )
        super().__init__(vllm_config=backbone_view, prefix=prefix)
        self.pooler = ScalarPooler(config)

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


@dataclass
class StateSplitBatch:
    """Rows to score in the order vLLM scheduled the prompts."""

    option_end_indices: torch.Tensor
    option_counts: list[int]

    @classmethod
    def from_requests(cls, request_layouts, batch, device):
        prompts = [request_layouts[request_id] for request_id in batch.req_ids]
        offsets = np.asarray(batch.query_start_loc_np[: len(prompts) + 1])
        lengths = np.diff(offsets)
        positions = [np.frombuffer(prompt["position_ids"], np.int32) for prompt in prompts]
        if any(batch.num_computed_tokens_np[: len(prompts)]) or not np.array_equal(
            lengths, list(map(len, positions))
        ):
            message = "State splitting requires a complete, uncached prefill."
            raise ValueError(message)
        positions_on_device = torch.from_numpy(np.concatenate(positions)).to(device)
        batch.positions.zero_()
        batch.positions[: offsets[-1]].copy_(positions_on_device)
        ends = [prompt["option_positions"] for prompt in prompts]
        counts = list(map(len, ends))
        rows = np.repeat(offsets[:-1], counts) + np.concatenate(ends)
        return cls(torch.from_numpy(rows).to(device), counts)


class StateSplitModelState(DefaultModelState):
    """Associate each vLLM request ID with its layout until vLLM removes it."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.request_layouts = {}

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        params = new_req_data.pooling_params
        self.request_layouts[new_req_data.req_id] = params.extra_kwargs

    def remove_request(self, req_id):
        super().remove_request(req_id)
        self.request_layouts.pop(req_id, None)

    def preprocess_state(self, input_batch, *args, **kwargs):
        # vLLM calls this hook only for real forwards, before prepare_attn.
        super().preprocess_state(input_batch, *args, **kwargs)
        self.model.pooler.state_batch = StateSplitBatch.from_requests(
            self.request_layouts, input_batch, self.device
        )


class StateSplitModel(PoolingModel):
    def __init__(self, *, vllm_config, prefix=""):
        if not vllm_config.use_v2_model_runner:
            message = "State splitting requires the vLLM V2 model runner."
            raise ValueError(message)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    @staticmethod
    def get_model_state_cls():
        return StateSplitModelState

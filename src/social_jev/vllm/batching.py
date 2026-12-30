"""Align state-split requests with the batch scheduled by vLLM."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.v1.worker.gpu.model_states.default import (
    DefaultModelState,
)

from ..attention import ATTENTION_LAYOUTS
from ..exceptions import InferenceError
from .attention import BATCH_ATTENTION_LAYOUTS

if TYPE_CHECKING:
    from .pooling import DecisionHeadPooler


@dataclass
class StateSplitMetadata:
    """The option positions and attention layout for one scheduled vLLM batch."""

    option_positions: torch.Tensor
    """Rows of the scheduled hidden states that end an option."""
    option_counts: list[int]
    """Number of scores to return for each prompt in scheduler order."""
    num_tokens: int
    """Number of scheduled tokens before padding."""
    attention_layout: object
    """Which tokens each scheduled token can attend to, in the selected backend's format."""
    attention: Callable
    """Kernel that applies the layout to the queries, keys and values in each layer."""

    @classmethod
    def from_requests(cls, request_layouts, batch, device, build_batch_attention_layout):
        """Map complete prompts to token rows in the order chosen by vLLM."""
        prompts = [request_layouts[request_id] for request_id in batch.req_ids]
        offsets = np.asarray(batch.query_start_loc_np[: len(prompts) + 1])
        lengths = np.diff(offsets)
        positions = [np.frombuffer(prompt["position_ids"], np.int32) for prompt in prompts]
        if any(batch.num_computed_tokens_np[: len(prompts)]) or not np.array_equal(
            lengths, list(map(len, positions))
        ):
            message = "State splitting requires a complete, uncached prefill."
            raise InferenceError(message)
        positions_on_device = torch.from_numpy(np.concatenate(positions)).to(device)
        batch.positions.zero_()
        batch.positions[: offsets[-1]].copy_(positions_on_device)
        ends = [prompt["option_positions"] for prompt in prompts]
        counts = list(map(len, ends))
        rows = np.repeat(offsets[:-1], counts) + np.concatenate(ends)
        layouts = [prompt["attention_layout"] for prompt in prompts]
        attention_layout, attention = build_batch_attention_layout(layouts, lengths, device)
        return cls(
            torch.from_numpy(rows).to(device), counts, int(offsets[-1]), attention_layout, attention
        )


class StateSplitModelState(DefaultModelState):
    """The per-request layouts and current batch metadata used by the vLLM model."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.pooler: DecisionHeadPooler = model.pooler
        self.request_layouts = {}
        self.build_batch_attention_layout = BATCH_ATTENTION_LAYOUTS[
            self.model_config.hf_config.state_split_attention_backend
        ]
        self.scheduled_input = None

    def add_request(self, req_index, new_req_data):
        """Store the prompt layout, synthesizing a causal layout only for vLLM warmup."""
        super().add_request(req_index, new_req_data)
        layout = new_req_data.pooling_params.extra_kwargs
        if layout is None:
            # vLLM generates its own warmup requests without attention layouts.
            # Treat these as ordinary causal sequences, but reject missing layouts
            # on real requests to preserve independence between options.
            if not new_req_data.req_id.startswith("_warmup_"):
                message = "State splitting requires an attention layout for every passage."
                raise InferenceError(message)
            length = new_req_data.prompt_len
            backend = self.model_config.hf_config.state_split_attention_backend
            layout = {
                "attention_layout": ATTENTION_LAYOUTS[backend]([length - 1], ["state"]),
                "position_ids": np.arange(length, dtype=np.int32).tobytes(),
                "option_positions": [length - 1],
            }
        self.request_layouts[new_req_data.req_id] = layout

    def remove_request(self, req_id):
        """Drop the layout when vLLM removes its request."""
        super().remove_request(req_id)
        self.request_layouts.pop(req_id, None)

    def preprocess_state(self, input_batch, *args, **kwargs):
        """Align option positions and attention ranges with the scheduled tokens."""
        super().preprocess_state(input_batch, *args, **kwargs)
        self.scheduled_input = input_batch
        self.pooler.state_split_metadata = StateSplitMetadata.from_requests(
            self.request_layouts, input_batch, self.device, self.build_batch_attention_layout
        )

    def prepare_attn(  # noqa: PLR0913, PLR0917 -- vLLM model-state hook.
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        """Share batch metadata across layers only for the input that supplied it."""
        del cudagraph_mode, block_tables, slot_mappings, kv_cache_config
        del for_capture, ubatch_idx, model_specific_attn_metadata
        batch = self.pooler.state_split_metadata if input_batch is self.scheduled_input else None
        return {
            name: batch for groups in attn_groups for group in groups for name in group.layer_names
        }

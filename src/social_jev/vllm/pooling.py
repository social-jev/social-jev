"""Native vLLM Qwen3 execution with a replicated trained scalar pooler."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import override

import numpy as np
import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention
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
from vllm.v1.attention.backend import AttentionCGSupport  # ty: ignore[unresolved-import]
from vllm.v1.attention.backends.flex_attention import (  # ty: ignore[unresolved-import]
    FlexAttentionBackend,
    FlexAttentionImpl,
    FlexAttentionMetadataBuilder,
)
from vllm.v1.worker.gpu.model_states.default import (  # ty: ignore[unresolved-import]
    DefaultModelState,
)

from ..attention import ATTENTION_LAYOUTS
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
    num_actual_tokens: int
    metadata: object
    attention: Callable

    @classmethod
    def from_requests(cls, request_layouts, batch, device, assemble):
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
        layouts = [prompt["attention_layout"] for prompt in prompts]
        metadata, attention = assemble(layouts, lengths, device)
        return cls(torch.from_numpy(rows).to(device), counts, int(offsets[-1]), metadata, attention)


class StateSplitModelState(DefaultModelState):
    """Align passage layouts and option endpoints with the token order scheduled by vLLM."""

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.request_layouts = {}
        self.assemble = BATCH_LAYOUTS[self.model_config.hf_config.state_split_attention_backend]
        self.scheduled_input = None

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        layout = new_req_data.pooling_params.extra_kwargs
        if layout is None:
            # vLLM 0.33 sends its own causal prompts during kernel warmup.
            if not new_req_data.req_id.startswith("_warmup_"):
                message = "State splitting requires an attention layout for every passage."
                raise ValueError(message)
            length = new_req_data.prompt_len
            backend = self.model_config.hf_config.state_split_attention_backend
            layout = {
                "attention_layout": ATTENTION_LAYOUTS[backend]([length - 1], ["state"]),
                "position_ids": np.arange(length, dtype=np.int32).tobytes(),
                "option_positions": [length - 1],
            }
        self.request_layouts[new_req_data.req_id] = layout

    def remove_request(self, req_id):
        super().remove_request(req_id)
        self.request_layouts.pop(req_id, None)

    def preprocess_state(self, input_batch, *args, **kwargs):
        super().preprocess_state(input_batch, *args, **kwargs)
        self.scheduled_input = input_batch
        self.model.pooler.state_batch = StateSplitBatch.from_requests(
            self.request_layouts, input_batch, self.device, self.assemble
        )

    def prepare_attn(  # noqa: PLR0913, PLR0917 -- vLLM model-state hook.
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        **kwargs,
    ):
        del cudagraph_mode, block_tables, slot_mappings, kv_cache_config, kwargs
        batch = self.model.pooler.state_batch if input_batch is self.scheduled_input else None
        return {
            name: batch for groups in attn_groups for group in groups for name in group.layer_names
        }


class StateSplitModel(PoolingModel):
    def __init__(self, *, vllm_config, prefix=""):
        if not vllm_config.use_v2_model_runner:
            message = "State splitting requires the vLLM V2 model runner."
            raise ValueError(message)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    @staticmethod
    def get_model_state_cls():
        return StateSplitModelState


BLOCK_SIZE = 128


def flex_mask(bounds, device):
    """Classify full, partial, and skipped blocks on the CPU before the forward."""
    length = len(bounds)
    rows = np.arange(0, length, BLOCK_SIZE)
    starts = bounds[:, [0, 2, 4]]
    ends = np.minimum(
        np.column_stack((bounds[:, 1], bounds[:, 3], np.arange(1, length + 1))),
        np.arange(1, length + 1)[:, None],
    )
    first, last = np.minimum.reduceat(starts, rows), np.maximum.reduceat(ends, rows)
    common_first, common_last = np.maximum.reduceat(starts, rows), np.minimum.reduceat(ends, rows)
    left = rows[None, :, None]
    possible = ((left + BLOCK_SIZE > first[:, None]) & (left < last[:, None])).any(2)
    full = ((left >= common_first[:, None]) & (left + BLOCK_SIZE <= common_last[:, None])).any(2)

    def indices(selected):
        counts = selected.sum(1, dtype=np.int32)
        row, column = np.nonzero(selected)
        slots = np.arange(len(row)) - np.repeat(np.cumsum(counts) - counts, counts)
        table = np.zeros(selected.shape, dtype=np.int32)
        table[row, slots] = column
        return (
            torch.from_numpy(counts[None, None]).to(device),
            torch.from_numpy(table[None, None]).to(device),
        )

    visibility = torch.from_numpy(bounds).to(device)

    def visible(_batch, _head, query, key):
        state_start, state_end, query_start, query_end, own = visibility[
            query.clamp(max=length - 1)
        ].unbind(-1)
        return (
            (query < length)
            & (key <= query)
            & (
                ((key >= state_start) & (key < state_end))
                | ((key >= query_start) & (key < query_end))
                | (key >= own)
            )
        )

    return BlockMask.from_kv_blocks(
        *indices(possible & ~full),
        *indices(full),
        BLOCK_SIZE=BLOCK_SIZE,
        mask_mod=visible,
        seq_lengths=(length, length),
        compute_q_blocks=False,
    )


def cumulative_lengths(lengths):
    return np.asarray([0, *np.cumsum(lengths)], dtype=np.int32)


def flex_batch(layouts, lengths, device):
    bounds = batch_bounds(layouts, lengths)
    return flex_mask(bounds, device), flex_forward


def batch_bounds(layouts, lengths):
    return np.concatenate(
        [
            np.frombuffer(layout["bounds"], np.int32).reshape(-1, 5) + offset
            for offset, layout in zip(cumulative_lengths(lengths)[:-1], layouts, strict=True)
        ]
    )


@torch.compile(fullgraph=True, dynamic=True)
def state_attention(query, key, value, mask, scale):
    options = {"FORCE_USE_FLEX_ATTENTION": True}
    if value.is_cuda and torch.cuda.get_device_capability(value.device)[0] == 9:  # noqa: PLR2004 -- Hopper.
        options["USE_TMA"] = True
    value = value.transpose(1, 2).contiguous().transpose(1, 2)
    return flex_attention(  # ty: ignore[no-matching-overload] -- backend-specific options.
        query,
        key,
        value,
        block_mask=mask,
        scale=scale,
        enable_gqa=query.shape[1] != key.shape[1],
        kernel_options=options,
    )


def flex_forward(q, k, v, mask, scale):
    return (
        state_attention(
            q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None], mask, scale
        )
        .squeeze(0)
        .transpose(0, 1)
    )


class StateSplitAttention(FlexAttentionImpl):
    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        """Every request completes in a single forward."""
        del layer, key, value, kv_cache, slot_mapping

    @override
    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        del layer, kv_cache, output_scale, output_block_scale
        batch = attn_metadata
        if batch is None:  # vLLM dummy profiling forward
            return output.zero_()
        n = attn_metadata.num_actual_tokens
        q = query[:n].view(n, self.num_heads, self.head_size)
        k = key[:n].view(n, self.num_kv_heads, self.head_size)
        v = value[:n].view_as(k)
        result = batch.attention(q, k, v, batch.metadata, self.scale)
        output[:n].view_as(q).copy_(result)
        return output


class StateSplitMetadataBuilder(FlexAttentionMetadataBuilder):
    # The per-forward mask changes. Only the surrounding backbone can replay a graph.
    _cudagraph_support = AttentionCGSupport.NEVER


class StateSplitBackend(FlexAttentionBackend):
    """Reuse the Flex backend interface. StateSplitAttention calls the selected kernel."""

    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_builder_cls():
        return StateSplitMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return StateSplitAttention


def fa4_batch(layouts, lengths, device):
    from .fa4 import attend  # noqa: PLC0415 -- optional GPU kernel.

    bounds = batch_bounds(layouts, lengths)
    counts = (np.asarray(lengths) + BLOCK_SIZE - 1) // BLOCK_SIZE
    blocks = [
        np.concatenate([np.frombuffer(layout["tiles"][i], np.int32) for layout in layouts])[None]
        for i in range(4)
    ]
    blocks.extend([cumulative_lengths(counts), cumulative_lengths(counts**2)])
    metadata = {
        "cu": torch.from_numpy(cumulative_lengths(lengths)).to(device),
        "maximum": max(lengths),
        "sparse": [torch.from_numpy(array).to(device) for array in blocks],
        "boundaries": [torch.from_numpy(col.copy()).to(device) for col in bounds.T],
    }
    return metadata, attend


def fa3_batch(layouts, lengths, device):
    from .fa3 import attend  # noqa: PLC0415 -- optional GPU kernel.

    def tensor(array):
        return torch.from_numpy(array).to(device)

    def cumulative(parts):
        return cumulative_lengths(np.concatenate([np.diff(part) for part in parts]))

    messages = cumulative([np.frombuffer(layout["messages"], np.int32) for layout in layouts])
    metadata = {"messages": tensor(messages), "max_message": int(np.diff(messages).max())}
    offsets = cumulative_lengths(lengths)[:-1]
    for name in ("state", "query"):
        groups = [[np.frombuffer(col, np.int32) for col in layout[name]] for layout in layouts]
        queries, query_lengths, keys, key_lengths, mappings = zip(*groups, strict=True)
        cq, ck = cumulative(query_lengths), cumulative(key_lengths)
        query_offsets = cumulative_lengths([len(q) for q in queries])[:-1]
        metadata[name] = {
            "qi": tensor(
                np.concatenate(
                    [q.astype(np.int64) + off for q, off in zip(queries, offsets, strict=True)]
                )
            ),
            "ki": tensor(
                np.concatenate(
                    [k.astype(np.int64) + off for k, off in zip(keys, offsets, strict=True)]
                )
            ),
            "cq": tensor(cq),
            "ck": tensor(ck),
            "maxq": int(np.diff(cq).max(initial=0)),
            "maxk": int(np.diff(ck).max(initial=0)),
            "map": tensor(
                np.concatenate(
                    [
                        np.where(m >= 0, m + off, -1)
                        for m, off in zip(mappings, query_offsets, strict=True)
                    ]
                )
            ),
        }
    return metadata, attend


BATCH_LAYOUTS = {"fa3": fa3_batch, "flex": flex_batch, "fa4": fa4_batch}

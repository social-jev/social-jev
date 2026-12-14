"""Prepare and execute attention for scheduled state-split requests."""

from typing import override

import numpy as np
import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from vllm.v1.attention.backend import AttentionCGSupport  # ty: ignore[unresolved-import]
from vllm.v1.attention.backends.flex_attention import (  # ty: ignore[unresolved-import]
    FlexAttentionBackend,
    FlexAttentionImpl,
    FlexAttentionMetadataBuilder,
)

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


def build_flex_batch_attention_layout(layouts, lengths, device):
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
        n = attn_metadata.num_tokens
        q = query[:n].view(n, self.num_heads, self.head_size)
        k = key[:n].view(n, self.num_kv_heads, self.head_size)
        v = value[:n].view_as(k)
        result = batch.attention(q, k, v, batch.attention_layout, self.scale)
        output[:n].view_as(q).copy_(result)
        return output


class StateSplitMetadataBuilder(FlexAttentionMetadataBuilder):
    # Even batches of identical length can require different attention
    # masks and lookup table sizes. Our attention implementation cannot
    # safely replay a CUDA graph across these batches.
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


def build_fa4_batch_attention_layout(layouts, lengths, device):
    from .kernels.flash_attention_4 import attend  # noqa: PLC0415 -- optional GPU kernel.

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


def build_fa3_batch_attention_layout(layouts, lengths, device):
    from .kernels.flash_attention_3 import attend  # noqa: PLC0415 -- optional GPU kernel.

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


BATCH_ATTENTION_LAYOUTS = {
    "fa3": build_fa3_batch_attention_layout,
    "flex": build_flex_batch_attention_layout,
    "fa4": build_fa4_batch_attention_layout,
}

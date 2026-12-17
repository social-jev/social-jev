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
    """Build the FlexAttention mask for a batch of state-split prompts.

    Skip blocks that no token can attend to. Compute fully visible blocks
    directly. For the remaining blocks, check individual token pairs so
    each option sees only its state, its query and its own tokens so far.
    """
    length = len(bounds)
    query_block_starts = np.arange(0, length, BLOCK_SIZE)

    def visible_spans(tokens):
        """Return the state, query and message ranges, each capped at the current token."""
        rows = bounds[tokens]
        starts = rows[:, ::2]
        ends = np.minimum(np.column_stack((rows[:, 1::2], tokens + 1)), tokens[:, None] + 1)
        return starts.T, ends.T

    # The start and end of each range only move forward as we append messages
    # and prompts. The first and last tokens give us the extremes of each block.
    earliest_start, shared_end = visible_spans(query_block_starts)
    shared_start, latest_end = visible_spans(
        np.minimum(query_block_starts + BLOCK_SIZE, length) - 1
    )
    key_block_starts = query_block_starts[None, None, :]
    potentially_visible_blocks = (
        (key_block_starts + BLOCK_SIZE > earliest_start[:, :, None])
        & (key_block_starts < latest_end[:, :, None])
    ).any(0)
    fully_visible_blocks = (
        (key_block_starts >= shared_start[:, :, None])
        & (key_block_starts + BLOCK_SIZE <= shared_end[:, :, None])
    ).any(0)

    def block_counts_and_indices(selected):
        """List the selected key blocks for each query block and count them before padding."""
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

    def can_attend(_batch, _head, query, key):
        state_start, state_end, query_start, query_end, message_start = visibility[query].unbind(-1)
        return (key <= query) & (
            ((key >= state_start) & (key < state_end))
            | ((key >= query_start) & (key < query_end))
            | (key >= message_start)
        )

    partially_visible_blocks = potentially_visible_blocks & ~fully_visible_blocks
    return BlockMask.from_kv_blocks(
        *block_counts_and_indices(partially_visible_blocks),
        *block_counts_and_indices(fully_visible_blocks),
        BLOCK_SIZE=BLOCK_SIZE,
        mask_mod=can_attend,
        seq_lengths=(length, length),
        # The reverse lookup is only needed for gradient computation.
        compute_q_blocks=False,
    )


def cumulative_lengths(lengths):
    """Convert lengths to offsets, e.g. [3, 5, 2] becomes [0, 3, 8, 10]."""
    return np.asarray([0, *np.cumsum(lengths)], dtype=np.int32)


def build_flex_batch_attention_layout(layouts, lengths, device):
    bounds = batch_bounds(layouts, lengths)
    return flex_mask(bounds, device), flex_forward


def batch_bounds(layouts, lengths):
    """Express each prompt's attention boundaries relative to the batch.

    Each prompt numbers its tokens from zero. Add the prompt's starting
    offset so its boundaries match the token order scheduled by vLLM.
    """
    return np.concatenate(
        [
            np.frombuffer(layout["bounds"], np.int32).reshape(-1, 5) + offset
            for offset, layout in zip(cumulative_lengths(lengths)[:-1], layouts, strict=True)
        ]
    )


@torch.compile(fullgraph=True, dynamic=True)
def state_attention(query, key, value, mask, scale):
    # PyTorch may choose its decoding kernel when the batch has fewer than 128 tokens.
    # We tested batches of 48 to 127 tokens on H100 with PyTorch 2.14 and CUDA graphs
    # disabled. Decoding took 2 to 3 times as long as regular FlexAttention.
    options = {
        "FORCE_USE_FLEX_ATTENTION": True,
        "USE_TMA": True,
    }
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

    query_size, key_size = layouts[0]["block_shape"]
    lengths = np.asarray(lengths)
    query_counts = (lengths + query_size - 1) // query_size
    key_counts = (lengths + key_size - 1) // key_size
    bounds = np.frombuffer(b"".join(layout["bounds"] for layout in layouts), np.int32).reshape(
        -1, 4
    )
    blocks = [
        np.concatenate([np.frombuffer(layout["tiles"][i], np.int32) for layout in layouts])[None]
        for i in range(4)
    ]
    blocks.extend([cumulative_lengths(query_counts), cumulative_lengths(query_counts * key_counts)])
    metadata = {
        "cu_seqlens": torch.from_numpy(cumulative_lengths(lengths)).to(device),
        "max_seqlen": int(max(lengths)),
        "block_shape": (query_size, key_size),
        "block_tables": [torch.from_numpy(array).to(device) for array in blocks],
        "boundaries": torch.from_numpy(bounds.T.copy()).to(device).unbind(0),
    }
    return metadata, attend


def build_fa3_batch_attention_layout(layouts, lengths, device):
    from .kernels.flash_attention_3 import attend  # noqa: PLC0415 -- optional GPU kernel.

    def tensor(array):
        return torch.from_numpy(array).to(device)

    def cumulative(parts):
        return cumulative_lengths(np.concatenate([np.diff(part) for part in parts]))

    message_cu_seqlens = cumulative(
        [np.frombuffer(layout["message_cu_seqlens"], np.int32) for layout in layouts]
    )
    metadata = {
        "message_cu_seqlens": tensor(message_cu_seqlens),
        "max_message_seqlen": int(np.diff(message_cu_seqlens).max()),
    }
    offsets = cumulative_lengths(lengths)[:-1]
    for name in ("state", "query"):
        groups = [[np.frombuffer(col, np.int32) for col in layout[name]] for layout in layouts]
        key_indices = None
        if name == "state":
            queries, query_lengths, key_lengths, mappings = zip(*groups, strict=True)
        else:
            queries, query_lengths, keys, key_lengths, mappings = zip(*groups, strict=True)
            key_indices = tensor(
                np.concatenate(
                    [k.astype(np.int64) + off for k, off in zip(keys, offsets, strict=True)]
                )
            )
        cu_seqlens_q, cu_seqlens_k = cumulative(query_lengths), cumulative(key_lengths)
        query_offsets = cumulative_lengths([len(q) for q in queries])[:-1]
        metadata[name] = {
            "query_indices": tensor(
                np.concatenate(
                    [q.astype(np.int64) + off for q, off in zip(queries, offsets, strict=True)]
                )
            ),
            "key_indices": key_indices,
            "cu_seqlens_q": tensor(cu_seqlens_q),
            "cu_seqlens_k": tensor(cu_seqlens_k),
            "max_seqlen_q": int(np.diff(cu_seqlens_q).max(initial=0)),
            "max_seqlen_k": int(np.diff(cu_seqlens_k).max(initial=0)),
            "output_indices": tensor(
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

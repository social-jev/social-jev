"""Prepare and execute attention for scheduled state-split requests."""

from functools import cache
from typing import override

import numpy as np
import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.flex_attention import (
    FlexAttentionBackend,
    FlexAttentionImpl,
    FlexAttentionMetadataBuilder,
)

# --- FlexAttention settings and masks ----------------------------------------


def flex_attention_settings(architecture):
    # We measured A100, L40S, H100 and B200. Devices with the same compute
    # capability, such as H200 and RTX 4090, share these settings but were not tested.
    """Choose FlexAttention block sizes and kernel settings for this GPU architecture."""
    if architecture == (9, 0):
        return (64, 64), {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 2, "num_warps": 4}
    if architecture == (10, 0):
        return (64, 64), {}
    if architecture in {(8, 0), (8, 9)}:
        return (128, 64), {}
    return (128, 128), {}


@cache
def flex_settings_for_device(device):
    """Cache the block shape and compiled attention function for one device."""
    architecture = (
        torch.cuda.get_device_capability(device) if torch.device(device).type == "cuda" else None
    )
    block_shape, options = flex_attention_settings(architecture)
    # PyTorch may choose its decoding kernel when the batch has fewer than 128 tokens.
    # We tested batches of 48 to 127 tokens on H100 with PyTorch 2.14 and CUDA graphs
    # disabled. Decoding took 2 to 3 times as long as regular FlexAttention.
    options = {
        "FORCE_USE_FLEX_ATTENTION": True,
        "USE_TMA": True,
        **options,
    }

    @torch.compile(fullgraph=True, dynamic=True)
    def flex_forward(q, k, v, mask, scale):
        query = q.transpose(0, 1)[None]
        key = k.transpose(0, 1)[None]
        value = v.contiguous().transpose(0, 1)[None]
        result = flex_attention(  # ty: ignore[no-matching-overload] -- backend-specific options.
            query,
            key,
            value,
            block_mask=mask,
            scale=scale,
            enable_gqa=query.shape[1] != key.shape[1],
            kernel_options=options,
        )
        return result.squeeze(0).transpose(0, 1)

    return block_shape, flex_forward


def flex_mask(bounds, device, block_shape):
    """Build the FlexAttention mask for a batch of state-split prompts.

    Skip blocks that no token can attend to. Compute fully visible blocks
    directly. For the remaining blocks, check individual token pairs so
    each option sees only its state, its query and its own tokens so far.
    """
    length = len(bounds)
    query_size, key_size = block_shape
    query_block_starts = np.arange(0, length, query_size, dtype=np.int32)
    key_count = (length + key_size - 1) // key_size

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
        np.minimum(query_block_starts + query_size, length) - 1
    )

    def block_indices(starts, ends):
        """List blocks in the state, query and message spans without counting overlaps twice."""
        first = starts // key_size
        stop = ends // key_size
        first[1] = np.maximum(first[1], stop[0])
        first[2] = np.maximum(first[2], np.maximum(stop[0], stop[1]))
        widths = np.maximum(stop - first, 0).T
        rows, spans = np.nonzero(widths)
        lengths = widths[rows, spans]
        # Each span starts at its own key block. Subtracting the preceding
        # lengths restarts the count at zero for each span.
        offsets = lengths.cumsum() - lengths
        columns = np.arange(lengths.sum()) - np.repeat(offsets - first[spans, rows], lengths)
        return np.repeat(rows, lengths), columns

    # Rounding outwards includes blocks that contain even one visible key.
    # Rounding inwards leaves only blocks that every token can see in full.
    partial = np.zeros((len(query_block_starts), key_count), dtype=bool)
    partial[block_indices(earliest_start, latest_end + key_size - 1)] = True
    full = block_indices(shared_start + key_size - 1, shared_end)
    partial[full] = False

    def block_counts_and_indices(rows, columns):
        """Pack each row's key block indices into the first slots of its table."""
        counts = np.bincount(rows, minlength=len(query_block_starts)).astype(np.int32)
        table = np.zeros(partial.shape, dtype=np.int32)
        slots = np.arange(len(rows)) - np.repeat(counts.cumsum() - counts, counts)
        table[rows, slots] = columns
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

    return BlockMask.from_kv_blocks(
        *block_counts_and_indices(*np.nonzero(partial)),
        *block_counts_and_indices(*full),
        BLOCK_SIZE=block_shape,
        mask_mod=can_attend,
        seq_lengths=(length, length),
        # The reverse lookup is only needed for gradient computation.
        compute_q_blocks=False,
    )


# --- Batch token offsets -----------------------------------------------------


def cumulative_lengths(lengths):
    """Convert lengths to offsets, e.g. [3, 5, 2] becomes [0, 3, 8, 10]."""
    return np.asarray([0, *np.cumsum(lengths)], dtype=np.int32)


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


# --- State splitting in vLLM -------------------------------------------------


class StateSplitAttention(FlexAttentionImpl):
    """The vLLM attention layer that keeps each option independent within a document."""

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        """Skip caching because the complete prompt is scored in one forward pass."""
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
        """Apply the batch's attention kernel to real tokens and ignore padding."""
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
    """A vLLM metadata builder for batches whose attention masks can change at fixed lengths."""

    _cudagraph_support = AttentionCGSupport.NEVER


class StateSplitBackend(FlexAttentionBackend):
    """The vLLM backend for scoring all questions about a document in one prompt."""

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        """Report that changing the batch can change numerical results."""
        return False

    @staticmethod
    def get_name():
        """Return the backend name used in vLLM settings."""
        return "CUSTOM"

    @staticmethod
    def get_builder_cls():
        """Select the metadata builder that disables CUDA graph replay."""
        return StateSplitMetadataBuilder

    @staticmethod
    def get_impl_cls():
        """Select the attention layer for complete document prompts."""
        return StateSplitAttention


# --- Batch layouts by attention backend --------------------------------------


def build_flex_batch_attention_layout(layouts, lengths, device):
    """Build a shared block mask and select the compiled FlexAttention function."""
    bounds = batch_bounds(layouts, lengths)
    block_shape, forward = flex_settings_for_device(device)
    return flex_mask(bounds, device, block_shape), forward


def build_fa4_batch_attention_layout(layouts, lengths, device):
    """Combine per-document block tables and token offsets for one FA4 call."""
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
    """Map message, document and question spans to the rows of the FA3 batch."""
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

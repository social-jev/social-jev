"""Packed visibility masks and logical token positions."""

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn.attention.flex_attention import create_block_mask

if TYPE_CHECKING:
    from .data import TrainingBatch


ROLES = ("state", "query", "example", "option")


def message_spans(boundaries, roles):
    """Yield each message's token span and role."""
    start = 0
    for boundary, role in zip(boundaries, roles, strict=True):
        end = boundary + 1
        yield start, end, role
        start = end


def attention_metadata(batch):
    metadata = torch.full((*batch.input_ids.shape, 4), -1, dtype=torch.long)
    for row, (boundaries, roles) in enumerate(
        zip(batch.message_boundaries, batch.roles, strict=True)
    ):
        problem = query = -1
        for message, (start, end, role) in enumerate(message_spans(boundaries, roles)):
            if role == "state":
                problem += 1
                query = -1
            elif role == "query":
                query += 1
            metadata[row, start:end] = torch.tensor([ROLES.index(role), message, problem, query])
    return metadata.to(batch.input_ids.device)


class AttentionMask:
    def __init__(self, batch: "TrainingBatch"):
        metadata = attention_metadata(batch)
        batch_size, length = batch.input_ids.shape

        def allowed(b, _h, q, k):
            qr, qm, qp, qq = metadata[b, q.clamp(max=length - 1)].unbind()
            kr, km, kp, kq = metadata[b, k.clamp(max=length - 1)].unbind()
            valid = (q < length) & (k < length) & (qr >= 0) & (kr >= 0)
            same_message = qm == km
            within = same_message & (k <= q)
            scope = (qp == kp) & ((kr == 0) | ((qr != 0) & (qq == kq)))
            # role order encodes state → query → example → option visibility
            between = ~same_message & scope & (kr < qr)
            padding_self = (q < length) & (k < length) & (qr < 0) & (q == k)
            return (valid & (within | between)) | padding_self

        self.value = create_block_mask(
            allowed, batch_size, None, length, length, device=batch.input_ids.device
        )


def visibility_bounds(boundaries, roles):
    """Describe the state, query and own-message spans visible to each token."""
    bounds = np.empty((boundaries[-1] + 1, 5), dtype=np.int32)
    state_end = query_start = query_end = 0
    for start, end, role in message_spans(boundaries, roles):
        if role == "state":
            state_end = end
        elif role == "query":
            query_start, query_end = start, end
        bounds[start:end] = (0, state_end, query_start, query_end, start)
    return bounds


def flex_attention_layout(boundaries, roles):
    return {"bounds": visibility_bounds(boundaries, roles).tobytes()}


def fa3_attention_layout(boundaries, roles):  # noqa: C901 -- index disjoint state and query spans.
    """Index the three disjoint attention calculations: own message, state and query."""
    layout = {}
    groups = {"state": [], "query": []}
    query_start = query_end = 0
    for start, end, role in message_spans(boundaries, roles):
        if role == "query":
            if query_end and query_end < start:
                groups["query"].append((query_end, start, query_start, query_end))
            query_start, query_end = start, end
    length = boundaries[-1] + 1
    state_end = boundaries[0] + 1
    if query_end and query_end < length:
        groups["query"].append((query_end, length, query_start, query_end))
    if state_end < length:
        groups["state"].append((state_end, length, 0, state_end))
    layout["message_cu_seqlens"] = np.asarray(
        [0, *(end + 1 for end in boundaries)], np.int32
    ).tobytes()
    for name, regions in groups.items():
        indices = []
        for col in (0, 2):
            segments = [np.arange(r[col], r[col + 1], dtype=np.int32) for r in regions]
            indices.append(np.concatenate(segments) if segments else np.empty(0, np.int32))
            indices.append(np.asarray([0, *np.cumsum([len(seg) for seg in segments])], np.int32))
        mapping = np.full(length, -1, np.int32)
        mapping[indices[0]] = np.arange(len(indices[0]), dtype=np.int32)
        layout[name] = [array.tobytes() for array in (*indices, mapping)]
    return layout


def fa4_attention_layout(boundaries, roles):
    """Classify 128-token FA4 blocks as full, partial or invisible on CPU."""
    layout = {}
    bounds = visibility_bounds(boundaries, roles)
    layout["bounds"] = bounds.tobytes()
    layout["tiles"] = attention_tiles(bounds)
    return layout


def attention_tiles(bounds, block_size=128):
    num_tokens = len(bounds)
    num_blocks = (num_tokens + block_size - 1) // block_size
    key_block_starts = np.arange(num_blocks) * block_size
    key_block_ends = key_block_starts + block_size
    partial_counts, full_counts = np.zeros((2, num_blocks), np.int32)
    partial_ids, full_ids = np.zeros((2, num_blocks, num_blocks), np.int32)
    for row, block_start in enumerate(range(0, num_tokens, block_size)):
        block_end = min(block_start + block_size, num_tokens)
        message_starts = bounds[block_start:block_end, 4]
        segment_starts = np.r_[
            block_start, block_start + 1 + np.flatnonzero(message_starts[1:] != message_starts[:-1])
        ]
        segment_ends = np.r_[segment_starts[1:], block_end]
        state_start, state_end, query_start, query_end, message_start = bounds[segment_starts].T[
            :, :, None
        ]

        def count_overlapping_tokens(a, b):
            return np.maximum(0, np.minimum(key_block_ends, b) - np.maximum(key_block_starts, a))

        visible_prefix_tokens = (message_start != state_start) * count_overlapping_tokens(
            state_start, state_end
        )
        visible_prefix_tokens += (
            (query_start != message_start) & (query_start >= state_end)
        ) * count_overlapping_tokens(query_start, query_end)
        potentially_visible_blocks = (
            visible_prefix_tokens + count_overlapping_tokens(message_start, segment_ends[:, None])
            > 0
        ).any(axis=0)
        fully_visible_blocks = (
            visible_prefix_tokens
            + count_overlapping_tokens(message_start, segment_starts[:, None] + 1)
            == block_size
        ).all(axis=0)
        for mask, counts, indices in (
            (fully_visible_blocks, full_counts, full_ids),
            (potentially_visible_blocks & ~fully_visible_blocks, partial_counts, partial_ids),
        ):
            selected = np.flatnonzero(mask)
            counts[row] = len(selected)
            indices[row, : len(selected)] = selected
    return [a.tobytes() for a in (partial_counts, partial_ids, full_counts, full_ids)]


ATTENTION_LAYOUTS = {
    "fa3": fa3_attention_layout,
    "flex": flex_attention_layout,
    "fa4": fa4_attention_layout,
}


class AttentionLayout:
    """Visibility data for one prompt in the chosen backend's representation."""

    def __init__(self, sample, backend):
        self.visibility = ATTENTION_LAYOUTS[backend](sample.message_boundaries, sample.roles)

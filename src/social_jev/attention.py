"""Token visibility within packed training rows and multi-question inference prompts."""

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


# --- Attention masks for packed training batches -----------------------------


def attention_metadata(batch):
    """Record the role, message, document and question of each token in a packed row."""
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
    """The attention mask that isolates documents and answer options in packed training rows.

    An option can attend to its document, its question and its own tokens so
    far. It cannot see competing options or questions from another document.
    """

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


# --- Attention layouts for individual prompts --------------------------------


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
    """Serialize the token ranges needed to build a FlexAttention mask."""
    return {"bounds": visibility_bounds(boundaries, roles).tobytes()}


def fa3_attention_layout(boundaries, roles):
    """Index the separate FA3 passes over each message, its document and its question."""
    layout = {}
    query_regions = []
    query_start = query_end = 0
    for start, end, role in message_spans(boundaries, roles):
        if role == "query":
            if query_end and query_end < start:
                query_regions.append((query_end, start, query_start, query_end))
            query_start, query_end = start, end
    length = boundaries[-1] + 1
    state_end = boundaries[0] + 1
    if query_end and query_end < length:
        query_regions.append((query_end, length, query_start, query_end))
    # The state occupies the first part of the original key and value tensors.
    # The remaining keys stay in place with zero queries assigned to them.
    suffix = np.arange(state_end, length, dtype=np.int32)
    state_rows = np.full(length, -1, np.int32)
    state_rows[state_end:] = np.arange(len(suffix), dtype=np.int32)
    layout["state"] = [
        suffix.tobytes(),
        np.asarray([0, len(suffix), len(suffix)], np.int32).tobytes(),
        np.asarray([0, state_end, length], np.int32).tobytes(),
        state_rows.tobytes(),
    ]
    layout["message_cu_seqlens"] = np.asarray(
        [0, *(end + 1 for end in boundaries)], np.int32
    ).tobytes()
    indices = []
    for col in (0, 2):
        segments = [np.arange(r[col], r[col + 1], dtype=np.int32) for r in query_regions]
        indices.append(np.concatenate(segments) if segments else np.empty(0, np.int32))
        indices.append(np.asarray([0, *np.cumsum([len(seg) for seg in segments])], np.int32))
    mapping = np.full(length, -1, np.int32)
    mapping[indices[0]] = np.arange(len(indices[0]), dtype=np.int32)
    layout["query"] = [array.tobytes() for array in (*indices, mapping)]
    return layout


FA4_KEY_BLOCK_SIZE = 128


def fa4_block_shape(architecture):
    # We tested H100 and B200. B300 and Thor follow the same two-stage
    # query block rule as B200 in the FlashAttention bundled with vLLM 0.33.
    """Select the query and key tile sizes for the GPU architecture."""
    return (256 if architecture[0] in (10, 11) else 128, FA4_KEY_BLOCK_SIZE)


def fa4_attention_layout(boundaries, roles):
    """Store visible token ranges and tile indices for one FA4 prompt."""
    bounds = visibility_bounds(boundaries, roles)
    block_shape = fa4_block_shape(torch.cuda.get_device_capability())
    # FA4 numbers keys from zero within each state. Only the other four
    # boundaries are needed to decide which keys each token can see.
    return {
        "bounds": bounds[:, 1:].tobytes(),
        "block_shape": block_shape,
        "tiles": attention_tiles(bounds, block_shape),
    }


def attention_tiles(bounds, block_shape):
    """Classify key blocks for every row of FA4 blocks in one state."""
    query_size, key_size = block_shape
    query_starts = np.arange(0, len(bounds), query_size)
    key_starts = np.arange(0, len(bounds), key_size)

    # Each segment belongs to one message and one row of blocks. Within
    # a segment, each successive token can see one more key.
    new_segment = np.empty(len(bounds), dtype=bool)
    new_segment[1:] = bounds[1:, 4] != bounds[:-1, 4]
    new_segment[::query_size] = True
    first = np.flatnonzero(new_segment)
    ends = np.r_[first[1:], len(bounds)]
    first_segments = np.searchsorted(first, query_starts)
    state_start, state_end, query_start, query_end, message_start = bounds[first].T[:, :, None]

    def overlap(start, end):
        """Count keys inside both a visible span and each key block."""
        return np.maximum(0, np.minimum(key_starts + key_size, end) - np.maximum(key_starts, start))

    shared = overlap(state_start, np.minimum(state_end, message_start))
    shared += overlap(query_start, np.minimum(query_end, message_start))
    # The last token determines whether any key is visible. A block can
    # bypass the mask only if the first token of every segment sees every key.
    visible = np.logical_or.reduceat(
        shared + overlap(message_start, ends[:, None]) > 0, first_segments, axis=0
    )
    fully_visible = np.logical_and.reduceat(
        shared + overlap(message_start, first[:, None] + 1) == key_size, first_segments, axis=0
    )

    def block_table(selected):
        counts = selected.sum(axis=1, dtype=np.int32)
        indices = np.zeros(selected.shape, np.int32)
        indices[np.arange(len(key_starts)) < counts[:, None]] = np.nonzero(selected)[1]
        return counts.tobytes(), indices.tobytes()

    return [*block_table(visible & ~fully_visible), *block_table(fully_visible)]


ATTENTION_LAYOUTS = {
    "fa3": fa3_attention_layout,
    "flex": flex_attention_layout,
    "fa4": fa4_attention_layout,
}


class AttentionLayout:
    """The visible token ranges for one prompt, encoded for the selected attention kernel."""

    def __init__(self, sample, backend):
        self.visibility = ATTENTION_LAYOUTS[backend](sample.message_boundaries, sample.roles)

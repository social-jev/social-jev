# Triton is an optional dependency. When it is absent, ty cannot
# resolve its imports. When it is installed, ty incorrectly reports
# errors in the kernel launch instead. Consequently, some of the
# ignore comments below are always unused.
# ty: ignore[unused-ignore-comment]

"""FlashAttention 3 over separate document, question and option spans."""

import triton  # ty: ignore[unresolved-import]
import triton.language as tl  # ty: ignore[unresolved-import]
from vllm.v1.attention.backends.fa_utils import (
    flash_attn_varlen_func,
)


@triton.jit
def merge_kernel(  # noqa: PLR0913, PLR0917 -- Triton kernel tensor inputs and strides.
    message_output,
    # LSE means log-sum-exp. It records the log of the softmax denominator for each token and head.
    message_lse_ptr,
    state_output,
    state_lse_ptr,
    query_output,
    query_lse_ptr,
    state_output_indices,
    query_output_indices,
    output,
    update_indices,
    num_updates,
    head_dim: tl.constexpr,
    message_stride,
    state_stride,
    query_stride,
    output_stride,
    message_lse_stride,
    state_lse_stride,
    query_lse_stride,
    block_size: tl.constexpr,
):
    """Combine partial attention outputs using their softmax normalization factors."""
    update = tl.program_id(0) * 16 + tl.arange(0, 16)
    row = tl.load(update_indices + update, update < num_updates, other=-1)
    head = tl.program_id(1)
    d = tl.arange(0, block_size)
    state_idx = tl.load(state_output_indices + row, row >= 0, other=-1)
    query_idx = tl.load(query_output_indices + row, row >= 0, other=-1)
    message_lse = tl.load(
        message_lse_ptr + head * message_lse_stride[0] + row * message_lse_stride[1],
        row >= 0,
        other=0,
    )
    state_lse = tl.load(
        state_lse_ptr + head * state_lse_stride[0] + state_idx * state_lse_stride[1],
        (row >= 0) & (state_idx >= 0),
        other=-float("inf"),
    )
    query_lse = tl.load(
        query_lse_ptr + head * query_lse_stride[0] + query_idx * query_lse_stride[1],
        (row >= 0) & (query_idx >= 0),
        other=-float("inf"),
    )
    # FA3 normalizes attention separately within each group of tokens.
    # These weights combine the groups as if FA3 had normalized attention
    # over all visible tokens together.
    max_lse = tl.maximum(message_lse, tl.maximum(state_lse, query_lse))
    message_weight = tl.exp(message_lse - max_lse)
    state_weight = tl.exp(state_lse - max_lse)
    query_weight = tl.exp(query_lse - max_lse)
    message_values = tl.load(
        message_output
        + row[:, None] * message_stride[0]
        + head * message_stride[1]
        + d[None, :] * message_stride[2],
        (row[:, None] >= 0) & (d[None, :] < head_dim),
        other=0,
    ).to(tl.float32)
    state_values = tl.load(
        state_output
        + state_idx[:, None] * state_stride[0]
        + head * state_stride[1]
        + d[None, :] * state_stride[2],
        (row[:, None] >= 0) & (state_idx[:, None] >= 0) & (d[None, :] < head_dim),
        other=0,
    ).to(tl.float32)
    query_values = tl.load(
        query_output
        + query_idx[:, None] * query_stride[0]
        + head * query_stride[1]
        + d[None, :] * query_stride[2],
        (row[:, None] >= 0) & (query_idx[:, None] >= 0) & (d[None, :] < head_dim),
        other=0,
    ).to(tl.float32)
    result = (
        message_values * message_weight[:, None]
        + state_values * state_weight[:, None]
        + query_values * query_weight[:, None]
    ) / (message_weight + state_weight + query_weight)[:, None]
    tl.store(
        output
        + row[:, None] * output_stride[0]
        + head * output_stride[1]
        + d[None, :] * output_stride[2],
        result,
        (row[:, None] >= 0) & (d[None, :] < head_dim),
    )


def attend(q, k, v, metadata, scale=None):
    """Compute attention over each visible span and merge the results per token."""

    def flash(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal):  # noqa: PLR0913, PLR0917
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            causal=causal,
            softmax_scale=scale,
            return_softmax_lse=True,
            fa_version=3,
        )

    message_output, message_lse = flash(
        q,
        k,
        v,
        metadata["message_cu_seqlens"],
        metadata["message_cu_seqlens"],
        metadata["max_message_seqlen"],
        metadata["max_message_seqlen"],
        True,
    )
    if not metadata["state"]["max_seqlen_q"]:
        return message_output
    outputs = []
    for name in ("state", "query"):
        group = metadata[name]
        keys = group["key_indices"]
        outputs.append(
            flash(
                q.index_select(0, group["query_indices"]),
                k if keys is None else k.index_select(0, keys),
                v if keys is None else v.index_select(0, keys),
                group["cu_seqlens_q"],
                group["cu_seqlens_k"],
                group["max_seqlen_q"],
                group["max_seqlen_k"],
                False,
            )
        )
    (state_output, state_lse), (query_output, query_lse) = outputs
    # State tokens already have their final outputs. Only query and option
    # rows need to combine attention from more than one group.
    out = message_output
    update_indices = metadata["state"]["query_indices"]
    num_updates = update_indices.numel()
    _, h, d = q.shape
    # With Triton 3.8, ty misreads the signatures of cdiv and next_power_of_2.
    # It also checks num_warps against the kernel parameters, although Triton
    # consumes that option when it launches the kernel.
    merge_kernel[(triton.cdiv(num_updates, 16), h)](  # ty: ignore[invalid-argument-type]
        message_output,
        message_lse,
        state_output,
        state_lse,
        query_output,
        query_lse,
        metadata["state"]["output_indices"],
        metadata["query"]["output_indices"],
        out,
        update_indices,
        num_updates,
        d,
        message_output.stride(),
        state_output.stride(),
        query_output.stride(),
        out.stride(),
        message_lse.stride(),
        state_lse.stride(),
        query_lse.stride(),
        triton.next_power_of_2(d),  # ty: ignore[invalid-argument-type]
        num_warps=4,  # ty: ignore[unknown-argument]
    )
    return out

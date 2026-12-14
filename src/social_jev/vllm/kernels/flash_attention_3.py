# Without Triton, only the import ignores apply. With Triton installed, only
# the launch ignores are needed for Triton itself.
# ty: ignore[unused-ignore-comment]

"""Disjoint ancestor/self attention using installed FA3, without repeated ancestor KV."""

import torch
import triton  # ty: ignore[unresolved-import]
import triton.language as tl  # ty: ignore[unresolved-import]
from vllm.v1.attention.backends.fa_utils import (  # ty: ignore[unresolved-import]
    flash_attn_varlen_func,
)


@triton.jit
def merge_kernel(  # noqa: PLR0913, PLR0917 -- Triton kernel tensor inputs and strides.
    own,
    own_lse,
    state,
    state_lse,
    query,
    query_lse,
    state_map,
    query_map,
    output,
    num_tokens,
    head_dim: tl.constexpr,
    own_stride,
    state_stride,
    query_stride,
    output_stride,
    own_lse_stride,
    state_lse_stride,
    query_lse_stride,
    block_size: tl.constexpr,
):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    head = tl.program_id(1)
    d = tl.arange(0, block_size)
    si = tl.load(state_map + row, row < num_tokens, other=-1)
    qi = tl.load(query_map + row, row < num_tokens, other=-1)
    a = tl.load(
        own_lse + head * own_lse_stride[0] + row * own_lse_stride[1], row < num_tokens, other=0
    )
    b = tl.load(
        state_lse + head * state_lse_stride[0] + si * state_lse_stride[1],
        (row < num_tokens) & (si >= 0),
        other=-float("inf"),
    )
    c = tl.load(
        query_lse + head * query_lse_stride[0] + qi * query_lse_stride[1],
        (row < num_tokens) & (qi >= 0),
        other=-float("inf"),
    )
    maximum = tl.maximum(a, tl.maximum(b, c))
    wa = tl.exp(a - maximum)
    wb = tl.exp(b - maximum)
    wc = tl.exp(c - maximum)
    av = tl.load(
        own + row[:, None] * own_stride[0] + head * own_stride[1] + d[None, :] * own_stride[2],
        (row[:, None] < num_tokens) & (d[None, :] < head_dim),
        other=0,
    ).to(tl.float32)
    bv = tl.load(
        state
        + si[:, None] * state_stride[0]
        + head * state_stride[1]
        + d[None, :] * state_stride[2],
        (row[:, None] < num_tokens) & (si[:, None] >= 0) & (d[None, :] < head_dim),
        other=0,
    ).to(tl.float32)
    cv = tl.load(
        query
        + qi[:, None] * query_stride[0]
        + head * query_stride[1]
        + d[None, :] * query_stride[2],
        (row[:, None] < num_tokens) & (qi[:, None] >= 0) & (d[None, :] < head_dim),
        other=0,
    ).to(tl.float32)
    result = (av * wa[:, None] + bv * wb[:, None] + cv * wc[:, None]) / (wa + wb + wc)[:, None]
    tl.store(
        output
        + row[:, None] * output_stride[0]
        + head * output_stride[1]
        + d[None, :] * output_stride[2],
        result,
        (row[:, None] < num_tokens) & (d[None, :] < head_dim),
    )


def attend(q, k, v, meta, scale=None):
    def flash(q, k, v, cq, ck, mq, mk, causal):  # noqa: PLR0913, PLR0917
        return flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cq,
            cu_seqlens_k=ck,
            max_seqlen_q=mq,
            max_seqlen_k=mk,
            causal=causal,
            softmax_scale=scale,
            return_softmax_lse=True,
            fa_version=3,
        )

    own, la = flash(
        q, k, v, meta["messages"], meta["messages"], meta["max_message"], meta["max_message"], True
    )
    if not meta["state"]["maxq"]:
        return own
    outputs = []
    for name in ("state", "query"):
        g = meta[name]
        outputs.append(
            flash(
                q.index_select(0, g["qi"]),
                k.index_select(0, g["ki"]),
                v.index_select(0, g["ki"]),
                g["cq"],
                g["ck"],
                g["maxq"],
                g["maxk"],
                False,
            )
        )
    (state, lb), (query, lc) = outputs
    out = torch.empty_like(q)
    n, h, d = q.shape
    # With Triton 3.8, ty misreads the signatures of cdiv and next_power_of_2.
    # It also checks num_warps against the kernel parameters, although Triton
    # consumes that option when it launches the kernel.
    merge_kernel[(triton.cdiv(n, 16), h)](  # ty: ignore[invalid-argument-type]
        own,
        la,
        state,
        lb,
        query,
        lc,
        meta["state"]["map"],
        meta["query"]["map"],
        out,
        n,
        d,
        own.stride(),
        state.stride(),
        query.stride(),
        out.stride(),
        la.stride(),
        lb.stride(),
        lc.stride(),
        triton.next_power_of_2(d),  # ty: ignore[invalid-argument-type]
        num_warps=4,  # ty: ignore[unknown-argument]
    )
    return out

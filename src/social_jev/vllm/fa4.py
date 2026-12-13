"""Sparse FlashAttention-4 over independent state and option spans."""

import cutlass  # ty: ignore[unresolved-import]
from cutlass import cute  # ty: ignore[unresolved-import]
from vllm.vllm_flash_attn.cute import flash_attn_varlen_func, utils  # ty: ignore[unresolved-import]
from vllm.vllm_flash_attn.cute.block_sparsity import (  # ty: ignore[unresolved-import]
    BlockSparseTensorsTorch,
)


@cute.jit
def visibility(batch, _head, query, key, _seqlen, aux):
    bi = utils.ssa_to_scalar(batch)
    qi = utils.ssa_to_scalar(query)
    ki = utils.ssa_to_scalar(key)
    start = aux[0][bi]
    end = aux[0][bi + 1]
    row = start + qi
    if row >= end:
        row = end - 1
    column = start + ki
    se = aux[1][row]
    qs = aux[2][row]
    qe = aux[3][row]
    own = aux[4][row]
    allowed = (
        ((column >= aux[5][row]) & (column < se))
        | ((column >= qs) & (column < qe))
        | ((column >= own) & (column <= start + qi))
    )
    allowed = allowed & (column <= start + qi)
    return utils.scalar_to_ssa(allowed, cutlass.Boolean)


def attend(q, k, v, meta, scale=None):
    sparse = BlockSparseTensorsTorch(*meta["sparse"], block_size=(128, 128))
    aux = [meta["cu"]] + [meta["boundaries"][j] for j in [1, 2, 3, 4, 0]]
    result = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=meta["cu"],
        cu_seqlens_k=meta["cu"],
        max_seqlen_q=meta["maximum"],
        max_seqlen_k=meta["maximum"],
        mask_mod=visibility,
        block_sparse_tensors=sparse,
        aux_tensors=aux,
        return_lse=False,
        softmax_scale=scale,
    )
    return result[0] if isinstance(result, tuple) else result

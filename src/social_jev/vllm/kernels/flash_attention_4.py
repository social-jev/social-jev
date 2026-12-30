"""Sparse FlashAttention 4 for documents with several questions and answer options."""

import cutlass  # ty: ignore[unresolved-import]
from cutlass import cute  # ty: ignore[unresolved-import]
from vllm.vllm_flash_attn.cute import flash_attn_varlen_func, utils
from vllm.vllm_flash_attn.cute.block_sparsity import (
    BlockSparseTensorsTorch,
)


@cute.jit
def visibility(batch, _head, query, key, _seqlen, aux):
    """Check whether the key belongs to a visible span at this token position."""
    batch_idx = utils.ssa_to_scalar(batch)
    q_idx = utils.ssa_to_scalar(query)
    k_idx = utils.ssa_to_scalar(key)
    start = aux[0][batch_idx]
    end = aux[0][batch_idx + 1]
    query_position = start + q_idx
    if query_position >= end:
        query_position = end - 1
    state_end = aux[1][query_position]
    query_start = aux[2][query_position]
    query_end = aux[3][query_position]
    message_start = aux[4][query_position]
    allowed = (k_idx <= q_idx) & (
        (k_idx < state_end)
        | ((k_idx >= query_start) & (k_idx < query_end))
        | (k_idx >= message_start)
    )
    return utils.scalar_to_ssa(allowed, cutlass.Boolean)


def attend(q, k, v, metadata, scale=None):
    """Apply the sparse block tables and check token visibility inside partial blocks."""
    sparse = BlockSparseTensorsTorch(*metadata["block_tables"], block_size=metadata["block_shape"])
    aux = [metadata["cu_seqlens"], *metadata["boundaries"]]
    result = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=metadata["cu_seqlens"],
        cu_seqlens_k=metadata["cu_seqlens"],
        max_seqlen_q=metadata["max_seqlen"],
        max_seqlen_k=metadata["max_seqlen"],
        mask_mod=visibility,
        block_sparse_tensors=sparse,
        aux_tensors=aux,
        return_lse=False,
        softmax_scale=scale,
    )
    return result[0] if isinstance(result, tuple) else result

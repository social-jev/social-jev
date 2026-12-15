"""Sparse FlashAttention-4 over independent state and option spans."""

import cutlass  # ty: ignore[unresolved-import]
from cutlass import cute  # ty: ignore[unresolved-import]
from vllm.vllm_flash_attn.cute import flash_attn_varlen_func, utils  # ty: ignore[unresolved-import]
from vllm.vllm_flash_attn.cute.block_sparsity import (  # ty: ignore[unresolved-import]
    BlockSparseTensorsTorch,
)


@cute.jit
def visibility(batch, _head, query, key, _seqlen, aux):
    batch_idx = utils.ssa_to_scalar(batch)
    q_idx = utils.ssa_to_scalar(query)
    k_idx = utils.ssa_to_scalar(key)
    start = aux[0][batch_idx]
    end = aux[0][batch_idx + 1]
    query_position = start + q_idx
    if query_position >= end:
        query_position = end - 1
    key_position = start + k_idx
    state_end = aux[1][query_position]
    query_start = aux[2][query_position]
    query_end = aux[3][query_position]
    message_start = aux[4][query_position]
    allowed = (
        ((key_position >= aux[5][query_position]) & (key_position < state_end))
        | ((key_position >= query_start) & (key_position < query_end))
        | ((key_position >= message_start) & (key_position <= start + q_idx))
    )
    allowed = allowed & (key_position <= start + q_idx)
    return utils.scalar_to_ssa(allowed, cutlass.Boolean)


def attend(q, k, v, metadata, scale=None):
    sparse = BlockSparseTensorsTorch(*metadata["block_tables"], block_size=(128, 128))
    aux = [metadata["cu_seqlens"]] + [metadata["boundaries"][j] for j in [1, 2, 3, 4, 0]]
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

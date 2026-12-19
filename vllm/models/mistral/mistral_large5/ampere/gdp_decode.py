# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gated DeltaProduct decode for SM8x in one kernel.

Without FlashInfer's Cake kernels a decode step lays every token's
Householder updates out as steps of FLA's recurrent kernel: nine small
copies per layer to build the `[1, steps, heads, dim]` inputs, a kernel that
normalizes an all-zero q and stores the state after each of the token's
steps, and two more copies for the output. The kernel here reads q, k and v
in place from the convolution's output, applies the token's updates and
stores the state once. Each update is FLA's
(`fused_recurrent_gated_delta_rule_fwd_kernel`, l2-normalized q and k).
"""

import os

import torch

from vllm.triton_utils import tl, triton

_POINTERS = [
    "qkv",
    "g",
    "beta",
    "o",
    "state",
    "cu_seqlens",
    "state_indices",
    "num_accepted_tokens",
]


def enabled() -> bool:
    """`VLLM_ML5_GDP_DECODE_KERNEL=0` keeps FLA's recurrent kernel."""
    return os.environ.get("VLLM_ML5_GDP_DECODE_KERNEL", "1") != "0"


@triton.jit(do_not_specialize=["num_seqs"], do_not_specialize_on_alignment=_POINTERS)
def _gdp_decode_kernel(
    qkv,
    g,
    beta,
    o,
    state,
    cu_seqlens,
    state_indices,
    num_accepted_tokens,
    scale,
    num_seqs,
    stride_qkv,
    stride_g,
    stride_beta,
    stride_o,
    stride_state,
    stride_indices_seq,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    NH: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    if eos == bos:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    state_offs = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    # Columns of a token's row: q [H, K], k [H, NH, K], v [HV, NH, V].
    q_off = i_h * K + o_k
    k_off = H * K + i_h * NH * K + o_k
    v_off = H * K + H * NH * K + i_hv * NH * V + o_v

    if IS_SPEC_DECODING:
        i_t0 = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
    else:
        i_t0 = 0
    p_indices = state_indices + i_n * stride_indices_seq
    state_idx = tl.load(p_indices + i_t0).to(tl.int64)
    # NULL_BLOCK_ID
    if state_idx <= 0:
        return
    b_h = tl.load(state + state_idx * stride_state + state_offs, mask=mask_h, other=0)
    b_h = b_h.to(tl.float32)

    # One step per Householder update, as FLA runs them: the same operations
    # in the same order (a zero q before a token's last update, a zero log
    # decay after its first), so that the two kernels compile alike.
    for i_s in range(0, (eos - bos) * NH):
        i_t = i_s // NH
        j = i_s % NH
        last = j == NH - 1
        token = bos + i_t
        p_token = qkv + token * stride_qkv
        b_q = tl.load(p_token + q_off, mask=mask_k & last, other=0).to(tl.float32)
        b_k = tl.load(p_token + k_off + j * K, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_token + v_off + j * V, mask=mask_v, other=0).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * scale
        b_g = tl.load(g + token * stride_g + i_hv).to(tl.float32)
        b_h *= tl.exp(tl.where(j == 0, b_g, 0.0))
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_beta = tl.load(beta + token * stride_beta + i_hv * NH + j).to(tl.float32)
        b_v *= b_beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], 1)
        if last:
            # FLA returns the outputs in q's dtype.
            tl.store(
                o + token * stride_o + i_hv * V + o_v,
                b_o.to(qkv.dtype.element_ty).to(o.dtype.element_ty),
                mask=mask_v,
            )
            final_idx = tl.load(p_indices + i_t).to(tl.int64)
            if final_idx > 0:
                tl.store(
                    state + final_idx * stride_state + state_offs,
                    b_h.to(state.dtype.element_ty),
                    mask=mask_h,
                )


def gdp_decode(
    mixed_qkv: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    output: torch.Tensor,
    *,
    num_k_heads: int,
    num_householder: int,
) -> None:
    """`gated_delta_net_decode` on the convolved `[tokens, q | k | v]` rows.

    Args:
        mixed_qkv: [tokens, H * K * (1 + NH) + HV * NH * V] per-token
            q [H, K], k [H, NH, K] and v [HV, NH, V].
        g: [tokens, HV] float32 log decays.
        beta: [tokens, HV, NH] float32 update strengths.
        ssm_state: [slots, HV, V, K] recurrent states, updated in place; the
            slots may be strided.
        state_indices: [sequences, window]: token `t` of a sequence stores its
            state in column `t`.
        query_start_loc: [sequences + 1] token offsets.
        num_accepted_tokens: [sequences]: each sequence starts from column
            `num_accepted_tokens - 1`; None starts from column 0.
        output: [tokens, HV, V], written in place.
        num_k_heads: H, this rank's key heads.
        num_householder: NH, Householder updates per token.

    """
    num_tokens, num_v_heads, head_v_dim = output.shape
    head_k_dim = ssm_state.shape[-1]
    assert ssm_state.shape[1:] == (num_v_heads, head_v_dim, head_k_dim)
    # The states sit in packed cache blocks: slots are strided, a slot is dense.
    assert ssm_state.stride()[1:] == (
        head_v_dim * head_k_dim,
        head_k_dim,
        1,
    )
    assert output.is_contiguous()
    assert mixed_qkv.stride(1) == 1 and g.stride(1) == 1
    assert g.dtype == beta.dtype == torch.float32
    assert beta.shape == (num_tokens, num_v_heads, num_householder)
    assert beta[0].is_contiguous() if num_tokens else True
    assert mixed_qkv.shape[1] == (
        num_k_heads * head_k_dim * (1 + num_householder)
        + num_v_heads * num_householder * head_v_dim
    )
    num_seqs = query_start_loc.shape[0] - 1
    if num_seqs <= 0:
        return
    block_k = triton.next_power_of_2(head_k_dim)
    block_v = min(triton.next_power_of_2(head_v_dim), 32)
    _gdp_decode_kernel[(triton.cdiv(head_v_dim, block_v), num_seqs * num_v_heads)](
        mixed_qkv,
        g,
        beta,
        output,
        ssm_state,
        query_start_loc,
        state_indices,
        num_accepted_tokens,
        head_k_dim**-0.5,
        num_seqs,
        mixed_qkv.stride(0),
        g.stride(0),
        beta.stride(0),
        output.stride(0),
        ssm_state.stride(0),
        state_indices.stride(0),
        H=num_k_heads,
        HV=num_v_heads,
        K=head_k_dim,
        V=head_v_dim,
        NH=num_householder,
        BK=block_k,
        BV=block_v,
        IS_SPEC_DECODING=num_accepted_tokens is not None,
        num_warps=1,
        num_stages=3,
    )

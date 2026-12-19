# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill indexer logits for indexers with few heads (ML5: 4 or 8) on SM8x.

The shared Triton kernel scores one query row per CTA with the heads padded to
16: with 4 heads three quarters of the tensor-core work multiplies zeros, and
every row reads all of its keys again. Here a CTA scores `64 / heads`
consecutive rows, so the `[64, 128] x [128, 128]` dot is full and a key tile
is read once per 16 (8) rows; the keys are decoded from e4m3 in the kernel,
once per tile. A score is the same dot, ReLU, head sum and scale as in
`_fp8_mqa_logits_kernel` (FACTOR_K_SCALE form).
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch

import vllm.v1.attention.ops.mqa_logits_triton as stock
from vllm import envs
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.fp8_sm80 import get_e4m3fn_bf16_lut

_Q_VECTORS_PER_CTA = 64
_BLOCK_N = 128
# Key tiles per CTA: more than one loses on RTX A6000 at every shape measured
# (128 rows x 8k..400k keys: 1.4-1.9x slower at 4 and 8).
_KV_GROUP = 1
MAX_HEADS = 8


# Row windows and workspace slices arrive at any offset: one compilation.
@triton.jit(
    do_not_specialize=["M", "N"],
    do_not_specialize_on_alignment=[
        "q_ptr",
        "k_ptr",
        "k_scale_ptr",
        "weights_ptr",
        "ks_ptr",
        "ke_ptr",
        "logits_ptr",
    ],
)
def _few_heads_mqa_logits_kernel(
    q_ptr,
    k_ptr,
    k_scale_ptr,
    weights_ptr,
    ks_ptr,
    ke_ptr,
    logits_ptr,
    lut_ptr,
    stride_q_m,
    stride_q_h,
    stride_k_n,
    stride_w_m,
    stride_w_h,
    stride_l_m,
    M,
    N,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_GROUP: tl.constexpr,
):
    r0 = tl.program_id(0) * BLOCK_R
    group_start = tl.program_id(1) * (KV_GROUP * BLOCK_N)

    offs_r = r0 + tl.arange(0, BLOCK_R)
    mask_r = offs_r < M
    ks = tl.load(ks_ptr + offs_r, mask=mask_r, other=0)
    ke = tl.load(ke_ptr + offs_r, mask=mask_r, other=0)
    # The CTA's rows cover [lo, hi); a padding row covers nothing.
    lo = tl.min(tl.where(mask_r, ks, 2147483647), axis=0)
    hi = tl.max(ke, axis=0)

    offs_rh = tl.arange(0, BLOCK_R * num_heads)
    row = r0 + offs_rh // num_heads
    head = offs_rh % num_heads
    offs_d = tl.arange(0, head_dim)
    q = tl.load(
        q_ptr
        + row[:, None].to(tl.int64) * stride_q_m
        + head[:, None] * stride_q_h
        + offs_d[None, :],
        mask=(row < M)[:, None],
        other=0,
    )
    q = tl.load(lut_ptr + q.to(tl.int32))
    w = tl.load(
        weights_ptr + row.to(tl.int64) * stride_w_m + head * stride_w_h,
        mask=row < M,
        other=0.0,
    )

    for g in tl.static_range(KV_GROUP):
        n_start = group_start + g * BLOCK_N
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        dst = logits_ptr + offs_r[:, None].to(tl.int64) * stride_l_m + offs_n[None, :]
        dst_mask = mask_r[:, None] & mask_n[None, :]
        if (n_start >= hi) | (n_start + BLOCK_N <= lo):
            tl.store(
                dst,
                tl.full([BLOCK_R, BLOCK_N], float("-inf"), dtype=tl.float32),
                mask=dst_mask,
            )
        else:
            k = tl.load(
                k_ptr + offs_n[:, None].to(tl.int64) * stride_k_n + offs_d[None, :],
                mask=mask_n[:, None],
                other=0,
            )
            k = tl.load(lut_ptr + k.to(tl.int32))
            k_scale = tl.load(k_scale_ptr + offs_n, mask=mask_n, other=0.0)
            s = tl.dot(q, tl.trans(k))
            s = tl.where(s > 0, s, 0.0) * w[:, None]
            out = tl.sum(tl.reshape(s, (BLOCK_R, num_heads, BLOCK_N)), axis=1)
            out = out * k_scale[None, :]
            if num_heads < 16:
                # The shared kernel pads the heads to 16 with +0.0 terms: an
                # all-zero row sum is +0.0 there, never -0.0.
                out = tl.where(out == 0.0, 0.0, out)
            live = (offs_n[None, :] >= ks[:, None]) & (offs_n[None, :] < ke[:, None])
            tl.store(dst, tl.where(live, out, float("-inf")), mask=dst_mask)


def supports(num_heads: int, head_dim: int) -> bool:
    return (
        head_dim == 128
        and num_heads <= MAX_HEADS
        and _Q_VECTORS_PER_CTA % num_heads == 0
        and envs.VLLM_INDEXER_LOGITS_FACTOR_K_SCALE
    )


def fp8_mqa_logits_few_heads(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    kv_group: int = _KV_GROUP,
) -> torch.Tensor:
    """`fp8_mqa_logits_triton` for `[M, H <= 8, 128]` e4m3 queries: `[M, N]`
    fp32 logits, -inf outside each row's `[ks, ke)`."""
    k_fp8, k_scales = kv
    k_scales = k_scales.reshape(-1)
    M, num_heads, head_dim = q.shape
    N = k_fp8.shape[0]
    assert supports(num_heads, head_dim)
    assert q.stride(2) == 1 and k_fp8.stride(1) == 1
    logits = torch.empty((M, N), dtype=torch.float32, device=q.device)
    if M == 0 or N == 0:
        return logits
    block_r = _Q_VECTORS_PER_CTA // num_heads
    # NaN bytes decode to NaN, as the shared kernel's `.to(bfloat16)` does.
    lut = get_e4m3fn_bf16_lut(q.device)
    _few_heads_mqa_logits_kernel[
        (triton.cdiv(M, block_r), triton.cdiv(N, _BLOCK_N * kv_group))
    ](
        q.view(torch.uint8),
        k_fp8.view(torch.uint8),
        k_scales,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        logits,
        lut,
        q.stride(0),
        q.stride(1),
        k_fp8.stride(0),
        weights.stride(0),
        weights.stride(1),
        logits.stride(0),
        M,
        N,
        num_heads=num_heads,
        head_dim=head_dim,
        BLOCK_R=block_r,
        BLOCK_N=_BLOCK_N,
        KV_GROUP=kv_group,
        num_warps=4,
        num_stages=2,
    )
    return logits


def warmup(num_heads: int, head_dim: int, device: torch.device) -> None:
    """Compile the kernel at model load, not in the first long prefill."""
    if not supports(num_heads, head_dim):
        return
    rows, keys = 3, 2 * _BLOCK_N
    fp8 = torch.float8_e4m3fn
    fp8_mqa_logits_few_heads(
        torch.zeros(rows, num_heads, head_dim, dtype=fp8, device=device),
        (
            torch.zeros(keys, head_dim, dtype=fp8, device=device),
            torch.ones(keys, dtype=torch.float32, device=device),
        ),
        torch.ones(rows, num_heads, dtype=torch.float32, device=device),
        torch.zeros(rows, dtype=torch.int32, device=device),
        torch.full((rows,), keys, dtype=torch.int32, device=device),
    )


def _override(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor | None:
    if not supports(q.shape[1], q.shape[2]):
        return None
    return fp8_mqa_logits_few_heads(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke)


@contextmanager
def few_heads_logits() -> Iterator[None]:
    """Route the shared op's prefill logits to the few-heads kernel."""
    previous = stock.prefill_logits_override
    stock.prefill_logits_override = _override
    try:
        yield
    finally:
        stock.prefill_logits_override = previous

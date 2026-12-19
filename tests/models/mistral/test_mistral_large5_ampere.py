# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 FP8 KV / indexer kernels against torch references.

Below SM89 the kernels have no e4m3 cast: they encode in software and decode
through a table. The references here are plain torch, so the same tests also
cover the native casts on newer devices.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda() and torch.cuda.is_available()),
    reason="Triton CUDA kernels",
)

DEVICE = "cuda"
FP8 = torch.float8_e4m3fn


def _pow2_scale(amax: torch.Tensor, floor: float = 0.0) -> torch.Tensor:
    """Smallest power of two >= amax / 448, as the kernels compute it."""
    scale = (amax.float().clamp_min(floor) / 448.0).contiguous()
    bits = (scale.view(torch.int32) + 0x7FFFFF) & 0x7F800000
    return bits.view(torch.float32)


def _quantize_groups(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`[rows, groups, 128]` -> e4m3 bytes and one power-of-two scale per group."""
    scale = _pow2_scale(x.abs().amax(dim=-1))
    inv = torch.where(scale == 0, 0.0, 1.0 / scale)
    q = (x.float() * inv[..., None]).clamp(-448.0, 448.0).to(FP8)
    return q.view(torch.uint8), scale


def _fp8_rows(key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Torch reference of the 528-byte `fp8_ds_mla` rows."""
    kv = torch.cat([key, value], dim=-1).view(-1, 4, 128)
    q, scale = _quantize_groups(kv)
    return torch.cat([q.reshape(-1, 512), scale.view(torch.uint8).view(-1, 16)], dim=-1)


def _dequantize_rows(rows: torch.Tensor) -> torch.Tensor:
    values = rows[:, :512].contiguous().view(FP8).float().view(-1, 4, 128)
    scale = rows[:, 512:].contiguous().view(torch.float32)
    return (values * scale[..., None]).view(-1, 512).to(torch.bfloat16)


def _random_kv(num_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    key = torch.randn(num_rows, 256, device=DEVICE, dtype=torch.bfloat16)
    value = torch.randn(num_rows, 256, device=DEVICE, dtype=torch.bfloat16) * 3
    # Rows with a zero group and a wide dynamic range.
    key[1, :128] = 0
    value[2] *= 1e-3
    return key, value


@pytest.mark.parametrize("block_size", [64, 128])
def test_write_fp8_rows_matches_torch_reference(block_size: int):
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import (
        FP8_ROW_BYTES,
        write_fp8_rows,
    )

    num_tokens, num_blocks = 77, 5
    key, value = _random_kv(num_tokens)
    cache = torch.zeros(
        num_blocks, block_size, FP8_ROW_BYTES, dtype=torch.uint8, device=DEVICE
    )
    slots = torch.randperm(num_blocks * block_size, device=DEVICE)[:num_tokens]
    slots[3] = -1
    write_fp8_rows(key, value, cache, slots)

    expected = _fp8_rows(key, value)
    written = cache.view(-1, FP8_ROW_BYTES)[slots.clamp_min(0)]
    keep = slots >= 0
    assert torch.equal(written[keep], expected[keep])
    untouched = torch.ones(num_blocks * block_size, dtype=torch.bool, device=DEVICE)
    untouched[slots[keep]] = False
    assert not cache.view(-1, FP8_ROW_BYTES)[untouched].any()


def test_fp8_gather_bf16_is_exact_dequantization():
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
        triton_sparse_mqa_fp8_gather_bf16,
    )

    key, value = _random_kv(300)
    rows = _fp8_rows(key, value)
    picks = torch.randint(0, 300, (513,), device=DEVICE, dtype=torch.int32)
    picks[5], picks[9] = -1, 300
    out = triton_sparse_mqa_fp8_gather_bf16(rows.unsqueeze(1), picks)[:, 0]
    valid = (picks >= 0) & (picks < 300)
    expected = _dequantize_rows(rows)[picks.clamp(0, 299).long()]
    expected[~valid] = 0
    assert torch.equal(out, expected)


@pytest.mark.parametrize("num_heads", [8, 16, 96])
@pytest.mark.parametrize("num_queries,num_splits", [(1, None), (3, 1), (40, None)])
def test_fp8_sparse_mqa_matches_torch_attention(
    num_heads: int, num_queries: int, num_splits: int | None
):
    """The FP8 kernel, the BF16 kernel on the dequantized rows and a torch
    softmax over the selected rows agree."""
    from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
        triton_sparse_mqa_fp8_fwd,
        triton_sparse_mqa_fwd,
    )

    num_rows, topk = 3000, 2048
    key, value = _random_kv(num_rows)
    rows = _fp8_rows(key, value)
    kv_bf16 = _dequantize_rows(rows)
    torch.manual_seed(1)
    q = torch.randn(num_queries, num_heads, 256, device=DEVICE, dtype=torch.bfloat16)
    indices = torch.stack(
        [torch.randperm(num_rows, device=DEVICE)[:topk] for _ in range(num_queries)]
    ).to(torch.int32)
    lengths = torch.randint(
        1, topk + 1, (num_queries,), device=DEVICE, dtype=torch.int32
    )
    lengths[0] = topk
    indices[0, 7] = -1
    scale = 256**-0.5

    out_fp8, _, lse_fp8 = triton_sparse_mqa_fp8_fwd(
        q,
        rows.unsqueeze(1),
        indices.unsqueeze(1),
        scale,
        None,
        lengths,
        None,
        num_splits,
    )
    out_bf16, _, lse_bf16 = triton_sparse_mqa_fwd(
        q,
        kv_bf16.unsqueeze(1),
        indices.unsqueeze(1),
        scale,
        None,
        lengths,
        None,
        num_splits,
    )

    k_ref, v_ref = kv_bf16.float().split(256, dim=-1)
    valid = (torch.arange(topk, device=DEVICE)[None] < lengths[:, None]) & (
        indices >= 0
    )
    sel = indices.clamp_min(0).long()
    scores = torch.einsum("qhd,qnd->qhn", q.float(), k_ref[sel]) * scale
    scores = scores.masked_fill(~valid[:, None], float("-inf"))
    expected = torch.einsum("qhn,qnd->qhd", scores.softmax(-1), v_ref[sel])
    expected_lse = torch.logsumexp(scores, dim=-1)

    for out, lse in ((out_fp8, lse_fp8), (out_bf16, lse_bf16)):
        torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(lse, expected_lse, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_fp8.float(), out_bf16.float(), atol=2e-2, rtol=2e-2)


def test_indexer_q_quant_matches_torch_reference():
    from vllm.models.mistral.mistral_large5.nvidia.indexer import (
        _ml5_indexer_q_quant_scale,
    )

    torch.manual_seed(2)
    num_tokens, heads, padded = 33, 4, 8
    q = torch.randn(num_tokens, heads, 128, device=DEVICE, dtype=torch.bfloat16)
    q[4, 1] = 0
    weights = torch.randn(num_tokens, heads, device=DEVICE, dtype=torch.bfloat16)
    topk = torch.zeros(num_tokens + 2, 300, dtype=torch.int32, device=DEVICE)
    q_fp8, w_out = _ml5_indexer_q_quant_scale(q, weights, padded, 0.25, 1e-10, topk)

    scale = _pow2_scale(q.abs().amax(dim=-1), 1e-10)
    expected_q = (q.float() / scale[..., None]).clamp(-448.0, 448.0).to(FP8)
    assert q_fp8.dtype == FP8
    assert torch.equal(
        q_fp8[:, :heads].contiguous().view(torch.uint8), expected_q.view(torch.uint8)
    )
    assert not q_fp8[:, heads:].contiguous().view(torch.uint8).any()
    torch.testing.assert_close(w_out[:, :heads], weights.float() * scale * 0.25)
    assert not w_out[:, heads:].any()
    assert (topk[:num_tokens] == -1).all() and not topk[num_tokens:].any()


def test_indexer_k_norm_cache_write_matches_torch_reference(monkeypatch):
    from vllm.models.mistral.mistral_large5.nvidia import indexer
    from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

    if mqa_logits_use_mx_scales():
        pytest.skip("the reference below covers the fp32-scale cache layout")
    torch.manual_seed(3)
    num_tokens, block_size, num_blocks = 50, 64, 3
    k = torch.randn(num_tokens, 128, device=DEVICE, dtype=torch.bfloat16)
    weight = torch.rand(128, device=DEVICE, dtype=torch.bfloat16) + 0.5
    bias = torch.randn(128, device=DEVICE, dtype=torch.bfloat16) * 0.1
    cache = torch.zeros(num_blocks, block_size, 132, dtype=torch.uint8, device=DEVICE)
    slots = torch.randperm(num_blocks * block_size, device=DEVICE)[:num_tokens]
    metadata = SimpleNamespace(slot_mapping=slots)
    monkeypatch.setattr(
        indexer,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"k_cache": metadata}),
    )
    indexer._ml5_indexer_k_norm_cache_write(k, weight, bias, 1e-6, cache, "k_cache")

    x = k.float()
    mean = x.mean(-1, keepdim=True)
    var = (x - mean).square().mean(-1, keepdim=True)
    normed = ((x - mean) * torch.rsqrt(var + 1e-6) * weight.float() + bias.float()).to(
        torch.bfloat16
    )
    scale = _pow2_scale(normed.abs().amax(dim=-1), 1e-10)
    expected = (normed.float() / scale[:, None]).clamp(-448.0, 448.0).to(FP8)

    block, offset = slots // block_size, slots % block_size
    flat = cache.view(num_blocks, -1)
    values = flat[:, : block_size * 128].reshape(num_blocks, block_size, 128)
    scales = flat[:, block_size * 128 :].contiguous().view(torch.float32)
    torch.testing.assert_close(scales[block, offset], scale)
    written = values[block, offset].contiguous().view(FP8).float()
    # LayerNorm in the kernel and in torch may differ by one bf16 ulp.
    mismatch = (written != expected.float()).float().mean().item()
    assert mismatch < 0.02, f"{mismatch:.4f} of the bytes differ"
    torch.testing.assert_close(written, expected.float(), atol=448 * 2**-3, rtol=0.13)


def test_moe_clamped_relu2_kernel_is_bit_exact_for_every_bf16_value():
    """The one-pass MoE activation equals upstream's torch sequence on all
    65,536 bf16 bit patterns (NaN payloads aside), at offset views too."""
    import torch.nn.functional as F

    from vllm.models.mistral.mistral_large5.ampere.moe_activation import (
        clamped_relu2_no_mul,
    )

    bits = torch.arange(-32768, 32768, dtype=torch.int32, device="cuda")
    x = bits.to(torch.int16).view(torch.bfloat16)
    x = torch.cat([x, x.flip(0)[:1500]]).reshape(-1, 4)
    for limit in (16.0, 3.0):
        clamped = (limit * torch.tanh(x.float() / limit)).to(x.dtype)
        ref = F.relu(clamped).square()
        out = torch.full_like(x, 7.0)
        clamped_relu2_no_mul(out, x, limit)
        nan = ref.isnan()
        assert torch.equal(out.isnan(), nan)
        assert torch.equal(out.view(torch.int16)[~nan], ref.view(torch.int16)[~nan])
    base = torch.randn(4099, 64, device="cuda", dtype=torch.bfloat16) * 8
    view, out = base[3:], torch.empty(4096, 64, device="cuda", dtype=torch.bfloat16)
    clamped_relu2_no_mul(out, view, 16.0)
    ref = F.relu((16.0 * torch.tanh(view.float() / 16.0)).to(view.dtype)).square()
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


def _gdp_reference(mixed, g, beta, state, indices, qsl, accepted, heads, nh):
    """The Gated DeltaProduct recurrence in float64: outputs and the state
    after each sequence's last token."""
    k_dim, v_dim = state.shape[-1], state.shape[-2]
    q, k, v = mixed.double().split(
        [heads * k_dim, heads * nh * k_dim, heads * nh * v_dim], -1
    )
    q = q.reshape(-1, heads, k_dim)
    k = k.reshape(-1, heads, nh, k_dim)
    v = v.reshape(-1, heads, nh, v_dim)
    norm = lambda x: x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)  # noqa: E731
    out = torch.zeros(q.shape[0], heads, v_dim, dtype=torch.float64, device=DEVICE)
    final = {}
    for n in range(indices.shape[0]):
        start = 0 if accepted is None else int(accepted[n]) - 1
        if int(indices[n, start]) <= 0:
            continue
        h = state[int(indices[n, start])].double()
        for i, t in enumerate(range(int(qsl[n]), int(qsl[n + 1]))):
            h = h * g[t].double().exp()[:, None, None]
            for j in range(nh):
                kj = norm(k[t, :, j])
                delta = v[t, :, j] - torch.einsum("hvk,hk->hv", h, kj)
                delta = delta * beta[t, :, j, None].double()
                h = h + delta[:, :, None] * kj[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", h, norm(q[t]) * k_dim**-0.5)
            final[int(indices[n, i])] = h
    return out, final


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("spec", [False, True])
def test_gdp_decode_kernel_matches_fla_recurrent(state_dtype, spec):
    """The SM8x Gated DeltaProduct decode kernel against upstream's fallback
    (Householder updates expanded into steps of FLA's recurrent kernel), for
    one-token decodes and ragged speculative windows, with q, k and v read
    from strided rows.

    The two kernels run the same operations; the compiler orders the 128-term
    float32 sums of the l2 norms and of `state @ k` differently in each, so
    they agree to float32 rounding rather than bit for bit: both stay as close
    to the float64 recurrence, the bf16 outputs differ in at most 0.5% of the
    values and then by one bf16 step, the states by a few float32 ulps."""
    from vllm.models.mistral.mistral_large5.ampere.gdp_decode import gdp_decode
    from vllm.models.mistral.mistral_large5.nvidia.gdp import gated_delta_net_decode

    torch.manual_seed(7 + spec)
    heads, k_dim, v_dim, nh, slots = 12, 128, 64, 3, 40
    width = heads * k_dim * (1 + nh) + heads * nh * v_dim
    if spec:
        lens = [4, 1, 3, 4, 2, 4]
        window = 4
        accepted = torch.tensor([1, 3, 2, 4, 1, 2], device=DEVICE, dtype=torch.int32)
    else:
        lens = [1] * 9
        window = 1
        accepted = None
    tokens = sum(lens)
    qsl = torch.tensor([0, *lens], device=DEVICE).cumsum(0).int()
    indices = torch.randperm(slots - 1, device=DEVICE)[: len(lens) * window] + 1
    indices = indices.view(len(lens), window).int()
    indices[1] = 0  # a padding row: NULL_BLOCK_ID
    rows = torch.randn(tokens + 2, width + 5, device=DEVICE, dtype=torch.bfloat16)
    mixed = rows[2:, 3 : 3 + width]
    g = -torch.rand(tokens, heads, device=DEVICE) * 0.3
    beta = torch.rand(tokens, heads, nh, device=DEVICE)
    # As in the packed cache blocks: each slot's state inside a wider row.
    row = heads * v_dim * k_dim
    blocks = (torch.randn(slots, row + 96, device=DEVICE) * 0.2).to(state_dtype)
    state0 = blocks[:, 32 : 32 + row].view(slots, heads, v_dim, k_dim)
    assert not state0.is_contiguous()

    q, k, v = mixed.split([heads * k_dim, heads * nh * k_dim, heads * nh * v_dim], -1)
    ref_blocks = blocks.clone()
    ref_state = ref_blocks[:, 32 : 32 + row].view(slots, heads, v_dim, k_dim)
    ref = gated_delta_net_decode(
        q.reshape(tokens, heads, k_dim),
        k.reshape(tokens, heads, nh, k_dim),
        v.reshape(tokens, heads, nh, v_dim),
        g,
        beta,
        ref_state,
        indices,
        qsl,
        accepted,
    )
    new_blocks = blocks.clone()
    state = new_blocks[:, 32 : 32 + row].view(slots, heads, v_dim, k_dim)
    out = torch.zeros(tokens, heads, v_dim, device=DEVICE, dtype=torch.bfloat16)
    gdp_decode(
        mixed,
        g,
        beta,
        state,
        indices,
        qsl,
        accepted,
        out,
        num_k_heads=heads,
        num_householder=nh,
    )
    # Nothing outside the states is written.
    assert torch.equal(new_blocks[:, :32], blocks[:, :32])
    assert torch.equal(new_blocks[:, 32 + row :], blocks[:, 32 + row :])
    live = torch.ones(tokens, dtype=torch.bool, device=DEVICE)
    live[qsl[1] : qsl[2]] = False
    assert (out[~live] == 0).all()
    # The same slots are written, and no others.
    touched = (state != state0).flatten(1).any(1)
    assert torch.equal(touched, (ref_state != state0).flatten(1).any(1))
    assert touched.sum() == sum(lens) - lens[1]

    ref, out = ref[live].to(out.dtype), out[live]
    bf16_step = 2.0**-7
    assert (out != ref).float().mean() <= 0.005
    assert ((out.float() - ref.float()).abs() <= bf16_step * ref.float().abs()).all()
    state_step = bf16_step if state_dtype == torch.bfloat16 else 2e-6
    scale = ref_state.float().abs().max()
    assert (state.float() - ref_state.float()).abs().max() <= state_step * scale

    if state_dtype == torch.float32:
        # Neither kernel is further from the exact recurrence than the other.
        exact_out, exact_state = _gdp_reference(
            mixed, g, beta, state0, indices, qsl, accepted, heads, nh
        )
        for got_out, got_state in ((ref, ref_state), (out, state)):
            err = (got_out.double() - exact_out[live]).abs()
            assert (err <= 2 * bf16_step * exact_out[live].abs() + 1e-4).all()
            for slot, exact in exact_state.items():
                err = (got_state[slot].double() - exact).abs().max()
                assert err <= 4e-6 * exact.abs().max()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling 2 attention on Ampere/Ada (SM8x): the Triton kernels against the
torch reference, with a BF16 and a software-decoded FP8 (E4M3) KV cache.

`test_attention.py` runs its reference comparisons on Hopper and Blackwell
only; SM8x serves the model through the same `rel_attention` kernel.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

from vllm.platforms import current_platform

# The upstream test module (this directory is not a package).
_spec = importlib.util.spec_from_file_location(
    "_inkling2_test_attention", Path(__file__).with_name("test_attention.py")
)
assert _spec is not None and _spec.loader is not None
_upstream = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_upstream)
HEAD_DIM, REL_EXTENT = _upstream.HEAD_DIM, _upstream.REL_EXTENT
SCENARIOS = _upstream.SCENARIOS
_ref_attention = _upstream._ref_attention
shear_rel_logits = _upstream.shear_rel_logits

_cap = current_platform.get_device_capability() if current_platform.is_cuda() else None
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or _cap is None or _cap.major != 8,
    reason="Ampere/Ada (SM8x) only",
)

DTYPES = [torch.bfloat16, torch.float8_e4m3fn]


def _inputs(seqs, num_heads, num_kv_heads, block_size, cache_dtype):
    device = "cuda"
    num_tokens = sum(q_len for q_len, _ in seqs)
    max_blocks = -(-max(kv_len for _, kv_len in seqs) // block_size)
    num_blocks = len(seqs) * max_blocks + 1
    # The model's [blocks, block_size, kv_heads, (K | V)] cache; q/k are
    # L2-normalized as in the model.
    kv = torch.randn(num_blocks, block_size, num_kv_heads, 2 * HEAD_DIM, device=device)
    kv[..., :HEAD_DIM] = torch.nn.functional.normalize(kv[..., :HEAD_DIM], dim=-1) * 2
    key_cache, value_cache = kv.to(cache_dtype).split(HEAD_DIM, dim=-1)
    block_table = (
        (torch.randperm(num_blocks - 1, device=device) + 1)
        .view(len(seqs), max_blocks)
        .int()
    )
    q = torch.randn(num_tokens, num_heads, HEAD_DIM, device=device)
    q = (torch.nn.functional.normalize(q, dim=-1) * 3).bfloat16()
    rel_logits = torch.randn(
        num_tokens, num_heads, REL_EXTENT, device=device, dtype=torch.bfloat16
    )
    cu_seqlens_q = torch.tensor(
        [0, *torch.tensor([q_len for q_len, _ in seqs]).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    seqused_k = torch.tensor(
        [kv_len for _, kv_len in seqs], dtype=torch.int32, device=device
    )
    return q, key_cache, value_cache, block_table, rel_logits, cu_seqlens_q, seqused_k


def test_sw_e4m3_kv_load_decodes_all_byte_values():
    """The uint8 cache view decodes every non-NaN E4M3 byte exactly, at the
    2^-8 scale the kernel undoes, and zero-fills masked rows."""
    from vllm.models.inkling2.nvidia.ops.attention_sm90 import _load_fp8_kv
    from vllm.triton_utils import tl, triton

    @triton.jit
    def load_values(source, output):
        rows = tl.arange(0, 2)
        values = _load_fp8_kv(source, rows * 512, rows == 0, tl.bfloat16, 256)
        indices = rows[:, None] * 256 + tl.arange(0, 256)[None, :]
        tl.store(output + indices, values)

    source = torch.arange(256, device="cuda").to(torch.uint8)
    output = torch.empty(512, device="cuda", dtype=torch.bfloat16)
    load_values[(1,)](source, output)
    decoded = source.view(torch.float8_e4m3fn).bfloat16()
    expected = torch.cat((decoded / 256, torch.zeros_like(decoded)))
    keep = ~expected.isnan()
    assert keep.sum() == 510
    # Compare bits as well as values, including the sign of zero.
    assert torch.equal(output[keep].view(torch.int16), expected[keep].view(torch.int16))


@pytest.mark.parametrize("cache_dtype", DTYPES)
@pytest.mark.parametrize(
    "num_heads,num_kv_heads,block_size,window_left,scenario",
    [
        (24, 8, 16, None, "prefill"),
        (24, 8, 64, REL_EXTENT - 1, "prefill"),
        (24, 8, 128, REL_EXTENT - 1, "chunked_prefill"),
        (24, 8, 64, None, "chunked_prefill"),
        (12, 2, 16, None, "decode"),
        (24, 8, 64, REL_EXTENT - 1, "decode"),
    ],
)
@torch.inference_mode()
def test_rel_attention_matches_torch_reference(
    num_heads, num_kv_heads, block_size, window_left, scenario, cache_dtype
):
    from vllm.models.inkling2.nvidia.ops.attention_sm90 import (
        MODE_OUT_LSE,
        rel_attention,
    )

    torch.manual_seed(0)
    seqs = SCENARIOS[scenario]
    q, key_cache, value_cache, block_table, rel_logits, cu_seqlens_q, seqused_k = (
        _inputs(seqs, num_heads, num_kv_heads, block_size, cache_dtype)
    )
    scale = HEAD_DIM**-0.5
    out = torch.empty(q.shape, device="cuda")
    lse = torch.empty(q.shape[1::-1], device="cuda")
    rel_attention(
        q,
        key_cache,
        value_cache,
        out,
        lse,
        shear_rel_logits(rel_logits, seqs, 128, window_left is not None),
        block_table=block_table,
        cache_seqlens=seqused_k,
        cu_seqlens_q=cu_seqlens_q,
        max_query_len=max(q_len for q_len, _ in seqs),
        softmax_scale=scale,
        window=0 if window_left is None else window_left + 1,
        num_splits=1,
        mode=MODE_OUT_LSE,
    )
    # The reference reads the cache through torch's own E4M3 decode.
    ref_out, ref_lse = _ref_attention(
        q, key_cache, value_cache, rel_logits, seqs, block_table, scale, window_left
    )
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse.t(), ref_lse, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("cache_dtype", DTYPES)
@pytest.mark.parametrize("window_left", [None, REL_EXTENT - 1])
@pytest.mark.parametrize(
    "query_lens,kv_lens",
    [
        ([1], [5000]),
        ([1] * 4, [1, 200, 1025, 3000]),
        ([8, 8, 3], [8, 1500, 2100]),
    ],
)
@pytest.mark.parametrize("block_size,num_splits", [(64, 1), (64, 9), (16, 9)])
@torch.inference_mode()
def test_rel_decode_attention_matches_torch_reference(
    window_left, query_lens, kv_lens, block_size, num_splits, cache_dtype
):
    """Decode and DSpark verify, gate and sink included, with and without
    split-KV."""
    from vllm.models.inkling2.nvidia.ops.attention import rel_decode_attention

    torch.manual_seed(0)
    num_heads, num_kv_heads = 24, 8
    seqs = list(zip(query_lens, kv_lens))
    num_tokens = sum(query_lens)
    q, key_cache, value_cache, block_table, rel_logits, cu_seqlens_q, seqused_k = (
        _inputs(seqs, num_heads, num_kv_heads, block_size, cache_dtype)
    )
    width = num_heads * HEAD_DIM
    proj = torch.randn(num_tokens + 1, width + num_heads + 4, device="cuda").bfloat16()
    gate, sinks = proj[:, :width], proj[:, width : width + num_heads]
    scale = HEAD_DIM**-0.5
    out = torch.full_like(gate, float("nan"))
    rel_decode_attention(
        torch.cat([q, q[:1]]),  # one padding token, which must come out zero
        key_cache,
        value_cache,
        shear_rel_logits(rel_logits, seqs, 128, window_left is not None),
        gate,
        sinks,
        out,
        block_table=block_table,
        cache_seqlens=seqused_k,
        cu_seqlens_q=cu_seqlens_q,
        max_query_len=max(query_lens),
        num_actual_tokens=num_tokens,
        softmax_scale=scale,
        is_local=window_left is not None,
        num_splits=num_splits,
    )
    ref_out, ref_lse = _ref_attention(
        q, key_cache, value_cache, rel_logits, seqs, block_table, scale, window_left
    )
    gate, sinks = gate[:num_tokens].float(), sinks[:num_tokens].float()
    expected = ref_out.view(num_tokens, -1) * torch.sigmoid(gate)
    expected *= torch.sigmoid(ref_lse - sinks).repeat_interleave(HEAD_DIM, dim=1)
    torch.testing.assert_close(out[:num_tokens].float(), expected, atol=1e-2, rtol=1e-2)
    assert (out[num_tokens:] == 0).all()

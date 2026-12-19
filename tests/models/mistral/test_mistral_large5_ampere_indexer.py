# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 on SM8x: prefill indexer rows split over the TP ranks, and
the few-heads logits kernel against the shared one.

One GPU plays every TP rank: each rank's share of the rows must select exactly
what the replicated op selects for them, and the exchange must put the
gathered rows back in step order after the decode rows.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform


def _sm8x() -> bool:
    if not current_platform.is_cuda() or not torch.cuda.is_available():
        return False
    capability = current_platform.get_device_capability()
    return capability is not None and capability.major == 8


pytestmark = pytest.mark.skipif(not _sm8x(), reason="SM8x Triton route")

HEADS, DIM, TOPK, PAGE = 4, 128, 512, 64
PREFIX = "layers.0.indexer.k_cache"
NUM_DECODE_TOKENS = 6
# (cached context, new rows) per request.
REQUESTS = [(0, 5000), (9000, 700), (2500, 2600)]
ROWS = sum(new for _, new in REQUESTS)
# Splits the long requests' rows into continuation chunks.
LOGITS_BUDGET = 24 << 20
FP8 = torch.float8_e4m3fn


def _fp8(*shape: int) -> torch.Tensor:
    return (torch.randn(*shape, device="cuda") * 0.6).clamp(-1.7, 1.7).to(FP8)


@pytest.mark.parametrize("heads", [4, 8, 16, 32])
@pytest.mark.parametrize("rows", [1, 37, 128])
def test_few_heads_logits_match_the_shared_kernel(monkeypatch, heads, rows):
    """Same dot, ReLU, head sum and scale as `_fp8_mqa_logits_kernel`:
    bit-identical whenever the head products are exact (weights of +-2^k) or
    the shared kernel pads no heads (16, 32); otherwise the two differ by the
    rounding of one fused multiply-add per head and both stay within fp32
    rounding of the exact scores. Row windows arrive as offset views."""
    import vllm.v1.attention.ops.mqa_logits_triton as stock
    from vllm.models.mistral.mistral_large5.ampere import mqa_logits

    monkeypatch.setattr(mqa_logits, "MAX_HEADS", 32)
    torch.manual_seed(heads * 1000 + rows)
    n = 5000
    q, k = _fp8(rows + 3, heads, DIM)[3:], _fp8(n, DIM)
    k[7].view(torch.uint8).fill_(0x7F)  # a NaN key scores 0 in both
    scale = torch.rand(n, device="cuda") * 0.01 + 1e-3
    ks = torch.randint(0, 900, (rows + 5,), device="cuda", dtype=torch.int32)[5:]
    ke = (ks + torch.randint(1, n - 900, (rows,), device="cuda")).int()
    exp = torch.randint(-3, 4, (rows + 1, heads), device="cuda").float()
    sign = torch.randint(0, 2, (rows + 1, heads), device="cuda") * 2.0 - 1.0
    pow2 = (sign * torch.exp2(exp))[1:]
    general = torch.randn(rows + 1, heads, device="cuda")[1:]

    def run(weights):
        ref = stock._fp8_mqa_logits_triton_impl(q, (k, scale), weights, ks, ke, 1)
        out = mqa_logits.fp8_mqa_logits_few_heads(q, (k, scale), weights, ks, ke)
        return ref, out

    def same_bits(a, b):
        nan = a.isnan()
        return torch.equal(nan, b.isnan()) and torch.equal(
            a.view(torch.int32)[~nan], b.view(torch.int32)[~nan]
        )

    ref, out = run(pow2)
    assert same_bits(ref, out)
    cols = torch.arange(n, device="cuda")[None]
    dead = (cols < ks[:, None]) | (cols >= ke[:, None])
    assert (out[dead] == float("-inf")).all()

    ref, out = run(general)
    if heads >= 16:
        assert same_bits(ref, out)
        return
    live = ~dead
    live[:, 7] = False  # 0 * NaN in the reference below
    terms = torch.einsum("mhd,nd->mhn", q.double(), k.double()).clamp_min(0)
    terms = terms * general[:, :, None].double()
    exact = terms.sum(1) * scale.double()[None]
    bound = 4e-7 * terms.abs().sum(1) * scale.double()[None]
    for got in (ref, out):
        assert ((got.double() - exact).abs() <= bound)[live].all()


@pytest.fixture(scope="module")
def case():
    from vllm import _custom_ops as ops
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        is_workspace_manager_initialized,
    )

    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device("cuda"))
    torch.manual_seed(0)
    q = _fp8(ROWS, HEADS, DIM)
    weights = torch.randn(ROWS, HEADS, device="cuda")
    keys = [ctx + new for ctx, new in REQUESTS]
    pages = [(n + PAGE - 1) // PAGE for n in keys]
    perm = torch.randperm(sum(pages), device="cuda").int().split(pages)
    tables = torch.zeros(len(REQUESTS), max(pages), dtype=torch.int32, device="cuda")
    kv = torch.zeros(sum(pages), PAGE, DIM + 4, dtype=torch.uint8, device="cuda")
    for i, (n, row) in enumerate(zip(keys, perm)):
        tables[i, : len(row)] = row
        pos = torch.arange(n, device="cuda")
        slots = tables[i, pos // PAGE].long() * PAGE + pos % PAGE
        k = torch.randn(n, DIM, device="cuda").to(torch.bfloat16)
        ops.indexer_k_quant_and_cache(k, kv, slots, 128, "ue8m0")
    # The decode rows lead the step's tokens; the op does not score them here.
    pad = lambda t: torch.cat([t[:NUM_DECODE_TOKENS], t])  # noqa: E731
    return pad(q), pad(weights), kv, tables


def _metadata(tables: torch.Tensor, sizes: list[int] | None):
    """The stock prefill plan: one chunk per request, continued under the
    logits budget, with the ranks' shares `sizes`."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.row_shard import (
        RowShardedPrefillMetadata,
    )
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadata,
        build_prefill_chunk_metadata,
        dense_logits_rows,
    )

    starts = torch.tensor([0] + [new for _, new in REQUESTS]).cumsum(0).int()
    qsl_cpu = starts + NUM_DECODE_TOKENS
    seq_cpu = torch.tensor([ctx + new for ctx, new in REQUESTS], dtype=torch.int32)
    qsl, seq = qsl_cpu.cuda(), seq_cpu.cuda()
    chunks = []
    for i, (_, new) in enumerate(REQUESTS):
        step = dense_logits_rows(int(seq_cpu[i]), LOGITS_BUDGET)
        for off in range(0, new, step):
            chunk = build_prefill_chunk_metadata(
                i,
                i + 1,
                qsl,
                qsl_cpu,
                seq,
                seq,
                seq_cpu,
                tables,
                1,
                query_slice=slice(off, min(off + step, new)),
                skip_kv_gather=off > 0,
            )
            assert chunk is not None
            chunks.append(chunk)
    assert len(chunks) > len(REQUESTS)
    return DeepseekV32IndexerMetadata(
        seq_lens=seq,
        max_seq_len=int(seq_cpu.max()),
        slot_mapping=torch.empty(0, dtype=torch.int64, device="cuda"),
        num_decodes=0,
        num_decode_tokens=NUM_DECODE_TOKENS,
        num_prefills=len(REQUESTS),
        num_prefill_tokens=ROWS,
        prefill=RowShardedPrefillMetadata(
            chunks, max_prefill_seq_len=int(seq_cpu.max()), row_shard_sizes=sizes
        ),
    )


def _run(monkeypatch, case, sizes, rank, gathered, few_heads=True):
    """One indexer call as TP rank `rank`; returns the top-k buffer and the
    rows the rank handed to the exchange."""
    import vllm.model_executor.layers.sparse_attn_indexer as stock
    from vllm.config import CUDAGraphMode
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import row_shard
    from vllm.models.mistral.mistral_large5.ampere import indexer, mqa_logits

    q, weights, kv, tables = case
    context = SimpleNamespace(
        attn_metadata={PREFIX: _metadata(tables, sizes)},
        no_compile_layers={},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    sent: list[torch.Tensor] = []

    def all_gatherv(local, dim, sizes):
        sent.append(local.clone())
        return gathered

    group = SimpleNamespace(all_gatherv=all_gatherv, rank_in_group=rank)
    monkeypatch.setattr(stock, "get_forward_context", lambda: context)
    monkeypatch.setattr(indexer, "get_forward_context", lambda: context)
    monkeypatch.setattr(row_shard, "get_tp_group", lambda: group)
    monkeypatch.setattr(row_shard, "get_tensor_model_parallel_rank", lambda: rank)
    if not few_heads:
        monkeypatch.setattr(mqa_logits, "MAX_HEADS", 0)
    tokens = NUM_DECODE_TOKENS + ROWS
    out = torch.full((tokens, TOPK), -7, dtype=torch.int32, device="cuda")
    out[:NUM_DECODE_TOKENS] = -1
    indexer.ml5_sm8x_sparse_attn_indexer(
        torch.empty(tokens, 1, device="cuda"),
        PREFIX,
        kv,
        q,
        None,
        None,
        weights,
        128,
        "ue8m0",
        TOPK,
        DIM,
        1 << 16,
        0,
        out,
        True,
        False,
        False,
        "",
        skip_topk_buffer_clear=True,
    )
    assert context.attn_metadata[PREFIX].prefill.row_shard_sizes == sizes
    return out, sent


@pytest.mark.parametrize("world", [2, 4, 8])
def test_row_shares_select_the_replicated_rows(monkeypatch, case, world):
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.row_shard import (
        balanced_prefill_row_shard,
    )

    first = NUM_DECODE_TOKENS
    ref, sent = _run(monkeypatch, case, None, 0, None)
    assert not sent
    # Real selections: full rows, and not all the same.
    assert (ref[first + TOPK :] >= 0).all()
    assert not torch.equal(ref[-1], ref[-2])
    sizes = balanced_prefill_row_shard(
        torch.tensor([ctx + new for ctx, new in REQUESTS]),
        torch.tensor([new for _, new in REQUESTS]),
        1,
        world,
    )
    assert sizes is not None and sum(sizes) == ROWS
    for rank in range(world):
        lo = first + sum(sizes[:rank])
        hi = lo + sizes[rank]
        out, sent = _run(monkeypatch, case, sizes, rank, ref[first:])
        # The rank scored its share, exactly as the replicated op.
        assert len(sent) == 1
        assert torch.equal(sent[0], ref[lo:hi])
        # The exchange restored every prefill row in step order.
        assert torch.equal(out[first:], ref[first:])
        assert (out[:first] == -1).all()


def test_few_heads_kernel_selects_what_the_shared_kernel_selects(monkeypatch, case):
    """Through the whole op (key gather, row windows, top-k): the same top-k
    sets with the few-heads logits as with the shared kernel."""
    first = NUM_DECODE_TOKENS
    new, _ = _run(monkeypatch, case, None, 0, None)
    old, _ = _run(monkeypatch, case, None, 0, None, few_heads=False)
    assert torch.equal(new[first:].sort(dim=1).values, old[first:].sort(dim=1).values)


@pytest.mark.parametrize(
    ("new_tokens", "enabled", "split"),
    [(4096, "1", True), (4096, "0", False), (64, "1", False)],
)
def test_builder_splits_from_min_work(monkeypatch, new_tokens, enabled, split):
    from vllm.config import CUDAGraphMode
    from vllm.models.kimi_k3.common.dsa_cache import KimiK3IndexerMetadataBuilder
    from vllm.models.mistral.mistral_large5.ampere import indexer
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerPrefillMetadata,
    )

    monkeypatch.setenv("VLLM_ML5_INDEXER_ROW_SHARD", enabled)
    stock = SimpleNamespace(
        prefill=DeepseekV32IndexerPrefillMetadata([]), num_decodes=1, num_prefills=1
    )
    monkeypatch.setattr(KimiK3IndexerMetadataBuilder, "build", lambda *a, **k: stock)
    builder = object.__new__(indexer.RowShardIndexerMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=4),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.PIECEWISE),
    )
    builder.dcp_world_size, builder.use_pcp, builder.compress_ratio = 1, False, 1
    common = SimpleNamespace(
        seq_lens_cpu_upper_bound=torch.tensor([900, 30000 + new_tokens]),
        query_start_loc_cpu=torch.tensor([0, 1, 1 + new_tokens]),
    )
    sizes = getattr(builder.build(0, common).prefill, "row_shard_sizes", None)
    if split:
        assert sizes is not None and len(sizes) == 4 and sum(sizes) == new_tokens
    else:
        assert sizes is None

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Mistral Large 5 DSA indexer on SM8x, with a step's prefill rows split
over the TP ranks.

Under tensor parallelism every rank holds the whole indexer and scores each
prefill row against all keys of the row's request, so a rank's indexer work
per token grows with the context while TP divides none of it (77% of a
prefill step at 400k tokens on RTX A6000). The rows are independent: each
rank scores a contiguous share of them, balanced by keys, with the stock op,
and the ranks exchange the int32 top-k rows, as the DeepSeek-V4.1 SM80 path
does (`row_shard.py` there).
"""

import dataclasses
import os

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.sparse_attn_indexer import (
    SparseAttnIndexer,
    sparse_attn_indexer,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.row_shard import (
    PrefillRowShard,
    RowShardedPrefillMetadata,
    balanced_prefill_row_shard,
    prefill_row_sharding_supported,
    reserve_exchange_memory,
)
from vllm.models.kimi_k3.common.dsa_cache import (
    KimiK3IndexerBackend,
    KimiK3IndexerMetadataBuilder,
)
from vllm.models.mistral.mistral_large5.ampere.mqa_logits import few_heads_logits
from vllm.models.mistral.mistral_large5.ampere.mqa_logits import (
    warmup as warmup_few_heads_logits,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

logger = init_logger(__name__)

# Rows times keys from which a step's prefill rows split, as on DeepSeek-V4.1's
# SM80 path: from there on the exchange costs less than the scoring.
ROW_SHARD_MIN_WORK = 1 << 22


def row_sharding_enabled() -> bool:
    """`VLLM_ML5_INDEXER_ROW_SHARD=0` keeps every rank scoring every row."""
    return os.environ.get("VLLM_ML5_INDEXER_ROW_SHARD", "1") != "0"


class RowShardIndexerMetadataBuilder(KimiK3IndexerMetadataBuilder):
    """The stock indexer metadata, with prefill rows split over the TP ranks
    from `ROW_SHARD_MIN_WORK`."""

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DeepseekV32IndexerMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        prefill = metadata.prefill
        tp_size = self.vllm_config.parallel_config.tensor_parallel_size
        if (
            prefill is None
            or not row_sharding_enabled()
            or not prefill_row_sharding_supported(
                self.vllm_config, self.dcp_world_size, self.use_pcp, tp_size
            )
        ):
            return metadata
        m = common_attn_metadata
        num_decodes = metadata.num_decodes
        assert m.seq_lens_cpu_upper_bound is not None
        seq_lens_cpu = m.seq_lens_cpu_upper_bound[
            num_decodes : num_decodes + metadata.num_prefills
        ]
        query_lens_cpu = torch.diff(
            m.query_start_loc_cpu[num_decodes : num_decodes + metadata.num_prefills + 1]
        )
        # In int64: a long chunk over a long context passes 2^31.
        work = int((query_lens_cpu.long() * seq_lens_cpu).sum())
        sizes = None
        if work >= ROW_SHARD_MIN_WORK:
            sizes = balanced_prefill_row_shard(
                seq_lens_cpu, query_lens_cpu, self.compress_ratio, tp_size
            )
        if sizes is not None:
            logger.info_once(
                "Mistral Large 5 indexer: prefill rows split over %d TP ranks.",
                tp_size,
            )
        metadata.prefill = RowShardedPrefillMetadata.of(prefill, sizes)
        return metadata


class RowShardIndexerBackend(KimiK3IndexerBackend):
    @staticmethod
    def get_builder_cls() -> type[RowShardIndexerMetadataBuilder]:
        return RowShardIndexerMetadataBuilder


@eager_break_during_capture
def ml5_sm8x_sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    pcp_shard_decode_requests: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
    topk_backend: str = "auto",
    logits_dtype: torch.dtype = torch.float32,
    dcp_direct_topk_max_rows: int = 0,
) -> torch.Tensor:
    """The stock `sparse_attn_indexer`, scoring only this rank's prefill rows
    on a split step and gathering the ranks' top-k rows back."""
    attn_metadata = get_forward_context().attn_metadata
    layer_name = _resolve_layer_name(k_cache_prefix)
    meta = attn_metadata.get(layer_name) if isinstance(attn_metadata, dict) else None
    if not isinstance(attn_metadata, dict):
        # The memory profile's dummy run, which never reaches the exchange.
        reserve_exchange_memory(topk_indices_buffer, hidden_states.device)
    row_shard = None
    if isinstance(meta, DeepseekV32IndexerMetadata) and meta.prefill is not None:
        row_shard = PrefillRowShard.from_metadata(meta.prefill, meta.num_decode_tokens)
    if row_shard is not None:
        # The stock op reads this layer's metadata from the forward context:
        # give it this rank's rows for the call.
        assert isinstance(attn_metadata, dict) and meta is not None
        assert meta.prefill is not None
        attn_metadata[layer_name] = dataclasses.replace(
            meta, prefill=row_shard.narrow_prefill(meta.prefill)
        )
    try:
        with few_heads_logits():
            sparse_attn_indexer(
                hidden_states,
                k_cache_prefix,
                kv_cache,
                q_quant,
                q_scale,
                k,
                weights,
                quant_block_size,
                scale_fmt,
                topk_tokens,
                head_dim,
                max_model_len,
                total_seq_lens,
                topk_indices_buffer,
                skip_k_cache_insert,
                use_pcp,
                pcp_shard_decode_requests,
                dense_mha_metadata_layer_name,
                use_fp4_cache,
                dcp_rank,
                dcp_world_size,
                cp_kv_cache_interleave_size,
                skip_topk_buffer_clear,
                topk_backend=topk_backend,
                logits_dtype=logits_dtype,
                dcp_direct_topk_max_rows=dcp_direct_topk_max_rows,
            )
    finally:
        if row_shard is not None:
            attn_metadata[layer_name] = meta
    if row_shard is not None:
        row_shard.exchange_topk(topk_indices_buffer, topk_tokens)
    return topk_indices_buffer


def _ml5_sm8x_sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor | None,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    use_pcp: bool,
    pcp_shard_decode_requests: bool,
    dense_mha_metadata_layer_name: LayerNameType,
    use_fp4_cache: bool = False,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_kv_cache_interleave_size: int = 1,
    skip_topk_buffer_clear: bool = False,
    topk_backend: str = "auto",
    logits_dtype: torch.dtype = torch.float32,
    dcp_direct_topk_max_rows: int = 0,
) -> torch.Tensor:
    return topk_indices_buffer


direct_register_custom_op(
    op_name="ml5_sm8x_sparse_attn_indexer",
    op_func=ml5_sm8x_sparse_attn_indexer,
    mutates_args=["topk_indices_buffer"],
    fake_impl=_ml5_sm8x_sparse_attn_indexer_fake,
    dispatch_key=current_platform.dispatch_key,
)


class RowShardSparseAttnIndexer(SparseAttnIndexer):
    """vLLM's indexer layer on `ml5_sm8x_sparse_attn_indexer`."""

    def __init__(self, *args, num_heads: int, **kwargs) -> None:
        super().__init__(*args, num_heads=num_heads, **kwargs)
        warmup_few_heads_logits(
            num_heads, self.head_dim, self.topk_indices_buffer.device
        )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        assert not isinstance(q_quant, tuple) and self.candidate_blocks is None
        return torch.ops.vllm.ml5_sm8x_sparse_attn_indexer(
            hidden_states,
            _encode_layer_name(self.k_cache.prefix),
            self.k_cache.kv_cache,
            q_quant,
            None,
            k,
            weights,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            self.skip_k_cache_insert,
            self.use_pcp,
            self.pcp_shard_decode_requests,
            _encode_layer_name(self.dense_mha_metadata_layer_name),
            self.use_fp4_cache,
            self.dcp_rank,
            self.dcp_world_size,
            self._parallel_config.cp_kv_cache_interleave_size,
            self.skip_topk_buffer_clear,
            topk_backend=self.topk_backend,
            logits_dtype=self.logits_dtype,
            dcp_direct_topk_max_rows=self.dcp_direct_topk_max_rows,
        )

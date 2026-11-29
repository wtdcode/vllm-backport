# vLLM Backport

A vLLM fork that focuses on running frontier models on older cards like A6000, 3090 and A100.

Status:

| Supported Models | Quantization | KV Cache | Status |
| --- | --- | --- | --- |
| `DeepSeek-v4-Flash-0731` | Native FP4 | `fp8_ds_mla` | Fully Supported (0.6.0+) |
| `Qwen3.8-27B` | BF16, AWQ W4A16 | BF16, `fp8` | Fully Supported (v0.8.0+) |
| `Qwen3.8-Flash-Next` | FP8, [AWQ W4A16](https://huggingface.co/wtdcode/Qwen3.8-Flash-Next-AWQ-W4A16) | BF16, `fp8` | Fully Supported (v0.9.0+) |
| `GLM-5.3-Flash` | FP8, [AWQ W4A16](https://huggingface.co/wtdcode/GLM-5.3-Flash-AWQ-W4A16) | BF16, `fp8` | Fully Supported (v0.11.2+) |
| `DeepSeek-V4-Flash-Vision-Exp` | Native FP4 | `fp8_ds_mla` | Fully Supported (v0.13.0+) |
| `DeepSeek-V4.1-Flash` | Native FP4 with Engram | `nvfp4_ds_mla` (sm80), `fp8_ds_mla` | Fully Supported (v0.13.0+) |
| `MiMo-V2.6-Flash` | FP8 | BF16, `fp8` | Fully Supported (v0.14.0+) |
| `MiniMax-M3.1-Flash` | MXFP8 + NVFP4 | BF16, `fp8` | Fully Supported (v0.14.0+) |
| `Hy4-Flash` | FP8 | BF16, `fp8_ds_mla` | Fully Supported (v0.14.1+) |

Note we have a paired [LMCache](https://github.com/wtdcode/LMCache/tree/vllm-backport) fork for production kvcache serving, **which is also built into our docke images.**

## Docker Usage

Prebuilt images are published to Docker Hub on every push:

| Image | Content |
| --- | --- |
| `lazymio/vllm-backport:latest` | latest `master` build |
| `lazymio/vllm-backport:v0.14.1` | pinned release build |

One image carries the kernels for sm80 (A100, A800), sm86 (A6000, A40, RTX 30xx) and sm89 (RTX 4090, L20, L40S, RTX 5880 Ada). The older `-sm80` / `-sm86` / `-sm89` tag suffixes are still published and point to the same image. There are no FA3/Hopper kernels. The entrypoint is `vllm serve` and `lmcache` is also available within the same image!

`:latest` tracks the main branch; each release also ships a versioned tag if you want to pin. Check [Dockerhub](https://hub.docker.com/r/lazymio/vllm-backport/tags) or [Github](https://github.com/wtdcode/vllm-backport/tags) for available tags.

The image is built on CUDA 13.0 (torch 2.14+cu130). Only the host driver has to match, not the CUDA toolkit installed on the host:

- Driver 580 or newer: runs as is.
- Driver 535 / 550 / 565 / 570 / 575 (`nvidia-smi` reports CUDA 12.x) on datacenter or professional GPUs (A100, A800, A6000, L20, ...): add `-e VLLM_ENABLE_CUDA_COMPATIBILITY=1` to use the CUDA forward-compatibility libraries in the image.
- Consumer GPUs (RTX 30xx / 40xx) do not support forward compatibility and need driver 580 or newer.

### Docker Compose Sample

Note the sample below includes `LMCache`. If you do not have enough RAM or disk, you could remove the `--kv-transfer-config` and the full `LMCache` section.

```yaml
services:
  vllm:
    image: lazymio/vllm-backport:latest
    depends_on: [lmcache] # Remove this line if you remove the lmcache section below
    command:
      - deepseek-ai/DeepSeek-V4-Flash-0731
      - '--kv-transfer-config={"kv_connector":"LMCacheMPConnector","kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"127.0.0.1","lmcache.mp.port":5556}}'
      - ... (model specific commands see below)
    ports:
      - "8000:8000"
    volumes:
      - ~/.cache/huggingface:/root/.cache/huggingface
    environment:
      - HUGGING_FACE_HUB_TOKEN=${HUGGING_FACE_HUB_TOKEN:-}
      # For PP with all ranks in this container; use a reachable NIC across hosts.
      # - GLOO_SOCKET_IFNAME=lo
    ipc: host
    restart: unless-stopped
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
  lmcache:
    image: lazymio/vllm-backport:latest
    entrypoint: ["lmcache", "server"]
    command:
      - --host=127.0.0.1
      - --port=5556
      - --http-port=18556
      - --chunk-size=1024 # must be a multiple of the model's KV block size, see each model's LMCache note below
      - --separate-object-groups
      - --l1-size-gb=1024
      - --eviction-policy=LRU
      - --max-workers 16
      - --l2-adapter '{"type":"fs_native","base_path":"path/to/l2","num_workers":32,"max_capacity_gb":1024,"eviction":{"eviction_policy":"LRU","trigger_watermark":0.8,"eviction_ratio":0.2}}'
    environment:
      - PYTHONUNBUFFERED=1
      - CUDA_DEVICE_ORDER=PCI_BUS_ID
    restart: unless-stopped
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

Then:

```bash
docker compose up -d
curl http://localhost:8000/v1/models
```

## Recommend Setup

### General Tips

- `FULL_AND_PIECEWISE` captures the whole decode step — attention, MoE dispatch, NCCL all-reduce and the DSpark draft loop — into one CUDA graph. This improves decode but prefill is unchanged (compute-bound). Two prerequisites:
    - Pin NCCL with `NCCL_ALGO=Ring NCCL_PROTO=Simple` (and prefer `--disable-custom-all-reduce`). Graph replay must re-issue the exact captured collective; NCCL's size-adaptive algorithm switching is what made FULL capture "crash on Ampere" — Ampere itself is fine.
    - Bound `cudagraph_capture_sizes` as shown. FULL graphs keep private memory pools; capturing every batch size up to `--max-num-seqs` can cost >800 MB per GPU and OOM warmup at high `--gpu-memory-utilization`.
- Adjust your TP (--tensor-parallel-size), PP (--pipeline-parallel-size) and EP (--enable-expert-parallel) accordingly.
- For PP inside a single container: if decode slows sharply at long context while the GPUs sit idle, check the Gloo control plane ([#111](https://github.com/wtdcode/vllm-backport/issues/111)). Setting `GLOO_SOCKET_IFNAME=lo` in the `vllm` service's environment keeps the rank-to-rank control messages on loopback. Not every host needs it (no difference measured on our 4x A100 box with default bridge networking). For PP across hosts use an interface reachable from every host instead of `lo`.

### Model Specific setups

#### GLM-5.3-Flash (v0.11.2+)

```bash
NCCL_ALGO=Ring NCCL_PROTO=Simple
vllm serve wtdcode/GLM-5.3-Flash-AWQ-W4A16 \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name glm-5.3-flash \
  --tensor-parallel-size 4 \
  --max-model-len 524288 \
  --gpu-memory-utilization 0.92 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --disable-custom-all-reduce \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,16],"max_cudagraph_capture_size":16}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser glm45
```

- Verified with MTP-3 on 4x A100-80GB (sm80). On 8x RTX A6000 (sm86) use `--tensor-parallel-size 8` and drop `--gpu-memory-utilization` to 0.85 — with the MTP draft loaded, 0.9+ OOMs during cudagraph warmup on 48 GB cards.
- Serving directly from the Hugging Face repository ID works; no manual snapshot-path resolution is needed.
- LMCache: the unified KV block size is 1152, so `--chunk-size` must be a multiple of 1152 (use `--chunk-size 1152 --separate-object-groups`), and add `--prefix-cache-retention-interval 1152 --max-num-batched-tokens 1152` to `vllm serve` (the LMCache fork requires a recurrent-state checkpoint at every chunk boundary and rejects MTP + align mode with a larger batch budget).

#### Qwen3.8-Flash-Next (v0.9.0+)

```bash
VLLM_PLE_CPU_OFFLOAD=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
PYTORCH_CUDA_ALLOC_CONF=pinned_max_round_threshold_mb:4096
vllm serve /path/to/your/qwen3.8 \
  --host=0.0.0.0 \
  --port=19088 \
  --served-model-name=qwen3.8-flash-next \
  --tensor-parallel-size=4 \
  --enable-expert-parallel \
  --max-model-len=1000000 \
  --max-num-seqs=8 \
  --max-num-batched-tokens=2048 \
  --gpu-memory-utilization=0.9 \
  --disable-custom-all-reduce \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --hf-overrides '{"text_config": {"rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "yarn", "rope_theta": 10000000, "partial_rotary_factor": 0.25, "factor": 4.0, "original_max_position_embeddings": 262144}}}' \
  --enable-auto-tool-choice \
  --tool-call-parser=qwen3_xml \
  --reasoning-parser=qwen3 \
  --enable-prompt-tokens-details \
  --enable-prefix-caching \
  --mamba-cache-mode=align \
  --prefix-match-unit=16
```

- `VLLM_PLE_CPU_OFFLOAD=1` keeps the 51B n-gram embedding (fp8, ~51 GiB) in pinned host RAM via a separate `PleOffloadWorker` process. Without it the TP-sharded embedding adds ~12.8 GiB per GPU and KV memory goes negative on 48 GB cards.
- `PYTORCH_CUDA_ALLOC_CONF=pinned_max_round_threshold_mb:4096` stops PyTorch from rounding the pinned host allocation of the offloaded n-gram table up to the next power of two per TP rank. On 4x A100 (TP4) it lowers pinned host memory from 129.6 GiB to 98.0 GiB with the AWQ checkpoint (BF16 table); the FP8 checkpoint pins 64.4 GiB without it.
- `--enable-expert-parallel` is required, not optional: with plain TP the 640-wide expert intermediate becomes 160 per rank, which is not a multiple of the 128x128 fp8 block, and vLLM then forces the Triton fp8 MoE kernel (no fp8 tensor cores on sm86). With EP the experts stay whole and the Marlin W8A16 backend is used.
- LMCache: the unified KV block size is 800, so `--chunk-size` must be a multiple of 800 (use `--chunk-size 800 --separate-object-groups`), and add `--prefix-cache-retention-interval 800 --max-num-batched-tokens 800` to `vllm serve` (same MTP + align-mode rule as GLM-5.3-Flash).
- AWQ W4A16 ([`wtdcode/Qwen3.8-Flash-Next-AWQ-W4A16`](https://huggingface.co/wtdcode/Qwen3.8-Flash-Next-AWQ-W4A16), compressed-tensors `pack-quantized`, routed experts INT4 g128, everything else BF16): MTP speculative decoding works (the BF16 MTP draft is kept unquantized automatically). Verified on 4x A100-80GB: `VLLM_PLE_CPU_OFFLOAD=1 vllm serve wtdcode/Qwen3.8-Flash-Next-AWQ-W4A16 --tensor-parallel-size 4 --enable-expert-parallel --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' --speculative-config '{"method":"mtp","num_speculative_tokens":3}'`. This achieves up to 936 tps.
- DFlash / DFlash2 drafts (v0.14.3+): replace the MTP line with `--speculative-config '{"method":"dflash","model":"incoai/Qwen3.8-Flash-Next-DFlash2","num_speculative_tokens":7}' --block-size 864` and drop `--prefix-match-unit`. `--block-size 864` is needed for more than 4 draft tokens. On 4x A100 (TP4) against MTP-3, single stream: 354 vs 182 tok/s on predictable text, 217 vs 154 on code, no gain on prose.
- `--prefix-match-unit=16` is effectively mandatory. Prefix cache reuses whole blocks only, and this flag sets the block size; the remainder is never reused. It defaults to the mamba block size (800 here), and MTP drops one more block, so nothing under 1600 tokens can ever be reused and the hit rate reads a flat 0.0% no matter how often a prompt repeats. Setting it to 16 drops that floor to 32 tokens. The value must divide 800, so use 16 (or 25/40/50/80/100) -- 64 is rejected at startup. `--enable-mamba-fine-grained-prefix-cache` is optional on top; it only improves the worst-case hit.

#### DeepSeek V4 Flash (Preview, 0731, Vision-Exp)

```bash
vllm serve /path/to/your/deepseek \
  --tensor-parallel-size 8 \
  --max-model-len 1048576 \
  --gpu-memory-utilization 0.90 \
  --kv-cache-dtype fp8_ds_mla \
  --trust-remote-code \
  --disable-custom-all-reduce \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,16,32,64],"max_cudagraph_capture_size":64}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
  --enable-auto-tool-choice --tool-call-parser deepseek_v4 \
  --host 0.0.0.0 --port 8000 \
  --served-model-name deepseek-v4-flash
```

- Keep `num_speculative_tokens` at 5 on Ampere. Values below 5 (the checkpoint's `dspark_block_size`) are rejected, and 7 needs ~200 KB of shared memory vs the 163 KB Ampere limit (`triton OutOfResources` error). 6 does start, but draft positions past the native block are almost never accepted (3–13% in our measurements), so it only wastes draft compute — output quality and speed are the same as 5.
- Requests that set neither `thinking` nor `reasoning_effort` now get thinking mode with high effort, matching the official 0731 API mapping (`reasoning_effort: "none"` restores plain chat mode). Agentic/tool-calling clients should pass a `reasoning_effort` explicitly from the first turn of a session — sessions that run without the effort prefix gradually stop thinking and can enter self-reinforcing reasoning loops.
- `--hf-overrides '{"head_dtype": "float32"}'` once helped reduce garbage outputs by improving precisions but might be not compulsory.
- LMCache: the KV block size is 256 (DeepSeek-V4-Flash and Vision-Exp), so `--chunk-size 1024` works for all three; add `--prefix-cache-retention-interval 1024` to `vllm serve` (the LMCache fork requires a state checkpoint at every chunk boundary for the sliding-window groups).

#### DeepSeek V4.1 Flash

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
vllm serve /path/to/DeepSeek-V4.1-Flash \
  --host 0.0.0.0 --port 18005 \
  --served-model-name deepseek-v4.1-flash \
  --tensor-parallel-size 8 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.90 \
  --kv-cache-dtype fp8_ds_mla \
  --engram-config '{"cpu_offload": true}' \
  --enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[6,12,24,48,96,192,384],"max_cudagraph_capture_size":384}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"use_local_argmax_reduction":true}' \
  --tokenizer-mode deepseek_v41 \
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
```

- Expert parallel also works.
- LMCache: Note that the KV block size is 128.

#### MiMo-V2.6-Flash (v0.14.0+)

```bash
vllm serve XiaomiMiMo/MiMo-V2.6-Flash-RL \
  --served-model-name mimo-v2.6-flash \
  --tensor-parallel-size 8 \
  --trust-remote-code \
  --gpu-memory-utilization 0.92 \
  --max-model-len 262144 \
  --generation-config vllm \
  --speculative-config '{"method":"dflash","model":"/path/to/MiMo-V2.6-Flash-RL/dflash","num_speculative_tokens":7}' \
  --enable-auto-tool-choice --tool-call-parser mimo --reasoning-parser mimo
```

- Verified on 8x RTX A6000 (TP8) and 4x A100 (TP4). DFlash with 7 draft tokens accepts about 5.5 tokens per step.
- `--kv-cache-dtype fp8` (v0.14.1+) doubles the KV pool. Batch throughput is unchanged, single-stream decode is 15-25% slower below sm89.

#### MiniMax-M3.1-Flash (v0.14.0+)

```bash
vllm serve MiniMaxAI/MiniMax-M3.1-Flash \
  --served-model-name minimax-m3.1-flash \
  --tensor-parallel-size 8 \
  --block-size 128 --disable-hybrid-kv-cache-manager \
  --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype": "fp8"}' \
  --language-model-only \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.90 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"attention_backend":"TRITON_ATTN","kv_cache_dtype":"fp8","draft_sample_method":"probabilistic"}' \
  --enable-auto-tool-choice --tool-call-parser minimax_m3 --reasoning-parser minimax_m3
```

- The official checkpoint (MXFP8 dense layers, NVFP4 experts) is the only one; there is no separate FP8 weight release.
- Verified text-only on 8x RTX A6000 (TP8). Multimodal input is not verified yet.
- The fp8 KV and indexer caches need v0.14.1+. On v0.14.0 use `--kv-cache-dtype bfloat16 --attention-config '{"indexer_kv_dtype": "bf16"}'` and `"kv_cache_dtype":"bfloat16"` for the draft, which halves the KV pool.
- Use `num_speculative_tokens` 3 when aggregate throughput matters more than single-stream speed.

#### Hy4-Flash (v0.14.1+)

```bash
vllm serve tencent/Hy4-flash-FP8 \
  --served-model-name hy4-flash \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --max-num-seqs 8 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype fp8_ds_mla \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --enable-prefix-caching \
  --speculative-config '{"num_speculative_tokens":5,"method":"dfly"}' \
  --enable-auto-tool-choice --tool-call-parser hy_v4 --reasoning-parser hy_v4
```

- Verified on A100 (sm80) with TP8 and TP4. sm86/sm89 are not verified yet.
- `--enable-expert-parallel` is required. With plain TP the expert shards are not 128-aligned and startup fails; `--moe-backend marlin` also works but costs about 6 GiB more per GPU.
- The Engram tables stay in host memory (about 127 GiB).
- `fp8_ds_mla` holds 1.76x the tokens of the default BF16 cache at the same speed.
- DFly cannot be combined with a KV connector, so with LMCache drop `--speculative-config`.
- Thinking is set per request with `chat_template_kwargs: {"reasoning_effort": "high" | "no_think"}`.

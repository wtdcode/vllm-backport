# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for HY4-Flash DecodeBenchConnector and DFly synthetic acceptance."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.hy_v4.common import dfly_speculator
from vllm.v1.worker.gpu.spec_decode.dfly.config import DFlySpeculatorConfig


@pytest.mark.parametrize("method", ["standard", "synthetic"])
def test_dfly_speculator_config_allows_standard_and_synthetic(method: str):
    spec = SimpleNamespace(
        enable_adaptive_verification=False,
        rejection_sample_method=method,
    )
    DFlySpeculatorConfig.apply_options(spec)  # type: ignore[arg-type]


def test_dfly_speculator_config_rejects_unknown_rejection_method():
    spec = SimpleNamespace(
        enable_adaptive_verification=False,
        rejection_sample_method="typical_acceptance",
    )
    with pytest.raises(
        ValueError, match="DFly requires standard or synthetic target verification"
    ):
        DFlySpeculatorConfig.apply_options(spec)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("connector", "allowed"),
    [
        ("DecodeBenchConnector", True),
        ("NixlConnector", True),
        ("MooncakeConnector", True),
        ("LMCacheMPConnector", True),
        ("LMCacheConnectorV1", False),
    ],
)
def test_dfly_speculator_kv_connector_guard(monkeypatch, connector: str, allowed: bool):
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="fp8_ds_mla"),
        speculative_config=SimpleNamespace(kv_cache_dtype=None),
        kv_transfer_config=SimpleNamespace(kv_connector=connector),
        lora_config=None,
        parallel_config=SimpleNamespace(use_ubatching=False),
    )

    # Reaching DraftModelSpeculator.__init__ proves the guard passed.
    def _stop_init(self, vllm_config, device):
        raise RuntimeError("sentinel")

    monkeypatch.setattr(dfly_speculator.DraftModelSpeculator, "__init__", _stop_init)
    match = "sentinel" if allowed else "only with NixlConnector or"
    with pytest.raises((RuntimeError, ValueError), match=match):
        dfly_speculator.HYV4DFlySpeculator(
            cfg,  # type: ignore[arg-type]
            torch.device("cpu"),
        )


@pytest.mark.parametrize(
    ("connector", "logit_correction", "allowed"),
    [
        (None, False, True),
        (None, True, True),
        ("NixlConnector", False, True),
        ("LMCacheMPConnector", True, True),
        ("LMCacheMPConnector", False, False),
    ],
)
def test_dfly_lmcache_connector_needs_logit_correction_draft(
    monkeypatch, connector: str | None, logit_correction: bool, allowed: bool
):
    """LMCache hits were verified with the Hy4.1 draft (logit correction) only."""

    class _Draft:
        has_own_lm_head = True
        lm_head = object()
        config = SimpleNamespace()
        logits_processor = SimpleNamespace()
        model = SimpleNamespace(
            embed_tokens=SimpleNamespace(
                weight=SimpleNamespace(dtype=torch.bfloat16)
            ),
            logit_correction=object() if logit_correction else None,
            confidence_head=None,
        )

    # Reaching the target-reuse setup proves the guard passed.
    def _stop(*args, **kwargs):
        raise RuntimeError("sentinel")

    monkeypatch.setattr(dfly_speculator, "get_model", lambda **kwargs: _Draft())
    monkeypatch.setattr(dfly_speculator, "get_draft_load_config", lambda config: None)
    monkeypatch.setattr(
        dfly_speculator.VllmConfig,
        "get_quantization_config",
        staticmethod(lambda *args: None),
    )
    monkeypatch.setattr(
        dfly_speculator, "maybe_share_target_embed", lambda *args: None
    )
    monkeypatch.setattr(dfly_speculator, "HYV4DFlyTargetReuse", _stop)

    speculator = object.__new__(dfly_speculator.HYV4DFlySpeculator)
    speculator.draft_model_cls = _Draft  # type: ignore[misc]
    speculator.draft_model_config = SimpleNamespace()
    speculator._draft_vllm_config = SimpleNamespace(quant_config=None)
    speculator.dtype = torch.bfloat16
    speculator.enable_adaptive_verification = False
    speculator.attention_cls = object  # type: ignore[misc]
    speculator.vllm_config = SimpleNamespace(
        kv_transfer_config=(
            SimpleNamespace(kv_connector=connector) if connector else None
        ),
    )
    target = SimpleNamespace(model=SimpleNamespace())

    match = "sentinel" if allowed else "supported for Hy4.1 only"
    with pytest.raises((RuntimeError, ValueError), match=match):
        speculator.load_draft_model(target, set())  # type: ignore[arg-type]

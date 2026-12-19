# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 on pre-Hopper CUDA devices (SM8x)."""

from vllm.platforms import current_platform


def is_sm8x() -> bool:
    return current_platform.is_cuda() and not current_platform.has_device_capability(90)

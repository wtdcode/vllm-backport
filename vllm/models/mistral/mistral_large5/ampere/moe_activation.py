# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-pass CLAMPED_RELU2_NO_MUL for the unfused MoE backends (Marlin).

`apply_moe_activation` runs this activation as seven elementwise torch passes
over `[tokens * top_k, intermediate]`, which costs more than the two expert
GEMMs of a prefill step. The kernel below computes the same values.
"""

import torch

from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _clamped_relu2_round_kernel(
    x_ptr,
    out_ptr,
    num_elements,
    limit,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    # The clamp is rounded to the input dtype before squaring.
    clamped = (limit * tldevice.tanh(x / limit)).to(x_ptr.dtype.element_ty)
    relu = tl.maximum(clamped.to(tl.float32), 0.0, tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


def clamped_relu2_no_mul(
    output: torch.Tensor, input: torch.Tensor, limit: float
) -> None:
    """`output.copy_(relu((limit * tanh(input.float() / limit)).to(dtype)) ** 2)`."""
    assert input.is_contiguous() and output.is_contiguous()
    assert input.shape == output.shape and input.dtype == output.dtype
    num_elements = input.numel()
    if num_elements == 0:
        return
    block_size = 1024
    _clamped_relu2_round_kernel[(triton.cdiv(num_elements, block_size),)](
        input,
        output,
        num_elements,
        float(limit),
        BLOCK_SIZE=block_size,
        num_warps=4,
    )

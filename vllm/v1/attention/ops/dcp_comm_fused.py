# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native-BF16 DCP decode: packed weighting and fused sink/output.

No collective protocol or reduction dtype is changed. Fast paths are limited
to the verified native PyNccl reduce-scatter backend; other paths fall back.
"""

import os

import torch

from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice
from vllm.v1.attention.ops.common import cp_lse_ag_out_rs

ENABLED = (
    os.environ.get("VLLM_DCP_COMM_OPT_V1", "1") != "0"
    and os.environ.get("VLLM_DS4_COMM_OPT", "1") != "0"
)
USED = False


def eligible(
    manager,
    query,
    output,
    local_heads,
    decode_tokens,
    num_prefills,
    *,
    allow_prefill=False,
):
    if (
        not ENABLED
        or manager is None
        or (num_prefills and not allow_prefill)
        or (not num_prefills and decode_tokens != query.shape[0])
    ):
        return False
    if query.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        return False
    if query.shape[-1] != 512 or output.shape[-1] != 512 or local_heads != 8:
        return False
    if getattr(manager.combine, "func", None) is not cp_lse_ag_out_rs:
        return False
    if not manager.combine.keywords.get("is_lse_base_on_e", True):
        return False
    group = manager.group
    if group.world_size != 8:
        return False
    communicator = group.device_communicator
    nccl = getattr(communicator, "pynccl_comm", None)
    if nccl is None or nccl.disabled:
        return False
    from vllm.distributed.device_communicators.cuda_communicator import (
        should_nccl_symm_mem_ag_rs,
    )

    return not should_nccl_symm_mem_ag_rs()


@triton.jit
def _weight_head_major(
    partial,
    packed,
    lses,
    global_lse,
    in_b,
    in_h,
    in_d,
    ls_n,
    ls_b,
    ls_h,
    B: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    ds = tl.arange(0, D)
    ns = tl.arange(0, WORLD)
    # Keep the native _correct_attn_cp_out_kernel arithmetic/order exactly.
    ls = tl.load(lses + ns * ls_n + b * ls_b + h * ls_h).to(tl.float32)
    ls = tl.where((ls != ls) | (ls == float("inf")), -float("inf"), ls)
    maximum = tl.max(ls, axis=0)
    maximum = tl.where(maximum == -float("inf"), 0, maximum)
    ls -= maximum
    exponentials = tl.exp(ls)
    accumulated = tl.sum(exponentials, axis=0)
    merged = tl.log(accumulated)
    merged += maximum
    tl.store(global_lse + b * H + h, merged)
    own = tl.load(lses + RANK * ls_n + b * ls_b + h * ls_h).to(tl.float32)
    corrected = own - merged
    corrected = tl.where(
        (corrected != corrected) | (corrected == float("inf")), -float("inf"), corrected
    )
    factor = tl.exp(corrected)
    value = tl.load(partial + b * in_b + h * in_h + ds * in_d)
    value = value * factor
    value = tl.where(factor == 0.0, 0.0, value)
    # Same BF16 rounding point as native weighting, with RS-ready HBD storage.
    tl.store(packed + h * B * D + b * D + ds, value)


@triton.jit
def _sink_padded_output(
    reduced,
    global_lse,
    sink,
    output,
    rs_h,
    rs_b,
    rs_d,
    ls_b,
    ls_h,
    sink_s,
    out_b,
    out_h,
    out_d,
    LOCAL_H: tl.constexpr,
    D: tl.constexpr,
    RANK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    ds = tl.arange(0, D)
    if h < LOCAL_H:
        lse = tl.load(global_lse + b * ls_b + (RANK * LOCAL_H + h) * ls_h)
        learned_sink = tl.load(sink + h * sink_s)
        difference = lse.to(tl.float32) - learned_sink.to(tl.float32)
        # Match ATen float sigmoid, rather than approximate exp2/reciprocal.
        scale = tl.div_rn(1.0, 1.0 + libdevice.exp(-difference))
        value = tl.load(reduced + h * rs_h + b * rs_b + ds * rs_d).to(tl.float32)
        result = value * scale
    else:
        result = tl.full((D,), 0.0, tl.float32)
    tl.store(output + b * out_b + h * out_h + ds * out_d, result)


def weight_head_major(partial, gathered_lse, rank):
    world, batch, heads = gathered_lse.shape
    dim = partial.shape[-1]
    assert partial.shape == (batch, heads, dim) and dim == 512
    assert partial.dtype == torch.bfloat16 and gathered_lse.dtype == torch.float32
    packed = torch.empty(
        (heads, batch, dim), dtype=partial.dtype, device=partial.device
    )
    merged = torch.empty(
        (batch, heads), dtype=gathered_lse.dtype, device=partial.device
    )
    _weight_head_major[(batch, heads)](
        partial,
        packed,
        gathered_lse,
        merged,
        *partial.stride(),
        *gathered_lse.stride(),
        B=batch,
        H=heads,
        D=dim,
        WORLD=world,
        RANK=rank,
    )
    return packed, merged


def sink_padded_output(reduced_hbd, global_lse, sink, output, rank):
    heads, batch, dim = reduced_hbd.shape
    assert output.shape[0] == batch and output.shape[-1] == dim == 512
    assert output.shape[1] >= heads and sink.numel() >= heads
    _sink_padded_output[(batch, output.shape[1])](
        reduced_hbd,
        global_lse,
        sink,
        output,
        *reduced_hbd.stride(),
        *global_lse.stride(),
        sink.stride(0),
        *output.stride(),
        LOCAL_H=heads,
        D=dim,
        RANK=rank,
        enable_fp_fusion=False,
    )
    return output


def combine_into_output(partial, local_lse, group, sink, output):
    global USED
    USED = True
    batch, heads, dim = partial.shape
    world = group.world_size
    assert heads % world == 0 and output.shape[0] == batch
    local_lse = local_lse.contiguous()
    lses = group.all_gather(local_lse, dim=0).reshape(world, batch, heads)
    packed, merged = weight_head_major(partial, lses, group.rank_in_group)
    reduced = torch.empty(
        (heads // world, batch, dim), dtype=partial.dtype, device=partial.device
    )
    nccl = group.device_communicator.pynccl_comm
    assert nccl is not None and not nccl.disabled
    nccl.reduce_scatter(reduced, packed)
    return sink_padded_output(reduced, merged, sink, output, group.rank_in_group)

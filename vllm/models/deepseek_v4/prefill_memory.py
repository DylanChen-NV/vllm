# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in local-head buffers and packed DCP prefill merging."""

import os
from copy import deepcopy
from typing import Any

from vllm import envs
from vllm.platforms import current_platform
from vllm.v1.attention.ops import dcp_comm_fused


def prefill_memory_enabled(vllm_config: Any, memory_stage: int) -> bool:
    value = os.environ.get("VLLM_DS4_PREFILL_MEMORY_OPT", "0")
    if value not in ("0", "1"):
        raise ValueError("VLLM_DS4_PREFILL_MEMORY_OPT must be 0 or 1")
    if value == "0":
        return False
    parallel = vllm_config.parallel_config
    config = vllm_config.model_config.hf_config
    if (
        memory_stage != 2
        or not current_platform.is_cuda()
        or not envs.VLLM_BATCH_INVARIANT
        or not dcp_comm_fused.ENABLED
        or parallel.tensor_parallel_size != 8
        or parallel.decode_context_parallel_size != 8
        or parallel.dcp_comm_backend != "ag_rs"
        or parallel.cp_kv_cache_interleave_size != 1
        or config.num_attention_heads != 64
        or config.head_dim != 512
        or vllm_config.cache_config.cache_dtype not in ("fp8", "fp8_ds_mla")
    ):
        raise ValueError(
            "Prefill memory optimization requires CUDA, compact compressor stage 2, "
            "batch invariance, DCP communication fusion, TP8/DCP8 ag_rs interleave1, "
            "64 heads of dimension 512, and FP8 MLA cache"
        )
    return True


def prepare_attention_metadata(config: Any, device: Any, pool: Any) -> None:
    if (
        pool is None
        or not pool.prefill_memory_opt
        or pool.profiled_metadata is not None
    ):
        return
    from vllm.v1.core.kv_cache_utils import get_kv_cache_groups
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.attn_utils import get_kv_cache_spec, init_attn_backend

    groups = get_kv_cache_groups(config, get_kv_cache_spec(config))
    cache_config = KVCacheConfig(
        num_blocks=0, kv_cache_tensors=[], kv_cache_groups=groups
    )
    metadata = init_attn_backend(cache_config, config, device)
    # Keep the actual persistent tensors through profiling and reuse them
    # after KV sizing. Their sizes do not depend on the physical block count.
    pool.profiled_metadata = (deepcopy(cache_config.kv_cache_groups), metadata)


def initialize_attention_metadata(
    cache_config: Any, config: Any, device: Any, pool: Any
) -> Any:
    from vllm.v1.worker.gpu.attn_utils import init_attn_backend

    prepared = None if pool is None else pool.profiled_metadata
    if prepared is None:
        return init_attn_backend(cache_config, config, device)
    groups, metadata = prepared
    if cache_config.kv_cache_groups != groups:
        raise RuntimeError("KV groups changed after prefill metadata profiling")
    return metadata

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-local compressor tails and a model-wide transient workspace."""

import os
from typing import Any

import torch

from vllm.triton_utils import tl, triton

METADATA_KEY = "_ds4_compact_compressor"


def compressor_memory_stage(vllm_config: Any) -> int:
    stage = int(os.environ.get("VLLM_DS4_COMPRESSOR_MEMORY_STAGE", "0"))
    if stage not in (0, 1, 2):
        raise ValueError("VLLM_DS4_COMPRESSOR_MEMORY_STAGE must be 0, 1, or 2")
    if stage:
        if not vllm_config.use_v2_model_runner:
            raise ValueError("Compact compressor state requires Model Runner V2")
        parallel = vllm_config.parallel_config
        if (
            parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.use_ubatching
            or vllm_config.cache_config.enable_prefix_caching
            or vllm_config.speculative_config is not None
        ):
            raise ValueError(
                "Compact compressor state requires PP1/PCP1, no ubatching, "
                "prefix caching, or speculative decoding"
            )
    return stage


class CompressorWorkspace:
    tail_slots = 128

    def __init__(
        self,
        max_tokens: int,
        max_requests: int,
        max_model_len: int,
        device: str,
        stage: int,
    ) -> None:
        self.stage = stage
        self.device = device
        self.max_requests = max_requests
        self.max_tokens = max_tokens
        self.rows = max_tokens + max_requests * self.tail_slots
        self.main = torch.empty(self.rows * 2048, dtype=torch.float32, device=device)
        self.indexer = torch.empty(self.rows * 512, dtype=torch.float32, device=device)
        self.block_table = torch.empty(
            (max_requests, max_model_len), dtype=torch.int32, device=device
        )
        self.slot_mapping = torch.empty(max_tokens, dtype=torch.int64, device=device)
        self.token_to_req = torch.empty(max_tokens, dtype=torch.int32, device=device)
        self.request_indices = torch.empty(
            max_requests, dtype=torch.int64, device=device
        )
        self.valid_requests = torch.empty(max_requests, dtype=torch.bool, device=device)

    def state(self, head_dim: int, coff: int) -> torch.Tensor:
        width = 2 * coff * head_dim
        storage = self.indexer if head_dim == 128 else self.main
        return storage[: self.rows * width].view(self.rows, 1, width)

    def projection(self, num_tokens: int, head_dim: int, coff: int) -> torch.Tensor:
        return self.state(head_dim, coff)[:num_tokens, 0]

    def build_metadata(self, batch: Any, num_tokens: int, num_reqs: int) -> Any:
        from .compressor import CompressorMetadata

        model_tokens = getattr(batch, "num_tokens_after_padding", num_tokens)
        self.slot_mapping[:model_tokens].fill_(-1)
        self.token_to_req[:model_tokens].zero_()
        self.valid_requests.zero_()
        active_requests = batch.idx_mapping.numel()
        self.request_indices[:active_requests].copy_(batch.idx_mapping)
        if num_reqs > active_requests:
            self.request_indices[active_requests:num_reqs].zero_()
        _map_current_rows[
            (num_reqs, triton.cdiv(batch.num_scheduled_tokens.max(), 256))
        ](
            batch.query_start_loc,
            batch.positions,
            batch.is_padding,
            self.block_table,
            self.block_table.stride(0),
            self.slot_mapping,
            self.token_to_req,
            BLOCK=256,
        )
        _map_tail_rows[(num_reqs,)](
            batch.query_start_loc,
            batch.seq_lens,
            batch.is_padding,
            self.valid_requests,
            self.block_table,
            self.block_table.stride(0),
            model_tokens,
            TAIL=self.tail_slots,
        )
        boundary = any(
            int(start) % 128 + int(length) >= 128
            for start, length in zip(
                batch.num_computed_tokens_np[:num_reqs],
                batch.num_scheduled_tokens[:num_reqs],
            )
        )
        return CompressorMetadata(
            block_table=self.block_table,
            slot_mapping=self.slot_mapping[:model_tokens],
            block_size=1,
            token_to_req_indices=self.token_to_req[:model_tokens],
            c128_boundary=boundary,
            request_indices=self.request_indices,
            query_start_loc=batch.query_start_loc[: num_reqs + 1],
            seq_lens=batch.seq_lens[:num_reqs],
        )

    def restore(self, tail: torch.Tensor, metadata: Any, state: torch.Tensor) -> None:
        _transfer_tail[(self.max_requests, tail.shape[1])](
            tail,
            state,
            metadata.request_indices,
            self.valid_requests,
            metadata.query_start_loc,
            metadata.seq_lens,
            metadata.block_table,
            metadata.block_table.stride(0),
            tail.shape[1],
            WIDTH=tail.shape[-1],
            RESTORE=True,
        )

    def commit(self, tail: torch.Tensor, metadata: Any, state: torch.Tensor) -> None:
        _transfer_tail[(self.max_requests, tail.shape[1])](
            tail,
            state,
            metadata.request_indices,
            self.valid_requests,
            metadata.query_start_loc,
            metadata.seq_lens,
            metadata.block_table,
            metadata.block_table.stride(0),
            tail.shape[1],
            WIDTH=tail.shape[-1],
            RESTORE=False,
        )


@triton.jit
def _map_current_rows(
    query_starts,
    positions,
    is_padding,
    block_table,
    table_stride,
    slots,
    token_to_req,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(query_starts + req)
    end = tl.load(query_starts + req + 1)
    token = start + tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    exists = token < end
    valid = exists & ~tl.load(is_padding + token, exists, True)
    position = tl.load(positions + token, valid, 0)
    tl.store(block_table + req * table_stride + position, token, valid)
    tl.store(slots + token, tl.where(valid, token, -1), exists)
    tl.store(token_to_req + token, req, exists)


@triton.jit
def _map_tail_rows(
    query_starts,
    seq_lens,
    is_padding,
    valid_requests,
    block_table,
    table_stride,
    num_tokens,
    TAIL: tl.constexpr,
):
    req = tl.program_id(0)
    begin = tl.load(query_starts + req)
    end = tl.load(query_starts + req + 1)
    valid = (end > begin) & ~tl.load(is_padding + begin, end > begin, True)
    tl.store(valid_requests + req, valid)
    computed = tl.load(seq_lens + req) - (end - begin)
    position = computed - TAIL + tl.arange(0, TAIL)
    row = num_tokens + req * TAIL + position % TAIL
    tl.store(block_table + req * table_stride + position, row, valid & (position >= 0))


@triton.jit
def _transfer_tail(
    tail,
    state,
    request_indices,
    valid_requests,
    query_starts,
    seq_lens,
    block_table,
    table_stride,
    window,
    WIDTH: tl.constexpr,
    RESTORE: tl.constexpr,
):
    req = tl.program_id(0)
    row = tl.program_id(1)
    if not tl.load(valid_requests + req):
        return
    slot = tl.load(request_indices + req)
    end = tl.load(seq_lens + req)
    if RESTORE:
        end -= tl.load(query_starts + req + 1) - tl.load(query_starts + req)
    position = end - window + row
    if position >= 0:
        physical = tl.load(block_table + req * table_stride + position)
        column = tl.arange(0, WIDTH)
        tail_ptr = tail + (slot * window + position % window) * WIDTH + column
        state_ptr = state + physical * WIDTH + column
        if RESTORE:
            values = tl.load(tail_ptr)
            tl.store(state_ptr, values)
        else:
            values = tl.load(state_ptr)
            tl.store(tail_ptr, values)

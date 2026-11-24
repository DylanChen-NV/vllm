# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-wide transient FP32 state with prefix-compatible paged tails."""

import os
from dataclasses import dataclass
from typing import Any

import torch

from vllm.triton_utils import tl, triton

METADATA_KEY = "_ds4_compact_compressor"


def compressor_memory_stage(config: Any) -> int:
    stage = int(os.environ.get("VLLM_DS4_COMPRESSOR_MEMORY_STAGE", "0"))
    if stage not in (0, 1, 2):
        raise ValueError("VLLM_DS4_COMPRESSOR_MEMORY_STAGE must be 0, 1, or 2")
    if stage and (
        not config.use_v2_model_runner
        or config.parallel_config.pipeline_parallel_size != 1
        or config.parallel_config.prefill_context_parallel_size != 1
        or config.parallel_config.use_ubatching
        or config.speculative_config is not None
        or config.kv_transfer_config is not None
    ):
        raise NotImplementedError(
            "Shared DSv4 compressor state requires V2, PP-local batches, "
            "no PCP/ubatching/speculation/KV transfer"
        )
    return stage


@dataclass
class WorkspaceMetadata:
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req_indices: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    valid_requests: torch.Tensor
    block_size: int = 1
    c128_boundary: None = None
    num_decode_tokens: None = None


class CompressorWorkspace:
    tail_slots = 128

    def __init__(
        self,
        max_tokens: int,
        max_requests: int,
        max_model_len: int,
        device: str,
        stage: int,
    ):
        self.stage = stage
        self.max_tokens = max_tokens
        self.max_requests = max_requests
        self.rows = max_tokens + max_requests * self.tail_slots
        self.main = torch.empty(self.rows * 2048, dtype=torch.float32, device=device)
        self.indexer = torch.empty(self.rows * 512, dtype=torch.float32, device=device)
        self.block_table = torch.empty(
            (max_requests, max_model_len), dtype=torch.int32, device=device
        )
        self.slot_mapping = torch.empty(max_tokens, dtype=torch.int64, device=device)
        self.token_to_req = torch.empty(max_tokens, dtype=torch.int32, device=device)
        self.valid_requests = torch.empty(max_requests, dtype=torch.bool, device=device)

    def state(self, head_dim: int, coff: int) -> torch.Tensor:
        width = 2 * coff * head_dim
        storage = self.indexer if head_dim == 128 else self.main
        return storage[: self.rows * width].view(self.rows, 1, width)

    def projection(self, num_tokens: int, head_dim: int, coff: int) -> torch.Tensor:
        return self.state(head_dim, coff)[:num_tokens, 0]

    def build_metadata(
        self, batch: Any, num_tokens: int, num_reqs: int
    ) -> WorkspaceMetadata:
        model_tokens = batch.num_tokens_after_padding
        self.slot_mapping[:model_tokens].fill_(-1)
        self.token_to_req[:model_tokens].zero_()
        self.valid_requests.zero_()
        _map_current_rows[
            (num_reqs, triton.cdiv(int(batch.num_scheduled_tokens.max()), 256))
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
        return WorkspaceMetadata(
            block_table=self.block_table,
            slot_mapping=self.slot_mapping[:model_tokens],
            token_to_req_indices=self.token_to_req[:model_tokens],
            query_start_loc=batch.query_start_loc[: num_reqs + 1],
            seq_lens=batch.seq_lens[:num_reqs],
            valid_requests=self.valid_requests,
        )

    def restore(
        self,
        paged: torch.Tensor,
        persistent_metadata: Any,
        metadata: WorkspaceMetadata,
        state: torch.Tensor,
        window: int,
        compress_ratio: int,
    ) -> None:
        _restore_paged_tail[(metadata.seq_lens.numel(),)](
            paged,
            paged.stride(0),
            paged.stride(1),
            persistent_metadata.block_table,
            persistent_metadata.block_table.stride(0),
            persistent_metadata.block_size,
            metadata.query_start_loc,
            metadata.seq_lens,
            metadata.valid_requests,
            metadata.block_table,
            metadata.block_table.stride(0),
            state,
            WINDOW=window,
            COMPRESS_RATIO=compress_ratio,
            WIDTH=state.shape[-1],
        )

    def commit(
        self,
        paged: torch.Tensor,
        persistent_metadata: Any,
        metadata: WorkspaceMetadata,
        state: torch.Tensor,
    ) -> None:
        _commit_paged_rows[(persistent_metadata.slot_mapping.numel(),)](
            state,
            paged,
            paged.stride(0),
            paged.stride(1),
            persistent_metadata.slot_mapping,
            metadata.slot_mapping,
            persistent_metadata.block_size,
            WIDTH=state.shape[-1],
        )


@triton.jit
def _map_current_rows(
    query_starts,
    positions,
    is_padding,
    table,
    table_stride,
    slots,
    token_to_req,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    begin = tl.load(query_starts + req)
    end = tl.load(query_starts + req + 1)
    token = begin + tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    exists = token < end
    valid = exists & ~tl.load(is_padding + token, exists, True)
    position = tl.load(positions + token, valid, 0)
    tl.store(table + req * table_stride + position, token, valid)
    tl.store(slots + token, tl.where(valid, token, -1), exists)
    tl.store(token_to_req + token, req, exists)


@triton.jit
def _map_tail_rows(
    query_starts,
    seq_lens,
    is_padding,
    valid_requests,
    table,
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
    tl.store(table + req * table_stride + position, row, valid & (position >= 0))


@triton.jit
def _restore_paged_tail(
    paged,
    stride0,
    stride1,
    persistent_table,
    persistent_table_stride,
    persistent_block_size,
    query_starts,
    seq_lens,
    valid_requests,
    table,
    table_stride,
    state,
    WINDOW: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    WIDTH: tl.constexpr,
):
    req = tl.program_id(0)
    if not tl.load(valid_requests + req):
        return
    query_len = tl.load(query_starts + req + 1) - tl.load(query_starts + req)
    start = tl.load(seq_lens + req) - query_len
    if (start + query_len) // COMPRESS_RATIO == start // COMPRESS_RATIO:
        return
    for offset in range(WINDOW):
        position = start - WINDOW + offset
        if position >= 0:
            block = tl.load(
                persistent_table
                + req * persistent_table_stride
                + position // persistent_block_size
            ).to(tl.int64)
            # Packed pools stride across every layer's page tuple.  The
            # element offset exceeds int32 well before the pool fills.
            row = tl.load(table + req * table_stride + position)
            columns = tl.arange(0, WIDTH)
            values = tl.load(
                paged
                + block * stride0
                + position % persistent_block_size * stride1
                + columns,
                block > 0,
                other=0,
            )
            tl.store(state + row * WIDTH + columns, values)


@triton.jit
def _commit_paged_rows(
    state, paged, stride0, stride1, slots, valid_slots, block_size, WIDTH: tl.constexpr
):
    token = tl.program_id(0)
    slot = tl.load(slots + token)
    block = slot // block_size
    if tl.load(valid_slots + token) >= 0 and slot >= 0 and block > 0:
        columns = tl.arange(0, WIDTH)
        values = tl.load(state + token * WIDTH + columns)
        tl.store(
            paged + block * stride0 + slot % block_size * stride1 + columns, values
        )

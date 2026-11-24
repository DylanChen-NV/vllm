# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse persistent compressor tails; batch activations live in a workspace."""

from collections.abc import Sequence

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import SlidingWindowMLASpec
from vllm.v1.request import Request


class CompressorStateManager(SlidingWindowManager):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.dcp_world_size == self.pcp_world_size == 1
        if self.enable_caching:
            spec = self.kv_cache_spec
            assert isinstance(spec, SlidingWindowMLASpec)
            assert spec.compressor_checkpoint_interval == self.scheduler_block_size, (
                "Compressor checkpoints must use the scheduler's prefix-hit alignment"
            )
        self._resident: dict[str, set[int]] = {}
        self._cache_requests: dict[str, tuple[Request, int | None]] = {}

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
    ) -> None:
        self._cache_requests[request.request_id] = (request, retention_interval)
        # Ordinary KV can be consumed after its store in the same forward.
        # Compressor tails are restored before that store, so a new request
        # must not hit a checkpoint whose producing batch is still in flight.
        ready = max(0, request.num_computed_tokens - request.num_in_flight_tokens)
        ready = ready // self.scheduler_block_size * self.scheduler_block_size
        super().cache_blocks(request, min(num_tokens, ready), retention_interval)

    def _publish_ready(self, request_id: str) -> None:
        pending = self._cache_requests.get(request_id)
        if pending is not None:
            request, retention_interval = pending
            self.cache_blocks(request, request.num_computed_tokens, retention_interval)

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        # Publish completed checkpoints before returning their pages to the
        # free queue. Unreferenced cached pages then follow native eviction.
        self._publish_ready(request_id)
        super().remove_skipped_blocks(
            request_id, processed_computed_tokens, num_prompt_tokens
        )

    def _required_indices(self, begin: int, end: int) -> set[int]:
        needed: set[int] = set()
        window = self.sliding_window - 1

        def keep_tail(boundary: int) -> None:
            if boundary > 0:
                needed.update(
                    range(
                        max(0, boundary - window) // self.block_size,
                        cdiv(boundary, self.block_size),
                    )
                )

        if self.enable_caching:
            first = (begin // self.scheduler_block_size + 1) * self.scheduler_block_size
            for boundary in range(first, end + 1, self.scheduler_block_size):
                keep_tail(boundary)
        keep_tail(end)
        return needed

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        assert num_external_computed_tokens == 0, (
            "Compact state does not support KV transfer"
        )
        super().add_local_computed_blocks(
            request_id, new_computed_blocks, num_local_computed_tokens, 0
        )
        self._resident[request_id] = {
            i
            for i, block in enumerate(self.req_to_blocks[request_id])
            if not block.is_null
        }

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
    ) -> int:
        assert num_tokens == num_tokens_main_model, (
            "Compact state requires no speculation"
        )
        current = self.req_to_blocks.get(request_id, ())
        skipped = self.get_num_skipped_tokens(total_computed_tokens) // self.block_size
        prefix = new_computed_blocks[max(0, skipped - len(current)) :]
        evictable = self._get_num_evictable_blocks(prefix)
        if apply_admission_cap:
            assert self._max_admission_blocks_per_request is not None
            held = len(self._resident.get(request_id, ()))
            held += sum(not block.is_null for block in prefix)
            return max(self._max_admission_blocks_per_request - held, 0) + evictable
        existing = {i for i in self._resident.get(request_id, ())}
        existing.update(
            len(current) + i
            for i, block in enumerate(new_computed_blocks)
            if len(current) + i >= skipped and not block.is_null
        )
        begin = max(len(current), skipped + len(prefix)) * self.block_size
        needed = self._required_indices(begin, num_tokens)
        return len(needed - existing) + evictable

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
    ) -> list[KVCacheBlock]:
        assert num_tokens == num_tokens_main_model
        assert request_id not in self._partial_hit_reqs
        blocks = self.req_to_blocks[request_id]
        previous_len = len(blocks)
        resident = self._resident.setdefault(request_id, set())
        needed = self._required_indices(previous_len * self.block_size, num_tokens)
        missing = sorted(needed - resident)
        assert all(index >= previous_len for index in missing), (
            "Compact compressor attempted to refill a historical null slot"
        )
        physical = self.block_pool.get_new_blocks(len(missing))
        blocks.extend(
            [self._null_block]
            * max(cdiv(num_tokens, self.block_size) - previous_len, 0)
        )
        for index, block in zip(missing, physical):
            blocks[index] = block
            resident.add(index)
        if self._record_new_block_ids:
            self.new_block_ids.extend(block.block_id for block in physical)
        # Workers need the logical append (including null gaps), whereas pool
        # accounting above counts physical pages only.
        return blocks[previous_len:]

    def _remove_blocks_in_range(
        self,
        request_id: str,
        first_block: int,
        last_block: int,
    ) -> None:
        resident = self._resident.get(request_id)
        if not resident:
            return
        indices = sorted(
            (i for i in resident if first_block <= i < last_block), reverse=True
        )
        blocks = self.req_to_blocks[request_id]
        freed = [blocks[index] for index in indices]
        for index in indices:
            blocks[index] = self._null_block
            resident.remove(index)
        if freed:
            self.block_pool.free_blocks(freed)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._publish_ready(request_id)
        self._cache_requests.pop(request_id, None)
        self._resident.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)

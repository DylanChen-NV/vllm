#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the installed release and inspect actual inference workers."""

import argparse
import ctypes
import hashlib
import json
import os
import sysconfig
from pathlib import Path
from typing import Any

import regex as re

NATIVE_FILES = {
    "libdcp_direct_ll.so",
    "libdcp_nccl_config.so",
    "libdcp_shared_ar.so",
    "libds4n.so.2",
}
EXPECTED_COMMIT_ENV = "VLLM_DS4_RELEASE_EXPECTED_COMMIT"


def verify_installation(
    expected_commit: str,
    *,
    package_root: Path | None = None,
    load_native: bool = False,
) -> dict[str, Any]:
    """Verify installed manifests and bytes against an explicit release commit."""
    if not re.fullmatch(r"[0-9a-f]{40}", expected_commit):
        raise ValueError("An explicit full release commit is required")
    if package_root is None:
        import vllm

        package_root = Path(vllm.__file__).resolve().parent
        installed_root = Path(sysconfig.get_path("purelib")) / "vllm"
        if package_root != installed_root.resolve():
            raise ValueError(
                "vLLM was imported outside site-packages; run outside the "
                "checkout and remove the checkout root from PYTHONPATH"
            )
    native_root = package_root / "_ds4_comm_v3"
    source = json.loads((native_root / "source_manifest.json").read_text())
    native = json.loads((native_root / "runtime_manifest.json").read_text())
    if any(m["source_commit"] != expected_commit for m in (source, native)):
        raise ValueError("Installed source/native commit differs from release")
    if set(native["files"]) != NATIVE_FILES:
        raise ValueError("Incomplete native library manifest")
    for name, record in source["files"].items():
        if (
            hashlib.sha256((package_root / name).read_bytes()).hexdigest()
            != (record["sha256"])
        ):
            raise ValueError("Installed source checksum mismatch: " + name)
    for name, expected in native["files"].items():
        path = native_root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Native checksum mismatch: " + name)
        if load_native:
            ctypes.CDLL(str(path))
    return {
        "status": "DS4_INSTALLED_RELEASE_PASS",
        "vllm_root": str(package_root),
        "source_commit": expected_commit,
        "source_files_checked": len(source["files"]),
        "native_files": native["files"],
        "native_load_checked": load_native,
    }


def describe_worker(
    worker: Any, *, rank: int, tp_size: int, dcp_size: int, ep_size: int
) -> dict[str, Any]:
    """Read cache specs and deduplicated storages without changing execution."""
    runner = worker.model_runner
    config = runner.vllm_config
    paged: dict[int, int] = {}
    tails: dict[int, int] = {}
    workspace: dict[int, int] = {}
    paged_state_view_bytes = 0
    layers = []
    for name, layer in config.compilation_config.static_forward_context.items():
        tensor = getattr(layer, "kv_cache", None)
        if not callable(getattr(tensor, "untyped_storage", None)):
            continue
        if not tensor.numel():
            continue
        storage = tensor.untyped_storage()
        compact = getattr(layer, "compact_workspace", None)
        spec = layer.get_kv_cache_spec(config)
        paged_state = compact is not None and getattr(
            spec, "compressor_workspace", False
        )
        target = tails if compact is not None and not paged_state else paged
        target[storage.data_ptr()] = storage.nbytes()
        if paged_state:
            paged_state_view_bytes += tensor.numel() * tensor.element_size()
        replicated = compact is not None or getattr(spec, "dcp_replicated", False)
        if compact is not None:
            for field in (
                "main",
                "indexer",
                "block_table",
                "slot_mapping",
                "token_to_req",
                "request_indices",
                "valid_requests",
            ):
                value = getattr(compact, field, None)
                if value is None:
                    continue
                backing = value.untyped_storage()
                workspace[backing.data_ptr()] = backing.nbytes()
        layers.append(
            {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "storage_bytes": storage.nbytes(),
                "spec": type(spec).__name__ if spec is not None else None,
                "compress_ratio": getattr(spec, "compress_ratio", None),
                "compact_tail": compact is not None,
                "paged_compressor_state": paged_state,
                "effective_dcp_divisor": 1 if replicated else dcp_size,
            }
        )
    scratch = {}
    reused = []
    for module in runner.model.modules():
        pool = getattr(module, "eager_scratch_pool", None)
        tensor = getattr(pool, "_q", None)
        if tensor is not None:
            scratch[tensor.data_ptr()] = list(tensor.shape)
        prepared = getattr(pool, "profiled_metadata", None)
        if prepared is not None:
            reused.append(runner.attn_groups is prepared[1][0])
    return {
        "rank": rank,
        "tensor_parallel_size": tp_size,
        "decode_context_parallel_size": dcp_size,
        "expert_parallel_size": ep_size,
        "max_model_len": config.model_config.max_model_len,
        "max_num_seqs": config.scheduler_config.max_num_seqs,
        "max_num_batched_tokens": config.scheduler_config.max_num_batched_tokens,
        "prefix_caching_enabled": getattr(
            getattr(config, "cache_config", None), "enable_prefix_caching", None
        ),
        "cudagraph_mode": getattr(
            getattr(config.compilation_config, "cudagraph_mode", None), "name", None
        ),
        "requested_memory_stage": os.environ.get(
            "VLLM_DS4_COMPRESSOR_MEMORY_STAGE", "0"
        ),
        "requested_prefill_opt": os.environ.get("VLLM_DS4_PREFILL_MEMORY_OPT", "0"),
        "paged_cache_storage_bytes": sum(paged.values()),
        "compressor_tail_bytes": sum(tails.values()),
        "paged_compressor_state_view_bytes": paged_state_view_bytes,
        "compressor_workspace_bytes": sum(workspace.values()),
        "local_q_shapes": list(scratch.values()),
        "profiled_metadata_reused": all(reused) if reused else None,
        "layers": layers,
    }


class DS4ReleaseAuditExtension:
    """Optional read-only RPC extension for an inference worker."""

    model_runner: Any

    def ds4_release_audit(self) -> dict[str, Any]:
        from vllm.distributed import (
            get_dcp_group,
            get_ep_group,
            get_tp_group,
            get_world_group,
        )

        installed = verify_installation(os.environ.get(EXPECTED_COMMIT_ENV, ""))
        config = self.model_runner.vllm_config
        state = describe_worker(
            self,
            rank=get_world_group().rank_in_group,
            tp_size=get_tp_group().world_size,
            dcp_size=get_dcp_group().world_size,
            ep_size=get_ep_group().world_size
            if config.parallel_config.enable_expert_parallel
            else 1,
        )
        state["installation"] = installed
        from vllm.distributed.device_communicators.ds4_collectives import runtime_state

        state["communication"] = runtime_state()
        native_root = Path(installed["vllm_root"]) / "_ds4_comm_v3"
        state["loaded_native_paths"] = sorted(
            {
                line.split()[-1]
                for line in Path("/proc/self/maps").read_text().splitlines()
                if str(native_root) in line and ".so" in line
            }
        )
        return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expected-commit", default=os.environ.get(EXPECTED_COMMIT_ENV)
    )
    parser.add_argument("--load-native", action="store_true")
    args = parser.parse_args()
    if not args.expected_commit:
        parser.error(
            "--expected-commit or VLLM_DS4_RELEASE_EXPECTED_COMMIT is required"
        )
    print(
        json.dumps(
            verify_installation(args.expected_commit, load_native=args.load_native),
            indent=2,
        )
    )

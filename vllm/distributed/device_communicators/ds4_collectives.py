# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSV4 fixed-order TP AllReduce and DCP direct-LL collectives.

Called from installed communicator source; no worker extension is required.
Contexts are collectively created before warmup/capture, never on first use.
"""

import ctypes
import hashlib
import json
import os
import socket
import threading
import weakref
from collections import Counter
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist

from vllm.logger import init_logger

logger = init_logger(__name__)

ROOT = Path(__file__).resolve().parents[2] / "_ds4_comm_v3"
_LOCK = threading.RLock()
_LIBS = {}
_INIT = None
_CONFIG = None
_ROUTES: weakref.WeakSet["Routes"] = weakref.WeakSet()
_AR = {1: (1, 128), 2: (4, 128), 4: (8, 256), 8: (16, 128), 16: (8, 256)}


def enabled():
    if os.environ.get("VLLM_DS4_COMM_OPT", "1") == "0":
        return False
    if os.environ.get("VLLM_BATCH_INVARIANT", "0") != "1":
        return False
    config = _CONFIG
    if config is None:
        from vllm.config import get_current_vllm_config

        try:
            config = get_current_vllm_config()
        except (AssertionError, RuntimeError):
            return False
    model = getattr(config, "model_config", None)
    hf = getattr(model, "hf_config", None)
    if not str(getattr(hf, "model_type", "")).startswith("deepseek_v4"):
        return False
    parallel = config.parallel_config
    return (
        parallel.tensor_parallel_size == 8
        and parallel.decode_context_parallel_size in (1, 8)
        and getattr(parallel, "prefill_context_parallel_size", 1) == 1
        and getattr(parallel, "cp_kv_cache_interleave_size", 1) == 1
        and not config.cache_config.enable_prefix_caching
        and getattr(config, "speculative_config", None) is None
    )


def configure(config):
    global _CONFIG
    _CONFIG = config


def after_batch_invariance():
    if enabled():
        # Public per-comm min/maxCTAs replaces these global caps, as validated.
        for key in (
            "NCCL_MIN_NCHANNELS",
            "NCCL_MAX_NCHANNELS",
            "NCCL_MIN_NRINGS",
            "NCCL_MAX_NRINGS",
            "NCCL_MIN_CTAS",
            "NCCL_MAX_CTAS",
        ):
            os.environ.pop(key, None)


def _library(name):
    with _LOCK:
        if name not in _LIBS:
            manifest = json.loads((ROOT / "runtime_manifest.json").read_text())
            path = ROOT / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"][name]:
                raise RuntimeError("DSV4 runtime library checksum mismatch: " + name)
            # Private SONAME + deep binding keeps the native/custom handle ABI
            # identical even if PyTorch has already loaded another NCCL build.
            _LIBS[name] = ctypes.CDLL(str(path), mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
            logger.info_once(
                "DSV4 collectives source=%s NCCL=%s runtime=%s",
                manifest.get("source_commit", "frozen-v3"),
                manifest["nccl_version"],
                ROOT,
            )
        return _LIBS[name]


def select_nccl_library(original):
    if not enabled():
        return original
    library = _library("libds4n.so.2")
    version = ctypes.c_int()
    if library.ncclGetVersion(ctypes.byref(version)) != 0 or version.value != 22907:
        raise RuntimeError("DSV4 v3 requires its bundled NCCL2.29.7")
    return str(ROOT / "libds4n.so.2")


def configured_init_rank(native, world_size, unique_id, rank):
    if _INIT is None or world_size != 8:
        return None
    library = _library("libdcp_nccl_config.so")
    _same_nccl(library, native)
    library.dcc_create.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    library.dcc_create.restype = ctypes.c_int
    result = ctypes.c_void_p()
    native.NCCL_CHECK(
        library.dcc_create(
            ctypes.byref(result),
            world_size,
            ctypes.byref(unique_id),
            rank,
            _INIT["ctas"],
        )
    )
    return result


def _same_nccl(library, native):
    actual = ctypes.cast(library.ncclAllReduce, ctypes.c_void_p).value
    expected = ctypes.cast(native.lib.ncclAllReduce, ctypes.c_void_p).value
    if actual != expected:
        raise RuntimeError("DSV4 native/custom NCCL instance mismatch")


def create_communicator(group, device, name, world_size):
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    global _INIT
    eligible = enabled() and world_size == 8 and isinstance(group, dist.ProcessGroup)
    if eligible:
        peers: list[Any] = [None] * 8
        dist.all_gather_object(
            peers,
            (socket.gethostname(), torch.cuda.get_device_name(device)),
            group=group,
        )
        eligible = len({host for host, _ in peers}) == 1 and all(
            "H100" in model for _, model in peers
        )
    if not eligible:
        return PyNcclCommunicator(group=group, device=device)
    dcp = name == "dcp" or name.startswith("dcp:")
    with _LOCK:
        previous, protocol = _INIT, os.environ.get("NCCL_PROTO")
        _INIT = {"ctas": 8 if dcp else 1}
        if dcp:
            os.environ["NCCL_PROTO"] = "Simple;allgather:LL;reducescatter:LL"
        try:
            comm = PyNcclCommunicator(group=group, device=device)
            if comm.available and not comm.disabled and (dcp or name.startswith("tp:")):
                routes = Routes(comm, group, name, dcp)
                comm._ds4_collectives = routes
                _ROUTES.add(routes)
            return comm
        finally:
            _INIT = previous
            if protocol is None:
                os.environ.pop("NCCL_PROTO", None)
            else:
                os.environ["NCCL_PROTO"] = protocol


def _check(code):
    if code:
        raise RuntimeError(f"DSV4 collective status {code}")


class Context:
    def __init__(self, comm, group, size, blocks, threads, kind):
        self.kind, self.size = kind, size
        self.library = _library(
            "libdcp_shared_ar.so" if kind == "ar" else "libdcp_direct_ll.so"
        )
        _same_nccl(self.library, comm.nccl)
        self.context = ctypes.c_uint64()
        self.shard = None
        self.storage = None
        if kind == "ar":
            self.library.sar_create.argtypes = [
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
            ]
            self.library.sar_launch.argtypes = [ctypes.c_uint64] * 5 + [ctypes.c_int]
            self.library.sar_destroy.argtypes = [ctypes.c_uint64]
            self.storage = torch.full(
                (size // 8 + 512,), 0xA5, dtype=torch.uint8, device=comm.device
            )
            self.shard = self.storage[256:-256].view(torch.bfloat16)
            _check(
                self.library.sar_create(
                    ctypes.byref(self.context), comm.comm, size, blocks, threads
                )
            )
        else:
            self.library.dcl_create.argtypes = [
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint64,
            ]
            self.library.dcl_launch.argtypes = [ctypes.c_uint64] * 4
            self.library.dcl_destroy.argtypes = [ctypes.c_uint64]
            ring_order = sum(rank << (8 * rank) for rank in range(8))
            _check(
                self.library.dcl_create(
                    ctypes.byref(self.context),
                    comm.comm,
                    size,
                    int(kind == "rs"),
                    blocks,
                    threads,
                    ring_order,
                )
            )
        self.grid, self.threads, self.closed = blocks, threads, False
        torch.accelerator.synchronize(comm.device)
        dist.barrier(group=group)

    def launch(self, a, output):
        stream = torch.cuda.current_stream(a.device).cuda_stream
        if self.kind == "ar":
            _check(
                self.library.sar_launch(
                    self.context,
                    a.data_ptr(),
                    output.data_ptr(),
                    cast(torch.Tensor, self.shard).data_ptr(),
                    stream,
                    1,
                )
            )
        else:
            _check(
                self.library.dcl_launch(
                    self.context, a.data_ptr(), output.data_ptr(), stream
                )
            )

    def close(self):
        if not self.closed:
            fn = (
                self.library.sar_destroy
                if self.kind == "ar"
                else self.library.dcl_destroy
            )
            _check(fn(self.context))
            self.closed = True
            self.shard = self.storage = None

    def check(self):
        if self.storage is not None and (
            not bool(self.storage[:256].eq(0xA5).all())
            or not bool(self.storage[-256:].eq(0xA5).all())
        ):
            raise RuntimeError("DSV4 AllReduce shard guard corruption")


class Routes:
    def __init__(self, comm, group, name, dcp):
        self.comm, self.name, self.dcp = comm, name, dcp
        self.owners: dict[tuple[str | None, int | None], Context] = {}
        self.calls: Counter[str] = Counter()
        self.fallbacks: Counter[str] = Counter()
        if dcp:
            for batch in (1, 2, 4, 8, 16):
                for role, kind, per_batch in (
                    ("q_ag", "ag", 8192),
                    ("lse_ag", "ag", 256),
                    ("indexer_ag", "ag", 4096),
                    ("output_rs", "rs", 65536),
                ):
                    if role == "output_rs" and batch == 16:
                        continue
                    blocks, threads = {
                        "lse_ag": (4, 64),
                        "indexer_ag": (16, 256),
                        "output_rs": (32, 128),
                    }.get(role, (32, 128))
                    if role == "q_ag":
                        blocks, threads = (
                            (16, 256)
                            if batch <= 2
                            else ((32, 256) if batch >= 8 else (32, 128))
                        )
                    self.owners[role, batch] = Context(
                        comm, group, per_batch * batch, blocks, threads, kind
                    )
        else:
            for batch, (blocks, threads) in _AR.items():
                self.owners["ar", batch] = Context(
                    comm, group, batch * 8192, blocks, threads, "ar"
                )

    def all_reduce(self, a, output, op, stream):
        batch = int(a.shape[0]) if a.ndim == 2 and a.shape[1] == 4096 else 0
        self.calls[f"ar/BS{batch}"] += 1
        owner = self.owners.get(("ar", batch))
        if (
            owner is None
            or op != dist.ReduceOp.SUM
            or stream is not None
            or a.dtype != torch.bfloat16
            or not self._eligible(a, output, a.nbytes)
        ):
            self.fallbacks[f"ar/BS{batch}"] += 1
            return None
        if (
            output is not None
            and output.data_ptr() != a.data_ptr()
            and max(a.data_ptr(), output.data_ptr())
            < min(a.data_ptr() + a.nbytes, output.data_ptr() + output.nbytes)
        ):
            self.fallbacks[f"ar/BS{batch}"] += 1
            return None
        if output is None:
            output = torch.empty_like(a)
        owner.launch(a, output)
        return output

    def transfer(self, output, a, kind, op=None, stream=None):
        role, batch = None, None
        if self.dcp:
            if kind == "rs" and a.dtype == torch.bfloat16 and a.nbytes % 65536 == 0:
                role, batch = "output_rs", a.nbytes // 65536
            elif kind == "ag":
                if (
                    a.dtype == torch.bfloat16
                    and a.ndim == 3
                    and tuple(a.shape[1:]) == (8, 512)
                ):
                    role, batch = "q_ag", int(a.shape[0])
                elif a.dtype == torch.float32 and a.ndim == 2 and a.shape[-1] == 64:
                    role, batch = "lse_ag", int(a.shape[0])
                elif (
                    a.dtype == torch.float32
                    and a.ndim == 3
                    and tuple(a.shape[1:]) == (512, 2)
                ):
                    role, batch = "indexer_ag", int(a.shape[0])
        key = "{}/BS{}".format(role or kind, batch)
        self.calls[key] += 1
        owner = self.owners.get((role, batch))
        output_bytes = a.nbytes * 8 if kind == "ag" else a.nbytes // 8
        if (
            owner is None
            or stream is not None
            or (kind == "rs" and op != dist.ReduceOp.SUM)
            or not self._eligible(a, output, output_bytes)
            or output is None
            or max(a.data_ptr(), output.data_ptr())
            < min(a.data_ptr() + a.nbytes, output.data_ptr() + output.nbytes)
        ):
            self.fallbacks[key] += 1
            return False
        owner.launch(a, output)
        return True

    def _eligible(self, a, output, output_bytes):
        if a.device != self.comm.device or not a.is_contiguous() or a.data_ptr() % 8:
            return False
        return output is None or (
            output.device == a.device
            and output.dtype == a.dtype
            and output.is_contiguous()
            and output.nbytes == output_bytes
            and output.data_ptr() % 8 == 0
        )

    def state(self):
        return {
            "name": self.name,
            "dcp": self.dcp,
            "calls": dict(self.calls),
            "fallbacks": dict(self.fallbacks),
            "contexts": len(self.owners),
            "nccl_library": str(self.comm.nccl.lib._name),
            "nccl_version": self.comm.nccl_version,
            "closed": all(c.closed for c in self.owners.values()),
            "count_scope": "Host dispatch/capture only; not CUDA Graph replay counts",
        }


def release_communicator(comm):
    routes = getattr(comm, "_ds4_collectives", None)
    if routes is not None:
        for owner in routes.owners.values():
            owner.close()
        comm._ds4_collectives = None


def runtime_state():
    for routes in list(_ROUTES):
        torch.accelerator.synchronize(routes.comm.device)
        for owner in routes.owners.values():
            owner.check()
    return {
        "release_id": "deepseek-v4-c4-c128-dcp-all-v3",
        "enabled": enabled(),
        "routes": [routes.state() for routes in list(_ROUTES)],
        "guards_pass": True,
        "module_file": __file__,
        "runtime_root": str(ROOT),
        "source_commit": json.loads((ROOT / "runtime_manifest.json").read_text()).get(
            "source_commit"
        ),
    }

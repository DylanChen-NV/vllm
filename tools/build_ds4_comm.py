#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build DSV4 collectives and install a pinned private NCCL beside them."""

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import regex as re

ROOT = Path(__file__).resolve().parents[1]
LIBRARIES = (
    "libdcp_direct_ll.so",
    "libdcp_shared_ar.so",
    "libdcp_nccl_config.so",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def elf_sections(data):
    """Read ELF64 section offsets without changing executable contents."""
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError("Expected a little-endian ELF64 library")
    offset = struct.unpack_from("<Q", data, 40)[0]
    stride, count, strings = struct.unpack_from("<HHH", data, 58)
    headers = [
        struct.unpack_from("<IIQQQQIIQQ", data, offset + i * stride)
        for i in range(count)
    ]
    names = data[headers[strings][4] : headers[strings][4] + headers[strings][5]]
    return {
        names[header[0] :].split(b"\0", 1)[0].decode(): header for header in headers
    }


def private_nccl_link(data):
    """Rename NCCL SONAME/DT_NEEDED while retaining every GPU code section."""
    sections = elf_sections(data)
    offset, size = sections[".dynstr"][4:6]
    strings = data[offset : offset + size]
    old, new = b"libnccl.so.2\0", b"libds4n.so.2\0"
    if strings.count(old) != 1:
        raise ValueError("Expected exactly one original NCCL dynamic name")
    result = data[:offset] + strings.replace(old, new) + data[offset + size :]
    checked = {}
    for name, header in sections.items():
        if header[2] & 4 or name.startswith(".nv"):
            start, length = header[4:6]
            before = data[start : start + length]
            after = result[start : start + length]
            if before != after:
                raise RuntimeError("NCCL relinking changed code section " + name)
            checked[name] = sha(before)
    if not checked:
        raise ValueError("No executable sections found")
    return result, dict(
        original_sha256=sha(data),
        packaged_sha256=sha(result),
        unchanged_code_sections=checked,
    )


def locate_nccl(explicit):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    elif os.environ.get("NCCL_ROOT"):
        candidates.append(Path(os.environ["NCCL_ROOT"]))
    else:
        try:
            spec = importlib.util.find_spec("nvidia.nccl")
        except ModuleNotFoundError:
            spec = None
        if spec is not None:
            candidates.extend(Path(path) for path in spec.submodule_search_locations)
        candidates.extend([Path("/usr/local/nccl"), Path("/opt/nccl")])
    pairs = []
    for candidate in candidates:
        for libdir in ("lib", "lib64"):
            library = candidate / libdir / "libnccl.so.2"
            if (candidate / "include/nccl_device.h").is_file() and library.is_file():
                pairs.append((candidate.resolve(), library.resolve()))
    if not pairs and not explicit and not os.environ.get("NCCL_ROOT"):
        # The pinned image installs headers and PyTorch's NCCL in different roots.
        import torch

        if torch.cuda.nccl.version() != (2, 29, 7):
            raise RuntimeError("The base PyTorch must use NCCL2.29.7")
        libraries = {
            Path(line.split()[-1]).resolve()
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "/libnccl.so" in line
        }
        headers = [Path("/usr/local"), Path("/usr"), *candidates]
        if len(libraries) != 1:
            raise RuntimeError("Cannot identify the unique PyTorch NCCL library")
        library = libraries.pop()
        pairs = [
            (root, library)
            for root in headers
            if (root / "include/nccl_device.h").is_file()
        ]
    for root, library in pairs:
        header = (root / "include/nccl.h").read_text()
        if not all(
            re.search(rf"#define\s+NCCL_{key}\s+{value}\b", header)
            for key, value in (("MAJOR", 2), ("MINOR", 29), ("PATCH", 7))
        ):
            continue
        native = ctypes.CDLL(str(library))
        version = ctypes.c_int()
        if native.ncclGetVersion(ctypes.byref(version)) != 0:
            raise RuntimeError("Cannot read NCCL version from " + str(library))
        if version.value != 22907:
            raise RuntimeError(
                f"DSV4 requires NCCL2.29.7, found {version.value} at {library}"
            )
        return root.resolve(), library.resolve()
    raise FileNotFoundError(
        "Pass --nccl-root for NCCL2.29.7 with include/nccl_device.h "
        "and lib/libnccl.so.2"
    )


def build(args):
    nccl_root, nccl_library = locate_nccl(args.nccl_root)
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_commit):
        raise ValueError("--source-commit must be the complete delivery commit")
    build_dir = args.build_dir.resolve()
    output = args.output.resolve()
    source = ROOT / "csrc/ds4_comm_v3"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(source),
            "-B",
            str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DNCCL_ROOT={nccl_root}",
            f"-DNCCL_LIBRARY={nccl_library}",
            f"-DCMAKE_CUDA_ARCHITECTURES={args.cuda_architectures}",
        ],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", str(args.jobs)],
        check=True,
    )
    output.mkdir(parents=True, exist_ok=True)
    inputs = {name: build_dir / "lib" / name for name in LIBRARIES}
    inputs["libds4n.so.2"] = nccl_library
    files, relinking = {}, {}
    for name, path in inputs.items():
        data, metadata = private_nccl_link(path.read_bytes())
        (output / name).write_bytes(data)
        files[name] = sha(data)
        relinking[name] = metadata
    shutil.copytree(source / "licenses", output / "licenses", dirs_exist_ok=True)
    manifest = dict(
        files=files,
        nccl_version=22907,
        source_commit=args.source_commit,
        cuda_architectures=args.cuda_architectures,
        compiler=subprocess.check_output(["nvcc", "--version"], text=True),
        sources={path.name: sha(path.read_bytes()) for path in source.glob("*.*")},
        relinking=relinking,
    )
    (output / "runtime_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            dict(
                output=str(output),
                source_commit=args.source_commit,
                nccl_version=22907,
                files=files,
            ),
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nccl-root")
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--cuda-architectures", default="90")
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/ds4_comm_v3")
    parser.add_argument("--output", type=Path, default=ROOT / "vllm/_ds4_comm_v3")
    build(parser.parse_args())


if __name__ == "__main__":
    main()

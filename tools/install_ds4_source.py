#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Install this branch's Python sources and built collectives at image build time."""

import argparse
import hashlib
import json
import shutil
import sysconfig
from pathlib import Path

import regex as re

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install(args):
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_commit):
        raise ValueError("--source-commit must be a complete Git commit")
    source = ROOT / "vllm"
    native = source / "_ds4_comm_v3/runtime_manifest.json"
    manifest = json.loads(native.read_text())
    if manifest["source_commit"] != args.source_commit:
        raise ValueError("Native libraries were built for a different source commit")
    for name, expected in manifest["files"].items():
        if sha(native.parent / name) != expected:
            raise ValueError("Native checksum mismatch: " + name)
    target = Path(sysconfig.get_path("purelib")) / "vllm"
    if (
        target.resolve() == source.resolve()
        or not (target / "_C_stable_libtorch.abi3.so").is_file()
    ):
        raise ValueError("Expected the pinned base vLLM wheel in site-packages")
    copied = {}
    for path in sorted(source.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(source)
        # Retain only the base wheel's generated version and native core ABI.
        if str(relative) == "_version.py":
            continue
        if ".so" in path.name and relative.parts[0] != "_ds4_comm_v3":
            continue
        if path.name.startswith("."):
            continue
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        copied[str(relative)] = sha(destination)
    record = dict(
        source_commit=args.source_commit,
        base_commit="1a6542cdebbaabbf9972c358de8d6baa54e46b0c",
        installation="Build-time source overlay; base native vLLM ABI retained",
        files={name: {"sha256": digest} for name, digest in copied.items()},
    )
    output = target / "_ds4_comm_v3/source_manifest.json"
    output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(source_commit=args.source_commit, files=len(copied))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    install(parser.parse_args())

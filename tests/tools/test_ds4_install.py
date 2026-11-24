# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Release checks must reject stale installations and count shared state once."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "ds4_install_check",
    Path(__file__).resolve().parents[2] / "tools/check_ds4_install.py",
)
assert SPEC is not None and SPEC.loader is not None
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)
COMMIT = "a" * 40


@pytest.fixture
def installed(tmp_path: Path) -> Path:
    native = tmp_path / "_ds4_comm_v3"
    native.mkdir()
    code = tmp_path / "__init__.py"
    code.write_text("# installed package\n")
    files = {}
    for name in CHECK.NATIVE_FILES:
        (native / name).write_bytes(name.encode())
        files[name] = hashlib.sha256(name.encode()).hexdigest()
    (native / "runtime_manifest.json").write_text(
        json.dumps(
            {
                "source_commit": COMMIT,
                "files": files,
            }
        )
    )
    (native / "source_manifest.json").write_text(
        json.dumps(
            {
                "source_commit": COMMIT,
                "files": {
                    "__init__.py": {
                        "sha256": hashlib.sha256(code.read_bytes()).hexdigest()
                    }
                },
            }
        )
    )
    return tmp_path


def test_install_verification_accepts_matching_record(installed: Path) -> None:
    report = CHECK.verify_installation(COMMIT, package_root=installed)
    assert report["source_commit"] == COMMIT
    assert report["source_files_checked"] == 1


def test_install_verification_rejects_previous_release(installed: Path) -> None:
    with pytest.raises(ValueError, match="differs from release"):
        CHECK.verify_installation("b" * 40, package_root=installed)


@pytest.mark.parametrize("name", ["__init__.py", "_ds4_comm_v3/libdcp_direct_ll.so"])
def test_install_verification_rejects_modified_bytes(
    installed: Path, name: str
) -> None:
    (installed / name).write_bytes(b"modified after installation")
    with pytest.raises(ValueError, match="checksum mismatch"):
        CHECK.verify_installation(COMMIT, package_root=installed)


@pytest.mark.parametrize("paged_tails", [False, True])
def test_worker_audit_deduplicates_shared_workspace_and_paged_pool(paged_tails) -> None:
    fields = (
        "main",
        "indexer",
        "block_table",
        "slot_mapping",
        "token_to_req",
        "request_indices",
        "valid_requests",
    )
    workspace = SimpleNamespace(
        **{name: torch.empty(1, dtype=torch.uint8) for name in fields}
    )
    workspace.indexer = workspace.main
    if paged_tails:
        del workspace.request_indices
    paged = torch.empty(4, dtype=torch.uint8)

    def layer(tensor: Any, compact: Any) -> Any:
        return SimpleNamespace(
            kv_cache=tensor,
            compact_workspace=compact,
            get_kv_cache_spec=lambda config: SimpleNamespace(
                dcp_replicated=False,
                compress_ratio=4,
            )
            if compact is None
            else SimpleNamespace(dcp_replicated=True, compressor_workspace=True)
            if paged_tails
            else None,
        )

    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context={
                "tail1": layer(paged if paged_tails else torch.empty(2), workspace),
                "tail2": layer(paged if paged_tails else torch.empty(2), workspace),
                "paged1": layer(paged, None),
                "paged2": layer(paged, None),
            }
        ),
        model_config=SimpleNamespace(max_model_len=132096),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=8192),
    )
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            vllm_config=config,
            model=SimpleNamespace(modules=lambda: []),
        )
    )
    report = CHECK.describe_worker(worker, rank=7, tp_size=8, dcp_size=8, ep_size=8)
    assert report["compressor_tail_bytes"] == (0 if paged_tails else 16)
    assert report["compressor_workspace_bytes"] == (5 if paged_tails else 6)
    assert report["paged_compressor_state_view_bytes"] == (8 if paged_tails else 0)
    assert report["paged_cache_storage_bytes"] == 4
    assert [row["effective_dcp_divisor"] for row in report["layers"]] == [1, 1, 8, 8]

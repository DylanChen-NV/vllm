#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Initialize the configured inference engine and save every worker's audit."""

import argparse
import json
import os
from pathlib import Path

import yaml
from check_ds4_install import EXPECTED_COMMIT_ENV


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--load-format", default="auto")
    args = parser.parse_args()
    os.environ[EXPECTED_COMMIT_ENV] = args.expected_commit
    from vllm import LLM

    settings = {
        name.replace("-", "_"): value
        for name, value in yaml.safe_load(args.config.read_text()).items()
    }
    if args.max_model_len is not None:
        settings["max_model_len"] = args.max_model_len
    llm = LLM(
        model=args.model,
        load_format=args.load_format,
        worker_extension_cls="check_ds4_install.DS4ReleaseAuditExtension",
        **settings,
    )
    workers = llm.collective_rpc("ds4_release_audit")
    assert len(workers) == 8 and {w["rank"] for w in workers} == set(range(8))
    assert all(
        w["tensor_parallel_size"] == w["decode_context_parallel_size"] == 8
        for w in workers
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "status": "DS4_WORKER_AUDIT_PASS",
                "scope": "Engine initialization and worker inspection only",
                "load_format": args.load_format,
                "workers": workers,
            },
            indent=2,
        )
        + "\n"
    )
    print("DS4_WORKER_AUDIT_PASS", args.output)


if __name__ == "__main__":
    main()

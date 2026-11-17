# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compressor state replication identity, distinct from attention KV."""


def replicated(spec):
    members = getattr(spec, "kv_cache_specs", None)
    if members is not None:
        flags = {replicated(item) for item in members.values()}
        assert len(flags) == 1, "Mixed replicated state and sharded KV in one group"
        return flags.pop()
    return bool(getattr(spec, "dcp_replicated", False))

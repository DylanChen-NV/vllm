# DeepSeek V4 DCP8 release

Repository: <https://github.com/DylanChen-NV/vllm>.
Working repair branch: `fix/ds4-v9-rc1-dcp8-prefix-fullgraph`, based on
`ds4-v9-rc1-dcp8-prefill-memory` at
`402eda9562158e2dadfbed8291af30497f250530`. The published branch is unchanged.

The branch contains all implementation, build/install tools, checks and
configuration examples. The companion archive contains documentation,
configuration, result summaries and checksums only: no source bundle,
executable tools, libraries or weights. Older patch archives are unnecessary.
The Git starting point is `1a6542cdebbaabbf9972c358de8d6baa54e46b0c`
from `ISEEKYAN/vllm:ds4-v9-rc1`.

The previous prefill-memory implementation was validated at
`1b19eae9ac4ee93566068b205a5d9403e4d3ff54`. This repair adds paged compressor
checkpoints for prefix caching and enables the existing FULL decode graph path.
See [prefix and FULL graphs](dcp8_prefix_graph.md) for implementation, new
acceptance and scope. Historical memory tables below remain reference results
from the previous implementation, with prefix caching disabled.

## Build and install

Use the full commit in the companion `release_manifest.json` for a pinned
checkout. Initially fetch the branch:

```bash
git clone --branch fix/ds4-v9-rc1-dcp8-prefix-fullgraph \
  https://github.com/DylanChen-NV/vllm.git
cd vllm
docker build -f docker/Dockerfile.dcp8_v3 \
  --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" \
  -t ds4-dcp8:release .
```

The build retains the pinned base wheel ABI, builds this branch's collectives
and installs its Python sources. For the colleague's existing image, follow
[source integration](dcp8_v3_source.md), updating repository, revision and
tree to the release manifest while preserving wheel ABI pins. No head-only
runtime patch is required. Source build/install entrypoints were tested in
the fixed container; the Docker frontend itself was not run.

Inside the image, verify the actual installed package from outside the
checkout. This rejects source-tree imports, stale commits and modified files:

```bash
cd /tmp
/opt/ds4-venv/bin/python /opt/ds4-source/tools/check_ds4_install.py \
  --expected-commit "$VLLM_DS4_RELEASE_EXPECTED_COMMIT" --load-native
```

## Launch configurations

Validated scope: one eight-H10080GB/NV18 node, TP8/EP8/DCP8, FP8 experts
with DeepGEMM, FP8 MLA cache, Model Runner V2, batch invariance, PP1/PCP1,
prefix caching and FULL decode graphs, without speculative decoding or ubatching.
Software pins include
Python 3.12, PyTorch 2.13.0+cu130, CUDA 13 and private NCCL 2.29.7.
MXFP4/Marlin, other hardware and production RL have no new long-context
acceptance in this release.

The image retains configurations at `/opt/ds4-source/configs/`; in Git they
are under `examples/deepseek_v4/dcp8_release/`:

```bash
source /opt/ds4-source/configs/runtime.env
vllm serve /path/to/model --config /opt/ds4-source/configs/chunk8k.yaml
# Alternatively use chunk32k.yaml.
```

Apply environment variables to every worker before model initialization and
restart workers after changes. The examples explicitly enable Stage 2 and
the prefill optimization, whose flag otherwise defaults to zero. Clear
inherited allocator overrides; native default allocation is the measured
setting. To return to the previous Stage 2 path, set
`VLLM_DS4_PREFILL_MEMORY_OPT=0`, retain Stage 2 and use an 8K/32K budget.
TP8/DCP1 requires the prefill optimization flag zero.

Both examples enable prefix caching and `FULL_AND_PIECEWISE`, with 16 request
slots. The 8K preset uses a 2 GiB KV pool; the 32K preset uses 2.25 GiB because
paged compressor tails/checkpoints now share that pool. See the
[admission calculation](dcp8_prefix_graph.md#fixed-pool-admission).
Explicit `kv-cache-memory-bytes` overrides automatic sizing.
To use automatic budgeting, remove that key; utilization 0.94 then applies.
The fixed pools are not universal capacity settings for other workloads.

The model limit 132096 matches 131071 prompt tokens plus 1025 outputs in
the experiment. A deployment model must natively permit the chosen length.
Do not modify RoPE or force a larger model limit merely to start a preset.
The archived R9 test raised its runtime limit from 32768 for allocation and
computation verification, without establishing natural 128K task quality.

## Chunk size and acceptance

`max-num-batched-tokens` is the total scheduled tokens across the whole
batch in one iteration. The BS16 acceptance computed all 2097136 prompt
tokens in 16 real requests. At a 131072-token budget this took 16 nonempty
prefill iterations, followed by 1024 simultaneous BS16 decode steps. This
does not establish a single forward over all 16 complete prompts.

With H100 detected, default balanced mode and DP1, unset budgets default
to 16384 for Python `LLM()` and 8192 for `vllm serve`. Throughput mode
doubles unset defaults. CPU-only argument construction can choose different
defaults. Explicit presets avoid that ambiguity; an explicit 131072 in
VERL overrides these defaults. The kernel's internal 8192-query tile is
independent of the scheduling budget.

Fixed 2 GiB pool, BS16, 128K context, worst-rank generation allocated peaks:

| Budget | Previous Stage 2 GiB/rank | New GiB/rank | Complete generation time change |
| --- | ---: | ---: | ---: |
| 8192 | 41.240335 | 39.820382 | -3.27% |
| 32768 | 53.308239 | 44.592947 | -3.67% |
| 131072 | Initialization CUDA OOM | 66.718349 | No successful baseline |

Physical headroom uses actual capacity 79.109314 GiB minus maximum NVML
used-memory samples across ranks, including initialization, profiling,
reload and generation. These are minimum sampled free values; one-second
sampling can miss a larger instantaneous peak.

| Budget | Fixed 2 GiB KV: physical free GiB/rank | Auto KV pool GiB/rank | Auto KV: physical free GiB/rank |
| --- | ---: | ---: | ---: |
| 8192 | 29.798767 | 36.532685 | 2.394470 |
| 32768 | 23.121033 | 31.750832 | 0.175720 |
| 131072 | 0.835876 | 9.641179 | 0.015564 |

Automatic sizing reserves more KV space. Its pool sizes and task nodes
differ, so cross-table timing differences do not isolate one optimization.
Allocated peaks, allocator reservations and physical free memory differ.

Acceptance includes eight successful model cases, 28 exact comparisons of
16400 selected raw logprobs and response PPL, exact repetitions, natural
mixed prefill/decode, and an expected real baseline OOM. There is no new
full-vocabulary KL, cross-TP/DCP, cross-BS or RL equality claim. Methods
and limitations are in [prefill memory](dcp_prefill_memory.md).

## Inspect actual workers

Checking a head process does not establish what remote workers loaded.
The read-only `ds4_release_audit` extension reports installed files and
actual cache specs/storages. This command initializes an engine and queries
all eight workers:

```bash
source /opt/ds4-source/configs/runtime.env
export PYTHONPATH=/opt/ds4-source/tools${PYTHONPATH:+:$PYTHONPATH}
cd /tmp
/opt/ds4-venv/bin/python /opt/ds4-source/tools/audit_ds4_workers.py \
  --model /path/to/model --config /opt/ds4-source/configs/chunk8k.yaml \
  --expected-commit "$VLLM_DS4_RELEASE_EXPECTED_COMMIT" \
  --output /tmp/ds4-workers.json
```

Check all eight commits/installed paths, actual TP/DCP/EP sizes, local Q
shape `[budget, 8, 512]` and `profiled_metadata_reused: true`. Compressed
C4/indexer/C128 compressed caches and ordinary SWA caches use DCP8. FP32
compressor tails/checkpoints remain CP1 and now share the managed physical KV
pool. `compressor_tail_bytes` is zero for this paged implementation;
`paged_compressor_state_view_bytes` reports logical views of that same pool and
must not be added to `paged_cache_storage_bytes`. The previous implementation's
186.25 MiB private tails are historical. The shared workspace is counted once.
Check prefix/FULL settings and enabled V3 communication in every worker report.

The audit inspects initialization, not numerical generation. Optional
`--load-format dummy --max-model-len 4096` is an initialization smoke only.
Keep the tools path available on every worker. Applications that already
have a worker extension should combine the mixins rather than replace it.

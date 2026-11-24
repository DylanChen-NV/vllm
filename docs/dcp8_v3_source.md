# DeepSeek V4 DCP8 source delivery

For the current fork release, configurations and worker checks, start with
[release instructions](dcp8_release.md). This page retains the original
source integration details and historical V3 acceptance.

This branch starts at `ISEEKYAN/vllm` commit
`1a6542cdebbaabbf9972c358de8d6baa54e46b0c` (`ds4-v9-rc1`). It contains the
complete V3 implementation; no earlier patch archive is required.

## Changes

- Keep C4 attention KV, C4 indexer KV, C128 KV and SWA KV sharded with DCP.
  Compressor intermediate states remain FP32 and replicated. Their recurrent
  history uses sliding windows; the original paged implementation also reserves
  space for in-flight chunk tokens across layers. Cache grouping, capacity,
  block tables and writers use the
  same state layout, fixing the original C128 out-of-bounds access.
- Fuse LSE weighting with the ReduceScatter input layout and fuse sink scaling
  with output storage. Preserve the existing BF16 rounding points.
- Use direct LL AllGather for Q, LSE and indexer data. Output ReduceScatter
  sends only each destination owner's slice; BS16 retains NCCL LL.
- Use an owner-parallel AllReduce in both TP8 and DCP8, retaining the original
  Tree BF16 addition order for every element.

The optional compact compressor implementation is described in
[Compressor memory](dcp_compressor_memory.md). Its acceptance is separate from
the historical V3 results below.
The additional local-head buffers and bounded full-chunk attention/indexer
temporaries are described in [Prefill memory](dcp_prefill_memory.md).

## Build

The first target is the validated single-node eight-H100 environment, Python
3.12, PyTorch 2.13.0+cu130, and NCCL 2.29.7. Use FP8 experts with DeepGEMM and
FP8 KV. The base image digest in the Dockerfile fixes the native vLLM ABI;
unchanged native core libraries come from that wheel. This source delivery
compiles the three additional communication libraries from CUDA/C++ source.

```bash
docker build -f docker/Dockerfile.dcp8_v3 \
  --build-arg SOURCE_COMMIT="$(git rev-parse HEAD)" \
  -t ds4-dcp8-v3:source .
```

Use a clean checkout of the specified commit. The build installs the branch's
Python sources and newly built collective libraries into the image. It never
runs `run_apply_all.sh` or decodes an old release payload. Generated shared
libraries and manifests are excluded from Git. The NCCL redistribution licenses
are included.

For an existing compatible development environment, build the additional
libraries before building the wheel:

```bash
.venv/bin/python tools/build_ds4_comm.py \
  --source-commit "$(git rev-parse HEAD)" --cuda-architectures 90
```

Pass `--nccl-root` if the matching SDK is outside the base image's standard
locations. It must contain `include/nccl_device.h`, `include/nccl.h`, and
`lib/libnccl.so.2` or `lib64/libnccl.so.2`. Version checks are mandatory.

### Existing wheel/source-overlay Dockerfile

For the supplied Dockerfile that checks out vLLM under `/src/vllm`, update its
`VLLM_REVISION` and `VLLM_TREE` from `git rev-parse HEAD` and
`git rev-parse 'HEAD^{tree}'`. Keep the existing `VLLM_WHEEL_*` pins. Add the
following builder step before `/src` is removed. The existing wheel supplies the
unchanged native
core ABI; this step builds the additional libraries and installs the complete
branch source. Its output is already covered by the existing runtime copy of
`/opt/ds4-venv`.

```dockerfile
RUN cd /src/vllm && \
    ln -s /opt/ds4-venv .venv && \
    .venv/bin/python tools/build_ds4_comm.py \
      --source-commit "${VLLM_REVISION}" --cuda-architectures 90 && \
    .venv/bin/python tools/install_ds4_source.py \
      --source-commit "${VLLM_REVISION}"
```

No head-node installation or worker patch propagation is required after this
image build. All workers must use the built image.

If the branch has not been pushed, the existing remote fetch cannot retrieve
its new commits. The provided Dockerfile builds directly from the imported
checkout. To retain the original Dockerfile's clone sequence instead, copy the
delivery bundle into its build context and fetch it after fetching the exact
upstream base, before checking out `VLLM_REVISION`:

```dockerfile
COPY source.bundle /tmp/dcp-source.bundle
```

Place that `COPY` before the existing source-checkout `RUN` block. Inside the
existing shell block, insert the bundle fetch between these original commands:

```bash
git -C /src/vllm fetch --depth 256 origin "${VLLM_REF}"
git -C /src/vllm fetch /tmp/dcp-source.bundle ds4-v9-rc1-dcp8-prefill-memory
git -C /src/vllm checkout --detach "${VLLM_REVISION}"
```

The command above names the prefill-memory branch. The earlier compact-state
bundle uses `ds4-v9-rc1-dcp8-compressor-memory`; the frozen V3-only bundle uses
`ds4-v9-rc1-dcp8-v3`.

## Runtime selection

Set `VLLM_BATCH_INVARIANT=1`. The optimized communicator requires DeepSeek V4,
TP8, DCP1 or DCP8, PCP1, KV interleave 1, and no
speculative decoding. All eight ranks must run on one H100 node. Supported
decode batches are 1, 2, 4, 8 and 16. Unsupported collective shapes, dtypes,
explicit streams or layouts retain the native implementation. Communication
routes do not use runtime autotuning. `VLLM_DS4_COMM_OPT=0` disables the communication optimization;
it does not disable the state-layout correctness fix.

The inference recipe uses TP8 with DCP1 or DCP8, `dcp_comm_backend="ag_rs"`,
block size 256, maximum model length 32768, maximum sequences 32, maximum
batched tokens 4096 and GPU memory utilization 0.75. Hybrid cache management
and chunked prefill are enabled; custom AllReduce is disabled. Both linear
and MoE backends are `deep_gemm`, with `deepep_low_latency` for expert
communication and PIECEWISE CUDA Graphs. The `fp8` KV option resolves to the
model's `fp8_ds_mla` cache format.

That recipe is the historical V3 measurement configuration. The
[prefix/FULL repair](dcp8_prefix_graph.md) removes the old prefix-only
communication gate and enables prefix caching with FULL decode graphs in the
current 8K/32K release presets.

Startup logs print the built source commit and private NCCL version. The
installed `vllm/_ds4_comm_v3/source_manifest.json` records source checksums;
`runtime_manifest.json` records library checksums and unchanged executable
sections after private NCCL relinking. Inspect live communicator routes with
`vllm.distributed.device_communicators.ds4_collectives.runtime_state()` inside
the actual worker, outside graph capture. Dispatch counters cover host calls
and graph capture, rather than individual graph replays.

## Acceptance

Correctness commit `828135a6` passed all applicable repository pre-commit hooks
and seven CPU cache-grouping/capacity tests. Code commit `608b015c` passed the
source CUDA build and image integration, 240 eight-rank collective functional
cases, eight mixed state/KV boundary cases, and real C4/C128 compression value,
scale and ownership replay. The original C128 position 639, 64 fusion cases,
and 80 directed compiled-collective rank cases passed memory checking with zero
errors. The directed collective check uses the production Context and private
NCCL ABI with one live Context per rank; full route preallocation and lifecycle
are covered by the separate 240 functional cases.

The image was built and exported through Pyxis from the pinned base, running
the same source build/install entrypoints as `Dockerfile.dcp8_v3`. A Docker
daemon was unavailable; the Docker frontend itself was not executed.

Live 43-layer workers report 42 C4 KV entries (attention plus indexer), 20 C128
KV entries and 43 SWA entries with effective CP8, and 62 FP32 compressor state
entries with effective CP1. On a real 1024-position sequence, C4 indexer and C4
attention each write 256 compressed tokens with 32 per rank; C128 writes eight
with one per rank. Every token has exactly one owner. Repeated inference passed
at BS1/context32767 and BS4/context30000, within the measured cache capacity.
Physical cache memory is reported by deduplicating underlying storages;
individual layer views can belong to mixed state/KV allocations.

Numerical acceptance compares source and V3 on the same route and batch size.
The 10K forced-continuation performance workload retains the existing V3
differences between TP8 and DCP8. This does not establish cross-route,
cross-batch or full-vocabulary equality. The numerical continuation includes
the first token produced by prefill; decode latency excludes prefill. Cached
actor-reference replay is reported separately from this performance workload.

Full 43-layer inference acceptance passed in DFW job 22192900 on
`pool0-01596`. Twelve fresh processes cover three rotated
rounds of V3/source and TP8/DCP8, with BS1/2/4/8/16 in each process. Every
same-route, same-BS selected-token logprob matches V3 exactly, including
repeats and native same-policy weight reloads after CUDA Graph capture.

### Decode step latency

KV length is 10000 through 10127, with 129 forced output tokens and 128 decode
steps. Each process runs one warmup and three measurements per batch. Times
are medians of three process medians. Paired change is the median of the three
per-round source/V3 changes; it can differ from the ratio of the displayed
time medians. All ten route/batch combinations pass the predefined maximum
5% regression gate.

The measured interval includes 43-layer decode computation, communication,
CPU scheduling/sampling and host synchronization for fixed-token replay.
It excludes prefill, compilation, model initialization and weight refit.

| Route | BS | V3 ms | Source ms | Paired change |
| --- | ---: | ---: | ---: | ---: |
| tp8 | 1 | 13.122 | 13.103 | -0.04% |
| tp8 | 2 | 13.691 | 13.677 | -0.04% |
| tp8 | 4 | 14.860 | 14.829 | -0.26% |
| tp8 | 8 | 16.537 | 16.520 | -0.09% |
| tp8 | 16 | 19.935 | 19.922 | +0.15% |
| dcp8 | 1 | 19.015 | 18.934 | -0.90% |
| dcp8 | 2 | 20.083 | 20.013 | -0.35% |
| dcp8 | 4 | 20.214 | 20.169 | -0.40% |
| dcp8 | 8 | 20.667 | 20.771 | +0.50% |
| dcp8 | 16 | 23.710 | 23.639 | -0.38% |

### Cached actor-reference replay

Both TP8 and DCP8 passed actual cached pre/post-update policy replay through
native weight loading. Each policy has four same-prompt, 1024-token
continuations, repeated twice. Updated snapshots contain genuinely changed
weights; each output matches the corresponding frozen V3 output exactly.
The k3 values below are actor-reference estimates on those fixed tokens;
PPL is averaged over per-sequence PPL. Each route uses its own matching
historical actor reference.

| Route | Sync | k3 estimate | Logprob MAE | Actor PPL | Source PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| tp8 | 1 | 0.010733 | 0.0643269 | 1.59529 | 1.58935 |
| tp8 | 2 | 0.00960321 | 0.0455651 | 1.37654 | 1.38161 |
| dcp8 | 1 | 0.0122502 | 0.0716351 | 1.58877 | 1.5917 |
| dcp8 | 2 | 0.0035464 | 0.0215523 | 1.15731 | 1.15742 |

No new RL training is part of this delivery. Raw reports retain the inherited
installed/experiment field names; V3/source directories, actual worker source
hashes and source commit identify the tested implementations. The delivery
manifest records the tested code commit and the later documentation-only
delivery commit separately.

# DeepSeek V4 DCP8 source delivery

This branch starts at `ISEEKYAN/vllm` commit
`1a6542cdebbaabbf9972c358de8d6baa54e46b0c` (`ds4-v9-rc1`). It contains the
complete V3 implementation; no earlier patch archive is required.

## Changes

- Keep C4 attention KV, C4 indexer KV, C128 KV and SWA KV sharded with DCP.
  Compressor intermediate states remain FP32, replicated, and bounded by their
  sliding windows. Cache grouping, capacity, block tables and writers use the
  same state layout, fixing the original C128 out-of-bounds access.
- Fuse LSE weighting with the ReduceScatter input layout and fuse sink scaling
  with output storage. Preserve the existing BF16 rounding points.
- Use direct LL AllGather for Q, LSE and indexer data. Output ReduceScatter
  sends only each destination owner's slice; BS16 retains NCCL LL.
- Use an owner-parallel AllReduce in both TP8 and DCP8, retaining the original
  Tree BF16 addition order for every element.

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

## Runtime selection

Set `VLLM_BATCH_INVARIANT=1`. The optimized communicator requires DeepSeek V4,
TP8, DCP1 or DCP8, PCP1, KV interleave 1, prefix caching disabled, and no
speculative decoding. All eight ranks must run on one H100 node. Supported
decode batches are 1, 2, 4, 8 and 16. Unsupported collective shapes, dtypes,
explicit streams or layouts retain the native implementation. There is no
runtime autotuning. `VLLM_DS4_COMM_OPT=0` disables the communication optimization;
it does not disable the state-layout correctness fix.

Startup logs print the built source commit and private NCCL version. The
installed `vllm/_ds4_comm_v3/source_manifest.json` records source checksums;
`runtime_manifest.json` records library checksums and unchanged executable
sections after private NCCL relinking. Inspect live communicator routes with
`vllm.distributed.device_communicators.ds4_collectives.runtime_state()` inside
the actual worker, outside graph capture. Dispatch counters cover host calls
and graph capture, rather than individual graph replays.

## Acceptance

Correctness commit `828135a6` passed all applicable repository pre-commit hooks
and seven CPU cache-grouping/capacity tests. Full source integration, original
boundary GPU tests, collective and sanitizer tests, 43-layer inference/refit
numerics, long-KV capacity and five-batch latency acceptance are in progress.
Historical V3 results are not new source-branch acceptance. No new RL training
is part of this delivery.

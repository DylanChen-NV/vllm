# DeepSeek V4 DCP8 prefill memory

For the published branch, explicit configurations, physical headroom and
worker checks, see [release instructions](dcp8_release.md).

The tables on this page record the previous prefix-disabled implementation.
The [prefix/FULL repair](dcp8_prefix_graph.md) replaces private request tails
with managed paged tails/checkpoints while retaining these prefill optimizations.

This opt-in change builds on [compact compressor memory](dcp_compressor_memory.md).
Stage 2 removes the cross-layer FP32 state replication for in-flight tokens.
The additional work here bounds attention and indexer temporaries that still
prevented a full 131072-token prefill chunk on an H100 80GB node.

## Activation

Set these variables in every worker before CUDA and model initialization:

```bash
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_BATCH_INVARIANT=1
export VLLM_DS4_DECODE_KERNEL=paged
export VLLM_DS4_COMPRESSOR_MEMORY_STAGE=2
export VLLM_DS4_PREFILL_MEMORY_OPT=1
```

The new flag defaults to `0`. It requires CUDA, Stage 2, batch invariance,
communication fusion, TP8/DCP8 with `ag_rs`, KV interleave 1, 64 attention
heads of dimension 512, and FP8 MLA cache. Stage 2 also requires PP1, PCP1,
no speculative decoding and no ubatching. Unsupported
explicit activation fails before model execution. There is no autotuning.
Use flag `0` for TP8/DCP1. Keep the existing communication optimization enabled.

Use the native default allocator for the measured configuration. Clear
inherited overrides on the worker processes themselves; clearing them only
on a Ray head does not establish that remote workers inherited that change.
Restart workers after changing model or allocator settings.

## Storage and lifetime changes

Q and final local attention output use eight local heads instead of allocating
64 padded heads. The pinned native Q-normalization kernel already supports
eight heads. Its Q values and FP8 cache writes are tested against the original
64-head dispatch; this work does not replace that CUDA kernel.

Prefill retains local Q and output for the batch. Within the existing
request-local KV gather and index mapping, it processes at most 8192 query
rows at a time: Q AllGather, native sparse FlashMLA, LSE exchange, packed
weighting/ReduceScatter, then sink scaling into local output. Gathered Q is
released after FlashMLA and before the RS input allocation. The existing
BF16 rounding points, LSE formulas and collective arithmetic remain intact.
KV gathering and metadata mapping are not repeated for each query tile.
Mixed batches use this prefill path followed by the existing paged decode path.

Indexer score/ID candidate packing, rank-major AllGather, query-major layout
and canonical sorting also operate on at most 8192 rows. Each query retains
the original stable selection, global IDs and tie behavior. The projection
and logits computation are unchanged.

The prefill KV workspace holds one DCP-local request span rather than four
global request spans. Unit interleaving bounds each contiguous span by its
ceiling division by eight, with two boundary slots. The workspace manager
still retains the largest required reusable storage; it is not replicated
per layer. Profiling reserves C128 BI metadata at its actual capacity width:
at model limit 132096, 1152 C128 entries plus 128 SWA entries gives width 1280.
DCP paged decode does not reserve the unused sparse-decode workspace.

| Component, token budget 131072 | Previous Stage 2 route | New route |
| --- | ---: | ---: |
| Model-wide Q scratch | 8 GiB, 64 heads | 1 GiB, 8 heads |
| Final local attention output | 8 GiB, 64 heads | 1 GiB, 8 heads |
| Attention communication profile reservation | 25.3125 GiB | 1.08203125 GiB |
| Indexer candidate pack plus two AG layouts | 8.5 GiB | 0.53125 GiB |

These are individual buffer sizes or lifetime bounds. They must not be added
to infer an end-to-end peak: the phases have different lifetimes and share
allocator storage. Attention reservation includes two tile-sized global-head
buffers, one local RS buffer and the LSE tensors. Indexer figures use 512
candidates and eight ranks. Its logits allocation is accounted separately.

The compressor remains FP32. With 16 request slots, its persistent tails
still occupy 186.25 MiB per rank. At token budget 131072 and model limit 132096,
the shared compressor workspace occupies 1373175952 bytes per rank, about
1.27887 GiB. These state/workspace figures exclude weights, attention
temporaries, KV storage and other activations.

## Profiling and allocator boundary

The skip-attention initialization profile reserves the bounded attention
communication buffers while requesting the real KV/index workspace. Indexer
profiling includes the packed candidates and both AG layouts while logits
are live. These temporary profiling allocations are released afterward.
The minimum cache-capacity check and scheduler admission remain enabled.

Persistent attention metadata is created during model profiling using the
actual cache groups and metadata builders. Subsequent KV initialization
reuses those same tensors and builder objects, and rejects a changed grouping.
Optional model hooks keep this behavior outside the generic runner logic.
With the flag disabled, the original allocation timing remains in effect.
This accounts for C128 indices, SWA indices and indexer block-table buffers
that were previously allocated after profiling. It does not reserve a guessed
constant or allocate a second copy of the metadata.

The full-chunk worker audit measures 1.417237 GiB of direct metadata tensor
storage per rank: C128 contributes 1.126953 GiB, two SWA groups each contribute
0.126587 GiB, C4 contributes 0.001465 GiB, and the indexer contributes
0.035646 GiB. Storages are deduplicated. The earlier post-profile persistent
increase, excluding KV storage, was about 1.420244 GiB; the small remainder
includes other initialization bookkeeping. Compact FP32 tails are already
allocated at model construction and are excluded from this metadata figure.

An intermediate complete-source candidate using the default allocator passed
profiling, assigned about 11.06 GiB to KV, then failed a 4 GiB MHC output
allocation during warmup. At failure PyTorch reported 71.77 GiB allocated,
3.01 GiB free and 3.02 GiB reserved but unused. An initialization-only control
with the same code and expandable segments passed. This establishes that
allocator behavior matters at that boundary; it is not a long-generation
result and does not establish a universal fragmentation bound. No MHC
implementation or in-place aliasing change is included. That candidate later
completed two BS16 long generations with identical selected logprobs, but
the 11.09 GiB automatic KV pool caused sustained allocator retries and slow
prefill. The measured persistent allocation increase after profiling, excluding
KV storage, was about 1.42 GiB. The final implementation brings actual attention
metadata allocation into profiling instead of relying on the allocator change.

A same-source, same-physical-GPU diagnostic with corrected budgeting also
compares the allocators. Its first expandable-segment generation matched all
16400 selected logprobs and response PPL, but the complete generation took
1467.656354 seconds versus 536.943632 seconds for the first native generation.
The expandable
generation recorded 698 to 959 allocator retries per rank. This is a single
cold diagnostic sample, including JIT, rather than a steady-state performance
benchmark; its subsequent repeat was cancelled after preserving evidence.
Native completed two generations, with measured complete generation
530.917399 seconds and steady decode interval 31.558364 ms. Expandable
segments are not required by this fix and
are not the recommended setting for this measured full-chunk configuration.

## Validation

Inference acceptance passed with eight successful cases, 28 exact paired
numerical comparisons, natural mixed prefill/decode, and one expected
full-chunk baseline CUDA OOM. The tested production code commit is
`1b19eae9ac4ee93566068b205a5d9403e4d3ff54`; the delivery adds documentation
only after this commit. Capacity checks remain enabled in all cases.

Matched fixed-pool results already completed on the same H100 node with
BS16, 131071 prompt tokens and 1025 output tokens per request. Each route
uses one warmup and three measured generations; times below are medians.
Both routes use the same 2 GiB pool and native allocator.

| Token budget | Route | Complete generation s | Steady decode interval ms | Generation peak allocated GiB | Whole-lifecycle NVML sample max GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 8192 | Previous Stage 2 | 507.026377 | 31.684911 | 41.240335 | 50.755859 |
| 8192 | New | 490.433288 | 31.447031 | 39.820382 | 49.310547 |
| 32768 | Previous Stage 2 | 498.191878 | 31.631749 | 53.308239 | 65.726562 |
| 32768 | New | 479.897563 | 31.439376 | 44.592947 | 55.988281 |
| 131072 | Previous Stage 2 | OOM before generation | N/A | N/A | N/A |
| 131072 | New | 480.170692 | 31.509876 | 66.718349 | 78.273438 |

The 8192-token route saves 1.419953 GiB of peak allocated memory and
reduces complete-generation time by 3.27%. The 32768-token route saves
8.715291 GiB and reduces complete-generation time by 3.67%. Steady decode
intervals decrease by 0.75% and 0.61%, respectively. All 16400 selected
logprobs, response PPL values and repetitions match exactly.

The previous Stage 2 full-chunk route has an actual CUDA OOM during the
initialization profile: its 25.3125 GiB communication reservation fails with
59.97 GiB already allocated, 17.47 GiB free and about 254 MiB reserved but
unused. This precedes R9 reload and generation and is not a successful
generation. The same-node fixed-pool new full-chunk case completed four
exact repetitions. There is no full-chunk baseline generation speedup to
report because that route cannot initialize.

Automatic budgeting at utilization 0.94 also completed one warmup and one
measured generation for each chunk, with exact repetitions and outputs:

| Token budget | Allocated KV pool GiB | Complete generation s | Steady decode interval ms | Generation peak allocated GiB |
| --- | ---: | ---: | ---: | ---: |
| 8192 | 36.532685 | 491.311298 | 31.486203 | 74.353878 |
| 32768 | 31.750832 | 480.332429 | 31.586286 | 74.343779 |
| 131072 | 9.641179 | 530.917399 | 31.558364 | 74.359529 |

These capacity cases use different task nodes and KV pool sizes. Their
cross-table or cross-chunk timing differences do not isolate one change;
reported speedups use only the same-node fixed-pool pairs above. Automatic
8192/32768 generation recorded zero allocator retries, allocator OOMs and
native page-admission failures. The older full-chunk observer did not record
the allocator counters; no zero-retry claim is made for it.

The original diagnostic replay helper staged full checkpoint buckets on
GPU after successful initialization, causing a separate reload OOM with
large automatic pools. The two smaller automatic-chunk tests instead feed
CPU buckets through the same native prepare/update/finalize layerwise
loader, loading 67612 R9 tensors per rank. All 16400 selected logprobs and
PPL match the original GPU-transport references exactly. This changes test
transport only and does not establish production RL reload acceptance.

Every successful case audits eight workers, 15 production-source hashes,
the native library identities, actual persistent-metadata reuse, and eight
non-bypassed startup budget checks. Natural mixed prefill/decode passes
both routes twice, matching 2064 selected logprobs with 258 mixed calls on
each rank. Each acceptance job also passes the 32 packed-collective,
240 existing-collective and 32 indexer-collective checks across eight ranks.

PyTorch allocator peaks reset after weight reload and describe generation.
Whole-lifecycle NVML samples cover initialization, profiling, reload and
generation, with all rank windows complete. One-second sampled maxima are
lower bounds on instantaneous peaks. KV pool storage, request-owned page
bytes and compressor workspace are reported separately in the delivery.

The standalone Q dispatch, packed merge, whole-query versus tiled FlashMLA
output/LSE, and actual eight-rank indexer candidate exchanges have passed
exact comparisons, including 131072 rows. Directed packed-merge memory
checking completed with zero errors. An additional CuteDSL indexer sanitizer
attempt did not finish and is not counted as passed. CPU checks and the
profiling regression pass; normalized mypy reports match the 33 inherited
baseline errors with no new errors.

The target is single-node eight H100 80GB/NV18, the pinned Python 3.12,
PyTorch 2.13.0+cu130 and NCCL 2.29.7 software baseline, FP8 experts with
DeepGEMM and FP8 MLA cache. Verification uses the real 43-layer R9 snapshot,
TP8/EP8/DCP8 and BS16. This is inference acceptance, without RL or optimizer
validation. Forced continuations compare selected raw logprobs and response
PPL. They do not measure full-vocabulary KL or establish cross-route,
cross-batch or natural 128K task-quality equality. The archived R9 runtime
position limit is raised from 32768 to 132096 without changing weights or
RoPE parameters for the allocation/computation experiment.

Timing uses the complete measured `LLM.generate` wall time for the controlled
cohort. Steady decode is the completion-to-completion interval excluding its
first boundary. With asynchronous scheduling, that first boundary can include
pending prefill: about 30.8 seconds at the full chunk and 7.3 seconds at 32768
in the saved records. The legacy raw `controlled_cohort_prefill_seconds`
field subtracts
the entire gate window from generation time, so it excludes this wait and
must not be interpreted as pure prefill latency or request TTFT. It remains
in raw evidence for traceability and is normalized as
`legacy_pre_release_seconds` in analysis, outside the main result table.

# DeepSeek V4 compressor memory

This page preserves historical compact-state measurements with private request
tails and prefix caching disabled. The [prefix/FULL repair](dcp8_prefix_graph.md)
uses managed paged tails/checkpoints instead; those views share the physical KV
pool. Historical private-tail byte counts below are not extra allocations in
the repaired implementation.

This page records the compact-compressor stages with
`VLLM_DS4_PREFILL_MEMORY_OPT=0`. For the additional attention/indexer memory
fix and current full-chunk results, see [prefill memory](dcp_prefill_memory.md).
The full-chunk failures below describe the compressor-only implementation.
Historical cohort-prefill timings on this page use generation time minus
the scheduling gate window. That window can include pending asynchronous
prefill at the first decode boundary; these figures are not request TTFT or
complete prefill latency. The new prefill-memory page uses measured complete
generation wall time and the steady decode completion interval.

This work separates transient FP32 compressor activations from persistent
per-request history. The original V3 out-of-bounds fix and communication kernels
remain part of this branch. This change addresses an additional memory problem;
it does not lower compressor precision or change its reduction order.

## Problem and accounting

The 43-layer model has 21 C4 compressors, 21 C4 indexer compressors, and 20 C128
compressors. Their recurrent histories require 11.640625 MiB per request per
rank: C4 keeps eight raw-token rows with stride four, including two KV/score
banks; C128 keeps 128 rows. These histories remain replicated across ranks.
The final compressed FP8 KV and ordinary SWA caches remain DCP-sharded.

The original paged implementation also retains each layer's entire in-flight
chunk in the FP32 state cache. For a 131072-token chunk this is 36.25 GiB of
raw FP32 state across layers on each rank. The layer states retain a combined
290 KiB per in-flight token. The shared main/indexer workspace instead needs
at most 10 KiB per token, plus
request-tail rows and metadata. Precision remains FP32. Shared page layout
adds padding. In an isolated native-manager/GPU allocation experiment, the
startup estimate was 48.714619 GiB and actual packed storage was 46.417483 GiB;
36.249723 GiB of raw state was actually written for 131071 tokens. The estimate
was about 4.95% above actual packed storage. Disabling its check does not remove
the underlying storage requirement or native admission protection.

These figures measure different quantities. An allocated KV pool, pages owned
by a live request, valid FP32 payload, and whole-model allocator peak must be
reported separately. The isolated experiment did not load model weights or
execute full attention.

## Implementation and activation

Set the environment variable on every inference worker before model creation:

```bash
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_DS4_COMPRESSOR_MEMORY_STAGE=2
```

The default is `0`, retaining V3's original paged compressor implementation.
Stage `1` uses compact persistent tails and one shared model-wide FP32 workspace,
while retaining the separate original GEMM output and state copy. Stage `2`
uses the same compact tails and writes the original FP32 GEMM directly into
the workspace. It adds score APE in place and omits the duplicate KV copy.
No startup-capacity assertion bypass is needed or included in the source fix.

Main and indexer projections use separate shared buffers because they may run
on different projection streams. Reuse across layers follows the existing
projection/attention stream dependencies. Fixed metadata buffers preserve
CUDA Graph addresses; request-slot indices preserve independent histories
when the scheduled request order changes. C128 boundary decisions use the
original kernel's exact GPU positions: V2 CPU computed-token counts can be
upper bounds under asynchronous scheduling.

Explicit activation requires Model Runner V2, PP1, PCP1,
no speculative decoding, and no ubatching. Unsupported configurations fail
before allocating compact state. Initial validation targets the existing
single-node eight-H100 software baseline. This is inference work; RL/optimizer
memory and other hardware are outside its acceptance scope.

## Automatic KV budgeting

The initial model profile skips attention. For the DCP AllGather/ReduceScatter
path it must still account for gathered Q, kernel output, the RS input layout,
local RS output, and LSE tensors. The dummy attention branch now holds their
transient byte count while reserving the existing FlashMLA workspace, then
releases it. These are profiling allocations rather than additional persistent
buffers. Real attention operations and rounding points are unchanged.

At a 32768-token budget with 64 gathered heads, eight local heads, dimension
512, and BF16 Q, this transient reservation is 6.328125 GiB. An earlier compact
candidate assigned 28.79 GiB to KV under utilization 0.94, then failed during
real warmup Q AllGather. The corrected candidate allocated 23.155071 GiB and
completed BS16 inference with 131071 prompt tokens and 1025 output tokens per
request. All 16400 selected logprobs matched the original reference exactly;
the whole-model allocator peak was 74.896534 GiB. The minimum cache-capacity
check and the available-memory profile measure separate sides of the budget.

## Memory measurements

The isolated shared-workspace experiment reserved 16 persistent request slots
and processed one active chunk through real BF16-input/FP32-output GEMMs and all
62 state writers. Common inputs and weights were allocated before measuring
the deltas. It checked every layer's FP32 tail exactly.

| Configured chunk budget | Stage 1 measured peak delta | Stage 2 measured peak delta |
| --- | ---: | ---: |
| 32768 | 0.834949 GiB | 0.523105 GiB |
| 131072, actual 131071 tokens | 2.711871 GiB | 1.462528 GiB |

At the larger budget the logical workspace plus 16-request tails occupies
1.460693 GiB, including block tables, slot maps, and 144 bytes of request-index
and validity metadata. This experiment excludes full attention temporary
tensors; these values are not whole-model GPU peaks or maximum-BS guarantees.
Persistent tails alone are 186.25 MiB per rank with 16 slots.

For token budget `T`, request-slot capacity `B`, and model limit `L`, the
allocated workspace has `R = T + 128 * B` rows. Its byte count is
`R * (2048 + 512) * 4 + B * L * 4 + T * (8 + 4) + B * (8 + 1)`.
Persistent tails add
`B * (21 * 8 * 2048 + 21 * 8 * 512 + 20 * 128 * 1024) * 4` bytes.
Changing the long-generation model limit from 131072 to 132096 adds 65536
block-table bytes at B=16. Use actual configured limits when comparing exact
worker counts; 128K context and the maximum allowed generated length differ.

## Acceptance status

Inference acceptance passed for the configuration described here, with a
128K context and 8192/32768-token prefill chunks. Kernel validation
has passed 15 paged-reference cases, request reorder/padding CUDA Graph replay,
18 source tests, and directed memory checking with zero errors. A regression
test demonstrates that CPU upper-bound C128 boundary skipping fails for both
compact stages and that the GPU-position implementation matches the native
paged result.

An eager real-model check at BS1, prompt length 131071, and 129 output tokens
has matched both stages and the original selected-token logprobs exactly
across a C128 decode boundary. Earlier compact
R2/R3 finite-output capacity runs do not establish numerical correctness.
Historical V3 acceptance in `dcp8_v3_source.md` also does not establish this
implementation's acceptance. The measured long-request, repeated-process,
memory, and latency results follow below.

The compact arithmetic has since passed two independent BS16 processes per
stage at prompt length 131071 and 1025 output tokens, with a 32768-token chunk
budget and a 2 GiB KV pool. All 16400 selected logprobs equal the current
original 8192-token-chunk reference exactly. Stage 1 and Stage 2 generation
allocator peaks are approximately 54.05 and 53.74 GiB respectively; these
whole-model values include weights, caches, and activations.

The original and both compact stages have also completed four repeated BS16
generations at an 8192-token chunk budget. All 16400 selected-token logprobs
and per-request response PPL values match exactly at the same chunk size;
all repeats match their first output. With one warmup and three measurements,
decode medians were 24.028947, 23.222927, and 23.337977 ms for original,
Stage 1, and Stage 2 respectively. Controlled cohort prefill medians were
610.806310, 456.339893, and 455.978970 seconds. Stage 2 saves approximately
80 MiB of allocated peak versus Stage 1 at this chunk size; it does not show
additional decode acceleration. Fixed pools differ between the original
(8 GiB) and compact stages (6.87 GiB), so whole-model peak differences do not
isolate compressor storage savings.

TP8/DCP1 regression passed for all three paths at BS16, prompt4095, and
129 output tokens, with two exact repeats and 2064 exactly matching selected
logprobs. This is a short-context TP8 regression rather than the DCP8 long
acceptance. Both stages have now completed four repeats at a 32768-token
chunk budget as well, with all 16400 selected logprobs and PPL values exact.
Stage 1/2 decode medians are 23.241200/23.288953 ms and cohort prefill medians
436.545005/436.946887 seconds. Allocated peaks are 58.923981/58.611634 GiB
with the same 6.87 GiB pool; Stage 2 saves 319.84375 MiB. The automatic-budget
Stage 2 result also matches its fixed-pool same-chunk counterpart exactly.
Explicit TP8/EP8/DCP8 validation also passed for all three paths at BS16,
prompt131071, 1025 output tokens, and 8192-token chunks. Each path completed
two exact repeats; all 16400 selected logprobs and response PPL values match
its original EP8 reference. The one-measurement decode values are
32.623570/31.916514/31.804318 ms for original/Stage 1/Stage 2; these supplement
the formal three-measurement non-EP8 results. All eight workers report the
expected EP size, eleven source checksums and the source-built native library
identities. Final evidence contains 27 model reports, including explicit
failed diagnostics, 19 exact paired numerical comparisons, and 17 successful
worker identity/allocation audits.

An additional original paged reference has completed the same BS16/128K
workload with a 32768-token chunk and a 25 GiB pool. Its 16400 selected
logprobs and response PPL match both compact stages exactly at the same
chunk size. This reference uses a diagnostic wrapper splitting the native
KV block zeroer's block list into legal launches; every block is still
cleared by the unchanged native kernel. It does not change attention or
allocation protection and is not part of the production source fix.
Actual pool storage was 24.999486 GiB, peak native page ownership converted
to packed bytes was 24.433841 GiB, and whole-model peak allocated memory
was 76.539429 GiB. Allocation retries completed successfully. Compact
stages instead passed with a 2 GiB pool and no allocation failures, at
approximately 54.05/53.74 GiB whole-model allocated peak. These are working
configurations with different pool requirements, not an isolated tensor
comparison. The original reference has one generation and is not a formal
three-measurement latency benchmark.

Allocator peaks above measure generation after resetting statistics following
weight loading. They include the then-live model, cache and activations, but
exclude earlier profile/reload peaks and non-PyTorch allocations. In the
same 32768-chunk comparison, original/Stage 1/Stage 2 generation reserved
peaks were 77.183594/64.359375/64.357422 GiB. Whole-lifecycle NVML sampled
maxima were 78.734375/65.912109/65.910156 GiB, using complete case windows
aligned from the saved configuration timestamp and elapsed time, with a
one-second edge tolerance. Sampling maxima remain lower bounds. The 2 GiB
fresh-process runs used R4 arithmetic; the final profiling-only change was
separately validated with a 6.87 GiB pool and automatic budgeting. Stage 2's
allocated savings are retained by the caching allocator in this experiment;
they do not directly translate into an equal physical-memory reduction.

## Full-chunk boundary

The full 131072-token chunk did not pass initialization/warmup on this H100
80GB configuration, before reloading R9 and running the real long requests.
Without EP8, R4 stages fail the profile's 1 GiB FP8 indexer-Q allocation.
With EP8 and the default allocator, R4 passes profiling but fails an 8 GiB
padded attention-output allocation during warmup. With expandable segments,
it still fails with a native NCCL CUDA allocation OOM. R5 cannot allocate its
25.31 GiB profiling scratch with either allocator. Matched R4/R5 controls
both fail; this did not expose a working R4 configuration rejected by R5.
Use the validated smaller chunks for a 128K context. This is a measured
configuration boundary, not proof that every possible implementation is
unable to process the full chunk. RL/optimizer memory, maximum-BS searches,
96GB extrapolation and full-model sanitizer runs are outside this acceptance.

The long replay uses controlled prefixes constructed from stored trajectory
tokens and fixed continuations. A test scheduling barrier holds completed
prefills until all 16 requests can decode together, applying the native
processed-window page cleanup to held requests. Saved schedules verify 16
one-token requests in every decode step. These measurements compare identical
test scheduling; they do not measure production serving throughput or natural
long-context task quality. No full-vocabulary KL or cross-batch equality is
claimed by this acceptance.
The archived R9 configuration limits runtime positions to 32768; long replay
raises that limit to 132096 while preserving the weights and RoPE parameters.
This makes the long allocation/computation test possible without establishing
long-context task quality.

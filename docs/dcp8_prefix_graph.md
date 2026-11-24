# FP8 DCP8 prefix caching and FULL decode graphs

This repair builds on `402eda9562158e2dadfbed8291af30497f250530` of
`ds4-v9-rc1-dcp8-prefill-memory`. It retains the pinned vLLM wheel ABI, FP8
experts with DeepGEMM, FP8 KV, Model Runner V2, batch invariance, V3 collectives,
Stage 2 compressor projections and prefill memory optimization.

## Prefix state lifetime

The previous compact implementation stored each layer's FP32 compressor tail
by request slot, outside the KV cache manager. A prefix hit restores compressed
KV but cannot reconstruct the original FP32 projection/gate tail. Removing the
prefix guard alone would therefore permit incorrect continuation.

Compressor tails now use the native paged cache lifecycle. `CompressorStateManager`
allocates physical pages for the live tail and checkpoints at legal prefix-hit
boundaries. Other logical positions remain null. The current chunk's FP32
activations still share one model-wide workspace across layers; they are not
persisted for every token in every layer.

Before compression, the workspace restores the required tail through the
persistent block table. After storing the current projections and scores, it
commits only rows backed by real persistent pages. This covers C4 main attention,
C4 indexer and C128. Projection arithmetic, APE addition, compression, FP8 cache
format and collective reduction order are unchanged.

Checkpoints participate in native hash lookup, references, freeing and eviction.
They become visible only after the producing GPU batch has completed, using the
scheduler's existing computed/in-flight accounting. Allocating checkpoint pages
does not publish them: another request in the same batch restores its tail before
the producer writes that batch's state. Publishing early would expose unwritten
FP32 data during shared-prefix cold starts or eviction rebuilds. Completed
checkpoints are also published before page recycling and final request release.
Reusing a request slot no longer selects its predecessor's tail. Hit boundaries
are multiples of the scheduler block size (2048 global tokens with block256 and
DCP8), hence also of the compressor's four/eight-token physical blocks. Forks
read shared completed checkpoint pages and append to new pages; partial-block
hits and KV transfer are not enabled by this repair.

FP32 compressor states remain replicated with effective CP1. Final compressed
KV remains DCP-sharded. Persistent state uses the configured physical KV pool,
including its packed-page overhead. The worker audit deduplicates that pool
across layers and reports private tails separately; state views are not extra
allocations on top of the pool. Startup/admission bounds count chunk checkpoints
and live tails, and saturate at the request context limit. Prefix-disabled runs
do not reserve historical checkpoint tails.

## FULL decode graphs

The old V2 runner already contained FULL capture and replay. The old release
presets selected PIECEWISE; the initial FP8 probe successfully enabled FULL
without changing the graph manager or native kernels. The paged workspace uses
stable buffers and GPU positions/masks, with metadata refreshed before replay.
Uniform decode can use FULL while mixed/prefill follows the native dispatcher.

The old V3 collective selector also rejected every prefix-enabled configuration.
That independent gate caused silent fallback to NCCL even after paged prefix
state worked. The repair removes that gate while retaining the hardware, model,
TP/DCP, interleave and speculation checks. Collectives operate on the current
batch's tensors and do not own prefix state. Native CUDA code is unchanged;
acceptance additionally audits the actual V3 routes so enabling prefix cannot
silently discard the previous communication optimizations.

Compact state retains the original V2, PP1/PCP1, no ubatching or speculative
decoding scope. The FP8 prefill optimization remains gated to its original TP8 /
DCP8 configuration; compatibility runs with DCP1/2/4 use the native prefill path.

The DCP2/4 regression also exposed an existing query padding defect: `resize_`
reinterpreted 16/32 query heads as 64 and corrupted token-row boundaries. The
repair pads each token's head dimension with zeros. DCP8 already has 64 heads
and returns the original tensor; DCP1 does not take this branch.

## Fixed-pool admission

The original private tails were outside the explicit KV pool. Paged tails and
checkpoints now use that pool, so an unchanged fixed byte budget does not retain
the same amount of space for all other KV groups. Automatic sizing and fixed-pool
examples must keep this accounting distinction.

For the measured 128K/BS16 workload, a packed physical page is 1002240 bytes.
At chunk32K with async PP1, the native bound covers 65536 in-flight tokens. Its
per-new-request admission is 64 main pages, two SWA groups of 130 pages each,
105 C4 state pages and 595 C128 state pages: 1024 pages total. A completely
prefilled request holds 64+1+1+2+16=84 pages after normal processed-token cleanup.
This separates the safe transient reservation from currently occupied pages.

A 2 GiB pool has 2142 pages, including one null page. Holding 14 prefilled
requests leaves 2141-14*84=965 pages, below that 1024-page reservation. The
test-only barrier prevents those requests from decoding and freeing space, so
its BS16 measurement cannot progress. Native CPU managers reproduce the exact
965-page GPU diagnostic. This was not a CUDA OOM or a reason to bypass admission.

To admit the sixteenth request while holding fifteen requires at least
1+15*84+1024=2285 pages, about 2.133 GiB. The 32K preset therefore uses 2.25 GiB
(2410 pages); the 8K preset retains 2 GiB. The BS16 GPU retest and its actual
allocated peak are recorded in the companion report. Original fixed-2-GiB
historical tables are preserved as historical measurements. Neither raising
the fixed pool nor enabling prefix caching guarantees that all sixteen complete
long prefixes can remain resident; a separate 24 GiB pool tests real 128K hits.

## Validation record

Completed inference diagnostics use eight H10080GB/NV18 GPUs and the pinned
FP8/DeepGEMM software baseline. The companion acceptance report records the
final installed-source run and subsequent long-context prefix results.

| Test | Observed result |
| --- | --- |
| Cache manager and capacity suite, initial candidate | 98 passed |
| Compressor GPU suite, C4/indexer/C128, Stage1/2 | 27 passed |
| Original FP8 code, BS4/context4096, PW versus FULL | Eight ranks each replayed FULL 512 times; all 1028 selected raw logprobs equal |
| Original code, warm decode step PW versus FULL | 25.683083 ms versus 24.406056 ms on the same H100 node |
| Paged state, PW, prefix disabled versus enabled | All 1028 selected logprobs equal; four repeated requests each hit 2048 tokens |
| Paged state, all four prefix/PW/FULL combinations | Selected raw logprobs equal to the original release; eight-rank FULL replay observed |
| Prefix forks, BS1/4/16 with varied suffix lengths | Each request hits 2048 tokens; cold/hit selected logprobs exactly equal |
| Same-batch shared cold prefix, reset and slot reuse | Selected logprobs exactly equal to isolated cold references |
| Real cache eviction and reconstruction | 2834 hashed blocks evicted from a 2142-page pool; BS16 rebuild has zero changed logprobs |
| Mixed scheduling and dynamic FULL batches | Every rank observes 1462 mixed-layer calls and FULL replay at BS1/4/16 |
| 128K, BS16, prefix off, FULL, chunk8192 | Two rounds pass; 16400 selected logprobs equal to the previous release; warm step 31.611086 ms, allocated peak 39.645948 GiB/rank |
| 128K, BS16, prefix off, FULL, chunk131072 | Two rounds pass; selected logprobs equal; warm step 31.581284 ms, allocated peak 66.545445 GiB/rank |
| 128K, BS16, prefix on, FULL, chunk8192, 2 GiB pool | Two rounds pass, selected logprobs equal; warm step 31.601563 ms, allocated peak 39.645948 GiB/rank; complete long prefixes do not stay resident |
| 128K, BS16, prefix on, FULL, chunk32768, 2.25 GiB pool | Two rounds pass, all 16400 selected logprobs equal; warm step 31.570760 ms, allocated peak 44.667744 GiB/rank; native admission retained |
| 128K, BS16, resident prefix, final installed code, 24 GiB pool | All 16 requests hit 129024 tokens; all 16400 selected logprobs equal to cold and historical release; warm step 31.581073 ms |
| Prefix/FULL with V3 communication, BS4/context4096 | Warm decode step 24.689652 ms; actual routes enabled on all ranks |
| DCP1/2/4 prefix/FULL compatibility | Two rounds pass, cold/hit repeat-exact, eight ranks each replay FULL 512 times; native prefill fallback; DCP1 pool 3 GiB, DCP2/4 pool 2 GiB |
| New CPU regressions plus type/style gates | 24 tests pass; full pre-commit and mypy 3.12 pass |
| Final installed cache/tools, padding, GPU compressor, collectives | 107 + 9 + 27 + 240 cases pass; short/long worker audits verify the installed commit and real routes on eight ranks |
| Direct paged-state memcheck, six C4/indexer/C128 decode/prefill cases | Full kernel instrumentation, exact CPU oracle and packed backing/null/hole checks; ERROR SUMMARY: 0 errors |

The executable implementation tested above is
`fa3b18ecea1e4ec1a9ab8c41a2b73c87744f0e23`. Subsequent documentation and
fixed-pool preset changes retain identical `vllm/`, `csrc/`, tests and tools.
The final source/native installation identity is in the companion manifest.
In the separate 24 GiB resident-prefix case, allocated peak is 61.645948 GiB/rank
and minimum sampled physical free is 15.106445 GiB. The allocated difference
from the 2 GiB run is exactly the additional 22 GiB of pool capacity.

The quoted latencies are controlled decode completion intervals, not complete
generation latency or TTFT. The original PIECEWISE/FULL pair shares one node;
other rows use different nodes and do not establish a paired speedup. Prefix
forks avoid 2048/4095 prompt tokens per full-length request. First-run JIT makes
their wall-clock times unsuitable for a clean prefill speedup claim. Selected
token equality also gives zero response log-PPL difference; this is not a
full-vocabulary KL measurement or a TP8-versus-DCP8 equality claim.

Diagnostics: DFW jobs `22836393` (original graph probe), `22836792` (initial
unit/GPU kernels), `22837029` (four combinations), `22837994` (long prefix-off),
`22840170` (prefix forks, eviction and long prefix-on), `22840773` (DCP1),
`22841124` (CPU gates), and `22840756` (checkpoint-publication red/green).
Final installed-model/worker evidence is in `22842315`; resident long-prefix
evidence is in `22841888`, direct all-kernel memcheck in `22844231`, and the
CPU fixed-pool admission reconstruction in `22842850`. The earlier pytest
memcheck fixture did not complete and was replaced by the direct CPU-oracle
fixture; its partial output is not a passing result.
The 32K/2.25 GiB long test is `22842702`; the same job also contains the short
paired V3-selector comparison recorded in the companion report.

The model is the same 43-layer R9 snapshot used by the earlier release.
Historical RL token streams provide controlled prompts and forced continuations;
this is inference acceptance, with no RL optimizer allocation. Raising the R9
runtime context limit for capacity testing does not establish native long-context
model quality or change the learned weights/RoPE parameters.

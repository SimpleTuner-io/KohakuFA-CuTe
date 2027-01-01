# HDiT+ global attention on H100 SXM

At 4,096 image tokens on a 600 W H100 SXM, the optimized schedule reduced
forward plus backward time by **26.9%** on a captured layer from a
synthetic HDiT+ student. The student plus three teacher forwards took
**4.85%** less time. The two Kohaku schedules returned identical results.
Both exceed the [ideal FP64 dQ limit](#captured-model-inputs) on this layer.

The [bucketed image study](#bucketed-image-sizes) covers other lengths.
At 4,104 tokens the compiled workload took **4.91%** less time than the
previous schedule and **2.55%** less than the Flash-global comparison.

## Captured global image attention at 4,096 tokens

The compiled student supplied the complete BF16 inputs from its first
image attention backward. This includes Q and K after rotary embeddings,
the strided V projection and the actual output gradient. The batch had
32 examples, 24 heads, 4,096 queries and keys, head width 64 and scale
0.125. Q, K and dO were contiguous. V had strides (6291456, 64, 1536, 1).

| Schedule | Forward, ms | Backward, ms | Joint, ms | Joint MAD, ms |
| --- | ---: | ---: | ---: | ---: |
| Previous Kohaku | 14.869 | 58.877 | 73.956 | 1.455 |
| Complete tiles | 13.641 | 40.331 | 54.062 | 0.982 |
| PyTorch Flash | 15.484 | 43.374 | 58.832 | 1.340 |

Backward time fell 31.5% relative to the previous schedule. The joint
time was 8.1% lower than PyTorch Flash. Complete tiles had the lowest joint
time in all 12 warmed CUDA graph rounds, covering each of the six backend
orderings twice. Each window ran three pairs. Columns show independent
medians and the joint median absolute deviation (MAD). This comparison
includes all attention kernels and gradient preparation. The model times
below also include projections and rotary embeddings.

The previous schedule disables only the new image selector. Flash uses
PyTorch's Flash SDPA backend and has a different rounding policy.

## Compiled model

The 733,573,505-parameter HDiT+ model used synthetic 512 × 512 images,
generated BF16 weights, batch 32, two loops of 16 coarse layers and regional
Inductor compilation with two-block checkpointing. Pixel sizes were 2, 4, 8
and 16. The two text streams contained 80 and 412 valid tokens in 768 slots.
Text and neighborhood attention used Kohaku in all three runs. Only global
image attention varied.

| Global backend | Forward | Backward | Student | Teacher ×3 | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous Kohaku | 2.035 | 7.140 | 9.179 | 5.807 | 14.986 |
| Complete tiles | 1.996 | 6.577 | 8.574 | 5.686 | 14.259 |
| PyTorch Flash | 2.000 | 6.695 | 8.694 | 5.694 | 14.388 |

Times are seconds from six warm rounds covering all six backend orderings.
All runs used the same inputs and weights, with seed 118. The student
includes both decoded outputs and the velocity and pixel-grid losses.
Backward includes checkpoint replay. The teacher group contains conditional,
null and conditional no-grad forwards. Combined time adds the median student
time to the median teacher group time.

Combined time fell **4.85%** relative to the previous
schedule and 0.89% relative to the Flash-global control.
Both comparisons favored complete tiles in all six paired rounds. The
reduction relative to previous Kohaku ranged from 4.66% to 5.05% by round.
The measurement excludes loading, compilation, target construction, EMA
switching, text encoding, optimizer updates and distributed communication.
This single-GPU model workload cannot establish training throughput or
convergence.

The two Kohaku schedules produced identical student outputs, all 432
parameter gradients and all three teacher outputs. Peak allocated memory in
the student was 36.16 GiB for both.

### Where the time went

A separate compiled student trace recorded 32 image forwards, 32 checkpoint
replays and 32 image backward calls. Each policy also made 41 text calls in
each phase. Summed dK/dV kernel time fell from 1,421 to 745 ms and dQ from
648 to 598 ms. These are sums from one instrumented student per backend.
The model timing table uses the separate uninstrumented runs.

### Other schedules

A follow-up comparison tested four-way forward loop unrolling and reuse
of packed BF16 probabilities in dK/dV. Both helped in a replay with five
forwards per backward. On the compiled model, combined time was
0.006% lower with unrolling alone and 0.111% lower with both changes.
The gain varied in sign across paired rounds. The selected schedule
keeps the original loop structure and probability representation.

## Random-input benchmark

For comparison, the same BF16 shape and strides with normally distributed
inputs gave the following timings in milliseconds.

| Schedule | Forward | Backward | Joint | Joint MAD |
| --- | ---: | ---: | ---: | ---: |
| Previous Kohaku | 14.776 | 59.417 | 74.446 | 0.597 |
| Complete tiles | 13.597 | 40.447 | 54.003 | 0.581 |
| PyTorch Flash | 15.997 | 43.539 | 59.536 | 0.613 |

The complete-tile schedule reduced joint time by **27.5%**,
including a 31.9% reduction in backward. The joint time was lower
in all nine paired rounds. The table shows independent medians from
nine warmed CUDA graph windows of 3 pairs each. Each round rotated the
three implementations.

The [benchmark](../benchmarks/experiments/hopper/hdit_global.py) uses identical
seeded inputs for all three replays, changes them after capture and overwrites
destinations with NaNs before validation. Graph capture, compilation, reference
calculations and profiling are outside the measured windows.

### Layout and batch checks

Joint medians in milliseconds. Smaller batches use seven rounds each. The
transposed case uses sequence-major projections for all four operands.

| Batch | Layout | Previous | Complete tiles | Flash | Reduction vs previous |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | rotary | 2.484 | 1.708 | 1.949 | 31.2% |
| 1 | transposed | 2.473 | 1.745 | 1.894 | 29.4% |
| 4 | rotary | 8.988 | 6.910 | 7.780 | 23.1% |
| 4 | transposed | 8.926 | 6.782 | 7.655 | 24.0% |
| 8 | rotary | 18.596 | 12.821 | 15.115 | 31.1% |
| 8 | transposed | 18.872 | 12.995 | 15.123 | 31.1% |
| 16 | rotary | 37.668 | 25.379 | 30.532 | 32.6% |
| 16 | transposed | 37.394 | 25.866 | 30.338 | 30.8% |
| 32 | rotary | 74.446 | 54.003 | 59.536 | 27.5% |
| 32 | transposed | 75.133 | 54.094 | 58.783 | 28.0% |

## Numerical checks

### Random inputs

Every output and Q, K and V gradient in the random-input matrix matched
the previous schedule exactly. The table reports the maximum relative L2
error across the matrix. Each component had to stay below 1% independently
for every batch element and head. The rounded reference uses the actual
BF16 forward output for the FP32 output-gradient dot product.

| Component | FP64 | Rounded reference |
| --- | ---: | ---: |
| O | 0.238% | 0.238% |
| dQ | 0.299% | 0.167% |
| dK | 0.291% | 0.167% |
| dV | 0.248% | 0.167% |

The [ordinary arithmetic](../docs/precision.md) preserves the unscaled
maximum and log normalization separately. It shifts before scaling, rounds
the reconstructed probability to BF16 before forming dS, rounds dS for the
products, and scales dQ and dK after FP32 accumulation. No correction terms
or mask semantics change.

### Captured model inputs

The 1% FP64 check **failed for dQ on all 768 batch/head pairs** for
both Kohaku schedules and for Flash. The two Kohaku schedules each
reproduced the model output and three gradients exactly. Their dQ error
ranged from 1.23% to 3.07% against ideal FP64. Both Kohaku schedules
passed the rounded check for every component. The table gives maximum
relative L2 errors.

| Component | Kohaku vs FP64 | Kohaku vs rounded | Flash vs FP64 |
| --- | ---: | ---: | ---: |
| O | 0.186% | 0.186% | 0.186% |
| dQ | 3.067% | 0.167% | 3.045% |
| dK | 0.340% | 0.167% | 0.308% |
| dV | 0.237% | 0.167% | 0.237% |

Both Kohaku schedules saved identical unscaled maxima, log normalization and
`delta = sum(FP32(O) * FP32(dO))`. Substituting only the saved delta
in the ideal FP64 dQ equation reproduced 1.21% to 3.06% error. Almost all of that
effect comes from using the actual BF16 output. Accumulating the dot
product in FP64 on that same output changed dQ by less than 0.0001%
of the ideal norm. Rounding only P or only dS produced at most 0.12%
error. An independent CPU replay on the first example agreed. The
optimized schedule keeps the original arithmetic and thresholds.

## Kernel evidence

The [selector](../src/kohakufa_cute/h100_image.py) checks for a full H100
SXM and the aligned, unmasked, noncausal BF16 schedule. At 4,096 tokens
all tiles are complete, so the kernel skips redundant bounds checks.
The dK/dV kernel stages the query maximum, log normalization and
output-gradient dot product once per tile in shared memory.

Nsight Systems recorded one forward, one dQ and one dK/dV kernel for both
eager execution and graph replay. Neither path added a GPU copy. Each kernel
used 128 threads per block, with 64 blocks per batch and head.

| Kernel | Registers per thread | Dynamic shared bytes | Block limit per SM |
| --- | ---: | ---: | ---: |
| Forward | 95 → 90 | 41,984 | 5 |
| dQ | 128 → 124 | 50,176 | 4 |
| dK/dV | 211 → 158 | 50,176 → 51,200 | 2 → 3 |

The limits come from the CUDA occupancy API on the emitted cubins and
actual launch sizes. They describe capacity. Hardware counters were
unavailable. In the dK/dV loop, 96 static global load instructions gave
way to three asynchronous global-to-shared copies and shared reads.
The 16 HGMMA instructions per 64 queries stayed the same. The timing tables
use uninstrumented runs.

Memcheck passed on the full path. The same kernels on a three-tile
problem also passed memcheck, racecheck, synccheck and initcheck.
GPU tests covered cache reuse across both tails, signed and zero scales,
changed graph inputs, masks, GQA and the existing directed precision cases.

## Bucketed image sizes

This follow-up used a separate full 600 W H100 SXM with the same software
versions. Each comparison uses one process on one GPU. Compare schedules
within a run, as clocks and power limiting can vary across machines.

A 4 × 4 patch projection and a 2 × 2 merge give one coarse token per
8 × 8 pixels. For example, 456 × 576 produces 57 × 72 = 4,104 tokens.
The compiled host checks both lengths at every launch, even if a cached
program first ran on a different size. Equal lengths from 192 through
4,224 cover 3 to 66 tiles per axis. Multiples of 64 use the complete
schedule. All other eligible lengths keep memory bounds on partial tiles.

Forward checks individual keys only in the final, incomplete tile.
The dQ kernel also excludes padded keys. Padded output rows are discarded.
In dK/dV, the last tile stages positive infinity for missing queries'
log normalization, with zero maximum and zero output-gradient dot product.
This gives zero probability even at zero scale. It also keeps per-element
query bounds checks out of the dK/dV loop. No input padding or extra
device launch is required.

### Captured layer at 4,104 tokens

The compiled student supplied the full B32 rotary layer with contiguous
Q, K and dO, and V strides (6303744, 64, 1536, 1). Each CUDA graph window
ran three pairs. All six backend orderings ran twice after warmup.

| Schedule | Forward, ms | Backward, ms | Joint, ms | Joint MAD, ms |
| --- | ---: | ---: | ---: | ---: |
| Previous Kohaku | 14.899 | 60.085 | 74.830 | 1.352 |
| Partial tiles | 14.646 | 41.225 | 55.860 | 1.153 |
| PyTorch Flash | 15.501 | 48.980 | 64.421 | 1.134 |

Partial tiles reduced joint time by **25.35%** versus previous Kohaku
and **13.29%** versus Flash. They won all 12 paired rounds against each.
The two Kohaku schedules returned identical O, dQ, dK and dV and saved
identical maxima, log normalization and output-gradient dot products.

As at 4,096, **all 768 dQ comparisons exceeded the 1% limit against ideal
FP64** for both Kohaku schedules and Flash. The maximum was 3.231% for
Kohaku and 3.214% for Flash. Replacing only the ideal O with the rounded
BF16 output in the dot product accounts for up to 3.222%. Against the
rounded reference the maximum dQ error was 0.167%. Every other component
passed independently against both references for Kohaku.

### Compiled model at 4,104 tokens

The student and teacher used the same setup as the 4,096-token study
with 456 × 576 images and pixel sizes 2, 4, 8 and 2. Eight warmed rounds
put each of the four backends in each position twice. The first candidate
checked key bounds on every tile. The final version moves those checks
to the last tile in forward. Times are seconds. The previous schedule is
the generic path used at this length before the extension.

| Global backend | Forward | Backward | Student | Teacher ×3 | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous Kohaku | 2.079 | 7.289 | 9.368 | 5.892 | 15.260 |
| First candidate | 2.065 | 6.751 | 8.816 | 5.851 | 14.667 |
| Partial tiles | 2.032 | 6.714 | 8.746 | 5.764 | 14.511 |
| PyTorch Flash | 2.052 | 7.001 | 9.052 | 5.838 | 14.891 |

Combined time fell in all eight paired rounds against each control.
The reduction ranged from 4.71% to 5.15% versus previous Kohaku and
2.38% to 2.84% versus Flash. Limiting forward checks to the last tile
reduced combined time by 1.07% relative to the first candidate.
The three Kohaku runs matched on both student outputs, all 432 parameter
gradients and all three teacher outputs. Each peaked at 36.22 GiB.

The separate student trace counted 32 image forwards, 32 checkpoint
replays and 32 backwards. The summed dK/dV time fell from 1,439 to
767 ms and dQ from 663 to 615 ms. The static inner loop retained
16 HGMMA instructions per 64 queries. It replaced 96 global loads
with three asynchronous copies and shared reads. Hardware counters
were unavailable.

For the partial-tile dK/dV kernel, register use fell from 211 to 165 per
thread. Dynamic shared memory grew from 50,176 to 51,200 bytes. The CUDA
driver reported a limit of three resident blocks per SM, up from two.
The dQ kernel used 126 registers per thread, down from 128, with the same
four-block limit. Forward used 95 registers and had a five-block limit in
both versions. These limits describe capacity. The compiled model,
isolated layer and Nsight Systems runs used matching cubins.

### Other compiled image sizes

Each row compares the previous and optimized Kohaku schedules at a fixed
image size. The runs used the same B32 student and three teacher forwards
as above. We alternated the two schedules after warmup. The last column
counts rounds in which the optimized student plus teacher group finished
sooner. Times add the two phase medians. Pixel sizes repeat across the
batch. The 4,070-token case uses a single pixel size.

| H × W | Tokens | Pixel sizes | Previous, s | Image, s | Reduction | Paired wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 368 × 720 | 4,140 | 2, 4, 8, 16 | 15.5021 | 14.8298 | 4.34% | 6/6 |
| 480 × 544 | 4,080 | 2, 4, 8, 16 | 15.0777 | 14.3436 | 4.87% | 6/6 |
| 440 × 592 | 4,070 | 1 | 15.1328 | 14.4301 | 4.64% | 4/4 |
| 416 × 624 | 4,056 | 2, 4, 8, 16 | 15.0348 | 14.3282 | 4.70% | 6/6 |
| 256 × 256 | 1,024 | 2, 4, 8, 16 | 3.0343 | 2.9999 | 1.13% | 6/6 |
| 224 × 288 | 1,008 | 2, 4, 8, 16 | 2.9887 | 2.9554 | 1.12% | 6/6 |
| 128 × 128 | 256 | 2, 4, 8, 16 | 0.8245 | 0.8210 | 0.42% | 4/6 |
| 112 × 144 | 252 | 2, 4, 8, 16 | 0.8290 | 0.8259 | 0.37% | 5/6 |

Across the five new lengths above 4,000, including 4,104, the compiled
workload took **4.34% to 4.91%** less time and won all 30 paired rounds.
At 1,008 and 1,024 tokens the reduction was about 1.1%. At 252 and 256
tokens the change was under 0.5% and varied in sign across rounds.
Each of the nine comparisons matched both student outputs, all 432
parameter gradients and all three teacher outputs exactly. The traces
confirmed the expected kernels for forward, replay and backward.

### Random inputs and dispatch boundaries

The B32 rotary benchmark used nine warmed, rotating graph windows per
backend and length. Joint times include forward, backward and preparation.
The generic control disables the image selector even at 4,096. The
complete-tile and fallback device code matched the original build exactly.

| Tokens | Generic, ms | Image, ms | Flash, ms | Reduction vs generic |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 0.492 | 0.345 | 0.510 | 29.9% |
| 1,024 | 5.267 | 3.683 | 4.742 | 30.1% |
| 4,056 | 73.871 | 51.726 | 65.296 | 30.0% |
| 4,096 | 74.524 | 53.987 | 60.017 | 27.6% |
| 4,104 | 75.397 | 55.638 | 65.642 | 26.2% |

A separate B32 sweep of 16 lengths from 192 through 4,224 reduced joint
time by 21.4% to 34.9%. Forward alone was 4.9% slower at 192 and 2.1%
slower at 1,023. Every output and gradient in both sweeps matched the
generic path exactly and passed the per-head FP64 and rounded checks.

A separate B32 graph sweep included 58 lengths, five with complete tiles
and 53 with partial tiles. Each of the six backend orders ran twice.
At the 57 lengths other than 4,096, joint time fell by 21.0% to 28.8%
relative to the generic control. Forward alone improved at 40 of 57
lengths and regressed by up to 1.1%. A second timing window replayed
two forwards, one backward and three more forwards on the same operands.
This group took 12.1% to 17.6% less time at the 57 lengths. It measures
attention alone. The 4,096-token path kept its original device code.

At 252, 256, 1,008, 1,024, 4,080 and 4,104 tokens, a further 54 cases
covered batches 1, 4, 8 and 16 with both layouts and batch 32 with
all four inputs transposed. Each case used six alternating graph rounds.
Joint time fell by 15.2% to 35.5% relative to the generic schedule.
Four of these cases had slower forward medians, by up to 2.0%.
All 58 rotary and 54 additional cases returned identical Kohaku outputs
and gradients, with less than 0.33% error on every head against both
references.

A B1 sweep covered all 64 possible tile remainders near each end of the
range and near 4,096. All 192 cases reproduced the generic results after
changing graph inputs. Nsight Systems verified the complete, partial and
fallback kernels on 72 warm cache hits, including unequal lengths.

Compute Sanitizer memcheck passed at batch 1 for 4,095, 4,096, 4,097,
4,104, 4,223 and 4,224 tokens. At 192, 193, 252, 255 and 256 tokens,
memcheck, racecheck, synccheck and initcheck passed with all results
matching a separately run generic control.

## Reproduction

Reproduce the random-input matrix with the [Hopper benchmark instructions](../benchmarks/experiments/hopper/README.md#hdit-global-image-attention-on-h100-sxm)
on a full H100 80GB HBM3, 132 SMs, SM90, 600 W. This run used Python 3.13.18,
driver 595.112.13, PyTorch 2.15.0+cu132, Triton 3.9.0,
CuTe DSL 4.8.1 and TVM FFI 0.1.15.post0.
Each comparison ran in one process on one GPU. The clocks varied under
sustained load. Compare timings within each workload on this host.

The original 4,096-token kernel and selector build on revision
`187c95ebd7a1f26963e61abb0f663efc910c8a52`. The following digests identify the
standalone sources and the model used in the separate application run.

| Source | SHA-256 |
| --- | --- |
| [Kernel](../src/kohakufa_cute/kernels.py) | `0cdb1de7a895494e3645f58f7f0df6c72186a61d298a68fb6809153688834f09` |
| [Selector](../src/kohakufa_cute/h100_image.py) | `36ea8397bbc484e72bd39d4af496d01fa51e77feea9cae2ec050c813e84b7ced` |
| Model transformer | `157892c970e90f2ee1f5bbab55a5fa6143aef90208c0247130f0c208a996860e` |

The bucketed follow-up builds on `ab2987433ede45dc2b1eda0747e0d7ba1d215243`.
The model transformer and runtime versions were unchanged.

| Source | SHA-256 |
| --- | --- |
| [Kernel](../src/kohakufa_cute/kernels.py) | `f4aff6489f2421c44f7c1d9aad3772b9c64178b2d883698375d08e7bfd8df2e4` |
| [Selector](../src/kohakufa_cute/h100_image.py) | `02ef1f52c319a7cc5561876336bcf5cc09a3911249dbd1d87269201fbe4f11b7` |
| [Benchmark](../benchmarks/experiments/hopper/hdit_global.py) | `3f814a63612b91b7a5aa0eeab98457f0dd59defaffae62f572fcfd01490a73df` |

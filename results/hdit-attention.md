# HDiT+ global attention on H100 SXM

On a 600 W H100 SXM, the optimized schedule reduced forward plus backward
time by **26.9%** on a captured layer from a synthetic HDiT+ student. The
student plus three teacher forwards took **4.85%** less time. The previous
and optimized Kohaku schedules returned identical results. Both retain
a [dQ accuracy limit](#captured-model-inputs) relative to ideal FP64.

## Captured global image attention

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
SXM and the aligned, unmasked, noncausal BF16 schedule. The compiled
host code checks that both lengths are 4,096 at every launch, including
on cache hits. Only this branch skips redundant bounds checks. The
dK/dV kernel stages the query maximum, log normalization and
output-gradient dot product once per tile in shared memory. The fallback
retains the previous machine code for other lengths.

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

## Reproduction

Reproduce the random-input matrix with the [Hopper benchmark instructions](../benchmarks/experiments/hopper/README.md#hdit-global-image-attention-on-h100-sxm)
on a full H100 80GB HBM3, 132 SMs, SM90, 600 W. This run used Python 3.13.18,
driver 595.112.13, PyTorch 2.15.0+cu132, Triton 3.9.0,
CuTe DSL 4.8.1 and TVM FFI 0.1.15.post0.
Each comparison ran in one process on one GPU. The clocks varied under
sustained load. Compare timings within each workload on this host.

The measured kernel and selector build on revision
`187c95ebd7a1f26963e61abb0f663efc910c8a52`. The following digests identify the
standalone sources and the model used in the separate application run.

| Source | SHA-256 |
| --- | --- |
| [Kernel](../src/kohakufa_cute/kernels.py) | `0cdb1de7a895494e3645f58f7f0df6c72186a61d298a68fb6809153688834f09` |
| [Selector](../src/kohakufa_cute/h100_image.py) | `36ea8397bbc484e72bd39d4af496d01fa51e77feea9cae2ec050c813e84b7ced` |
| Model transformer | `157892c970e90f2ee1f5bbab55a5fa6143aef90208c0247130f0c208a996860e` |

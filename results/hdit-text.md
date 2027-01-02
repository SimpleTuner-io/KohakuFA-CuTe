# HDiT+ text cross-attention on H100 SXM

For a batch of 32 synthetic 512 × 512 images with 492 visible text
tokens, the patched HDiT+ caller reduced the median time for a student
pass with backward and three teacher forwards by **2.03%**, from
13.837 to 13.556 seconds. Student time fell by **1.01%**. Most of
the remaining gain came from the teacher pass with both text streams
absent.

On inputs captured at two HDiT+ text layers, compacting each prompt
and using the H100 mask schedule reduced projected forward plus backward
time by **30.7% for coarse queries** and **28.8% for fine queries** versus
packed PyTorch FlashAttention. These measurements include the packed
caller's query padding. They exclude the model's projections and the
one-time context preparation.

A caller that invokes `varlen_attn` directly bypasses Kohaku's SDPA
dispatcher. It needs to select the masked call explicitly. The experiments
below use separate caller changes. This library change leaves the
model and its choice of backend untouched.

For a deployment choice, compare the [model timings](#model-timings)
and the [teacher reuse experiment](#sharing-text-projections-across-teacher-loops).
The first caller has lower teacher memory use. The second reuses
projections during a two-loop teacher pass at a cost of 2.25 GiB.
At 512 × 512 its group time fell from 13.750 to 13.415 seconds
(2.44%) against its own packed control.
Both use the same student implementation. These are synthetic
single-GPU comparisons. Training quality and multi-GPU throughput
were outside the experiment.

## Use a shared key mask

The [Hopper backend guide](../docs/backends/hopper-blackwell.md#h100-sxm-text-cross-attention)
lists the exact shapes. The ordinary attention API accepts the original
mask with gaps. For two streams that share one context across multiple
blocks, group valid tokens once per prompt after any positional transforms
and substitution of the model's null token. This keeps tensor shapes fixed
and does not read token counts on the host.

```python
from kohakufa_cute import automatic_scaled_dot_product_attention
from kohakufa_cute.h100_text import compact_text_context

# Prepare once for all blocks. True means visible.
context, mask = compact_text_context(context, valid)
# In each block, project Q from the image and K and V from this context.
out = automatic_scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.125)
```

Compaction preserves the order of valid tokens within each prompt. It can
change FP32 reduction order by moving tokens across tile boundaries.
Key and value projections still run over 768 slots. Attention skips empty
tiles and masks partial tiles. A completely hidden prompt produces zero
output and zero gradients. The model decides whether to insert a visible
null token first.

## Schedule and arithmetic

The previous schedule classifies 64-key tiles as full, partial or hidden.
The specialized forward and dQ programs reuse that classification across
all heads and image queries. Each warp reads the twelve tile states and
uses two ballots to record the live and complete tiles. Both prefetch
and computation stop at the last live tile. For an empty prompt the
program pairs one inactive barrier arrival with its wait. The programs
mask score columns before the forward maximum and clear hidden dS
columns before conversion. Each dK/dV owner either skips a hidden tile
or traverses the image queries once and clears hidden rows before
storing both gradients. A partial final query tile has
zero-filled inputs and an infinite log normalizer in shared memory for
the missing queries.

The [ordinary precision contract](../docs/precision.md) applies. Forward
keeps the unscaled maximum and log normalization separate. Backward uses
the actual rounded output for the FP32 center, rounds P once to BF16
before forming dS and rounds dS once before the gradient products.
The scale is applied after FP32 dQ and dK accumulation.

## Model comparison protocol

The compiled model test uses the 733,573,505-parameter HDiT+ layout with
32 synthetic images per batch. Both variants use the same BF16 weights,
two text streams, a 7 × 7 neighborhood window, and the global image
and neighborhood paths from the image attention experiments. Coarse
blocks run twice. Each student decode contributes a velocity loss.
The timing includes the synthetic velocity target and the pixel grid
loss. Backward includes checkpoint replay, with interval and
segment stride both set to two. Inductor compiles the repeated blocks
with graph replay disabled.

The teacher proxy runs three no-grad forwards on the same model with
conditional, null and conditional text. It decodes only the final loop.
The standard null pass omits both streams, as the HDiT+ TwinFlow
classifier-free guidance caller does. A separate control supplies two
entirely masked streams, which go through normal token substitution
and attention.

Model initialization and synthetic inputs use seed 118.
Pixel sizes cycle through 2, 4, 8 and 16 at the square sizes and
96 × 128. At 456 × 576 the cycle is 2, 4, 8 and 2, so all sizes divide
both image dimensions.
The RGB head uses standard deviation 0.001 and the learned null embedding
uses seed 917 and standard deviation 0.287.

Each variant warms compilation, allocation and execution before eight
paired rounds alternating the order. CUDA events include prompt preparation,
projections, normalization, all blocks and output heads. The combined
measurement adds each round's student and teacher times before computing
the median. Separate profiler calls check the launches. The experiment
excludes data loading, text encoding, production training target
construction, optimizer and EMA updates, and multi-GPU communication.
It measures one GPU with generated weights and inputs.

The launch check distinguishes the two student decodes from the
teacher's single decode. An earlier run incorrectly expected 41 calls
in the null teacher pass. Its check failed and the timing was excluded.
The corrected harness requires 32 coarse and six fine text calls for
the original null path and zero for the shortcut.

The packed control sorts valid tokens into variable-length sequences
and adds a one-query padding sequence per prompt. The caller patch
compacts inside each prompt, applies Q/K RMSNorm before transposing
the heads and passes the resulting mask to SDPA. The output projection
then consumes a view instead of a flattened copy. When both text streams
are absent in a no-grad pass, the only key has probability one. The
caller still computes the BF16 value and output projections, then shares
the result across queries. This shortcut requires plain projections and
norms. The patch preserves the original routing for projection adapters,
projection hooks and gradient-enabled null calls.

### Model timings

The table gives median seconds per student and three teacher forwards,
with median absolute deviation in parentheses. Each row uses eight paired
rounds alternating execution order. Time saved compares the two group
medians. The 492-key prompts use 80 keys from the first stream and
412 from the second. Mixed masks cycle through 0, 4, 152, 492, 650 and 768 keys.
The model inserts one visible key for every empty prompt. The final
column counts rounds where the patched caller took less time.

| Image | Visible keys | Null input | Packed Flash (s) | Patched CuTe (s) | Time saved | Paired wins |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 512 × 512 | 492 | Absent | 13.837 (0.030) | 13.556 (0.033) | 2.03% | 8/8 |
| 456 × 576 | 492 | Absent | 14.191 (0.022) | 13.855 (0.037) | 2.37% | 8/8 |
| 456 × 576 | Mixed | Absent | 13.993 (0.025) | 13.634 (0.055) | 2.57% | 8/8 |
| 256 × 256 | 492 | Absent | 2.941 (0.014) | 2.879 (0.024) | 2.09% | 8/8 |
| 96 × 128 | Mixed | Absent | 0.632 (0.001) | 0.597 (0.007) | 5.44% | 8/8 |
| 512 × 512 | 768 | Absent | 14.012 (0.021) | 13.713 (0.026) | 2.14% | 8/8 |
| 512 × 512 | 492 | Masked | 13.769 (0.029) | 13.684 (0.024) | 0.61% | 7/8 |

The next table gives the separate student and teacher medians in
seconds. These first seven cases use the lower-memory caller, which
computes K and V in each coarse loop.

| Image | Keys | Null | Flash student | CuTe student | Flash teacher | CuTe teacher |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 512 × 512 | 492 | Absent | 8.306 (0.015) | 8.222 (0.027) | 5.531 (0.012) | 5.329 (0.010) |
| 456 × 576 | 492 | Absent | 8.528 (0.018) | 8.407 (0.027) | 5.667 (0.004) | 5.448 (0.006) |
| 456 × 576 | Mixed | Absent | 8.403 (0.020) | 8.256 (0.032) | 5.585 (0.005) | 5.378 (0.015) |
| 256 × 256 | 492 | Absent | 1.758 (0.005) | 1.729 (0.011) | 1.181 (0.011) | 1.148 (0.013) |
| 96 × 128 | Mixed | Absent | 0.395 (0.002) | 0.377 (0.003) | 0.236 (0.001) | 0.222 (0.003) |
| 512 × 512 | 768 | Absent | 8.457 (0.020) | 8.373 (0.019) | 5.548 (0.006) | 5.347 (0.013) |
| 512 × 512 | 492 | Masked | 8.279 (0.016) | 8.186 (0.017) | 5.483 (0.016) | 5.496 (0.006) |

The patched student finished ahead in all 56 pairs. For 512 × 512
with 492 keys and absent text in the null pass, student time fell by
1.01%. Forward including losses went from 1.928 to
1.919 seconds. Backward including replay went from
6.376 to 6.297 seconds.

The median time for the teacher pass with no text went from
1.786 to 1.585 seconds. The two conditioned passes together
took 3.741 and 3.746 seconds respectively.
Most of the group saving came from the absent-text pass. The peak allocated
memory during the student pass was 35.39 GiB for Flash and 35.48 GiB
for CuTe. Adding the separate student and teacher medians as in the
original profiling protocol gives 13.836 and 13.551 seconds.

When the caller supplied two entirely masked streams for the null
pass, group time fell by 0.61% and teacher time increased by 0.24%.
In both cases the conditioned teacher passes took about the same
time for the two implementations. At 256 × 256, however, the two
conditioned passes took 1.55% longer with the patch in the group
benchmark. The student and null pass were faster in all eight pairs.

### Conditioned teacher only

A separate test ran a single no-grad forward with both streams supplied
and no student pass. The table gives median milliseconds and median
absolute deviation for 12 alternating pairs per size. Each profiled call
used 38 text, 32 coarse image and six neighborhood attention operations.

| Image | Visible keys | Packed Flash | Compacted CuTe | Time saved | Paired wins |
| --- | --- | ---: | ---: | ---: | ---: |
| 256 × 256 | 492 | 408.553 (7.528) | 415.107 (4.110) | −1.60% | 5/12 |
| 96 × 128 | Mixed | 86.713 (1.249) | 83.222 (2.688) | 4.03% | 8/12 |
| 512 × 512 | 492 | 1,881.439 (10.149) | 1,881.037 (11.210) | 0.02% | 6/12 |

The slowdown at 256 × 256 appeared again. At 512 × 512 the medians
differed by less than a millisecond. The text kernels alone were
faster at both sizes in separate traces. These timings do not establish
a speedup for a conditioned teacher across sizes.

### Sharing text projections across teacher loops

A second caller variant computes each coarse block's K and V projections
once per conditioned no-grad forward. It reuses them in the second loop.
Q projection, K normalization, the attention call and the output
projection still run in both loops. The student, checkpoint replay and
null shortcut are unchanged. No projected values survive a model call.

In a three-way comparison the teacher ran 12 rounds per size, cycling
through all six orders twice. Times are medians in milliseconds with
median absolute deviation. The last columns count faster paired rounds
for the variant with reuse. All rows include text preparation.

| Image | Prompt | Flash | CuTe | CuTe with reuse | Saved vs CuTe | Saved vs Flash |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 256 × 256 | 492 | 401.130 (5.970) | 412.887 (3.937) | 397.654 (6.377) | 3.69% (10/12) | 0.87% (8/12) |
| 96 × 128 | Mixed | 87.598 (1.030) | 82.818 (1.282) | 74.456 (1.867) | 10.10% (12/12) | 15.00% (12/12) |
| 512 × 512 | 492 | 1,872.329 (6.317) | 1,873.884 (4.014) | 1,868.215 (7.304) | 0.30% (9/12) | 0.22% (8/12) |

The trace counted 431 calls to `aten::mm` with reuse and 463 without.
Both also called `aten::addmm` twice and launched 38 text attention
calls. At all three sizes the two CuTe predictions were bitwise equal.
Changing the prompt and one layer's weights produced new predictions
that again agreed exactly.

The K and V buffers hold 2.25 GiB at batch 32. Peak allocated memory
for the isolated teacher went from 3.134 to 5.384 GiB at 256 × 256,
3.260 to 5.510 GiB at 96 × 128 and 10.696 to 12.946 GiB at 512 × 512.
This test retained all three reference outputs during measurement.
At 512 × 512 the 0.22% difference from Flash is smaller than the median
absolute deviation for either variant. The larger gains at small sizes
come with a larger relative memory increase.

### Student and teacher groups with projection reuse

The following runs used the same eight-pair protocol as the first
model table. They compare the original packed caller with a caller
that combines compaction, the no-text shortcut and projection reuse.
Each row uses a fresh packed control. Use the three-way table above
to isolate the effect of reuse.

| Image | Keys | Flash group (s) | CuTe group (s) | Time saved | Paired wins |
| --- | --- | ---: | ---: | ---: | ---: |
| 256 × 256 | 492 | 2.913 (0.015) | 2.853 (0.017) | 2.05% | 8/8 |
| 512 × 512 | 492 | 13.750 (0.022) | 13.415 (0.025) | 2.44% | 8/8 |
| 456 × 576 | Mixed | 14.008 (0.046) | 13.676 (0.025) | 2.37% | 8/8 |

The next table shows the percent reduction in median time by phase.
The conditioned column includes both teacher calls with text. Memory
shows peak allocations in GiB for the original and patched callers.

| Image | Student | Teacher | Conditioned | Student peak | Teacher peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 × 256 | 0.89% | 4.24% | 0.14% | 10.91 → 10.98 | 3.12 → 5.37 |
| 512 × 512 | 1.45% | 3.91% | 0.30% | 35.39 → 35.48 | 7.84 → 10.09 |
| 456 × 576 | 1.38% | 3.95% | 0.31% | 35.45 → 35.54 | 7.85 → 10.10 |

At 256 × 256 the two conditioned passes took 800.2 and
799.1 ms. Their medians were close with reuse enabled. Each
size also had a separate check of the actual inputs and results of
all 64 coarse K and V projections across the two loops. Those tensors
and the final conditioned prediction matched the CuTe caller without
reuse exactly.

Relative norm differences against each row's packed control follow.

| Image | Student predictions | Parameter gradients | Conditioned teacher | Null teacher |
| --- | ---: | ---: | ---: | ---: |
| 256 × 256 | 1.847% | 0.293% | 1.626% | 0.132% |
| 512 × 512 | 1.805% | 0.193% | 1.622% | Exact |
| 456 × 576 | 1.578% | 0.179% | 1.410% | 0.135% |

### Model traces

For the first seven cases, student traces counted 41 text forwards, 41
checkpoint replays and 41 backward calls for each implementation. Both
kept 32 coarse image and nine neighborhood calls per phase. Only the
final loop decodes in the teacher, giving 32 coarse and six fine text
calls. With absent text the patched caller replaced all 38 one-key
attention calls with a value projection and an output projection per
block.

For the 512 × 512 split prompts, a separate student trace attributed
132.3, 126.9 and 443.3 ms to the Flash operators in forward, replay and
backward. The corresponding CuTe operations took 111.6, 104.0 and
321.2 ms. These totals follow kernel launches back to the attention
operators and omit surrounding preparation. They come from instrumented
runs outside the timing samples.

Text attention accounted for 8.53% of summed GPU activity time in the
packed trace and 6.51% in the compacted trace. Kernel launches, copies
and memory sets fell from 7,776 to 7,252. Across the single recorded
stream, gaps between consecutive GPU activities totaled 20.2 and
18.4 ms respectively. The 1,996 matrix product calls in each run
accounted for 3,017 and 3,095 ms. Coarse image attention accounted for
2,630 and 2,827 ms despite identical dispatch. These differences across
individual traces are why the paired, uninstrumented timings determine
the model result.

Inductor emitted 12 matrix multiplications per conditioned transformer
block in forward and 23 in backward for both variants. The specialized
path passes the attention output to its projection as a view. The
no-text shortcut uses ten matrix multiplications per block and projects
one value per image before broadcasting it over the query positions.

### Full model comparisons without projection reuse

These diagnostics compare the first seven cases with the packed caller
on the same synthetic batch. Each column gives the norm of the difference
divided by the norm of the original result. Student predictions include
both decodes. The gradient column combines all 432 parameter gradients.
Teacher outputs are grouped by whether the model received conditioning.
The comparison checks that all tensors are finite and have matching
gradient coverage. These differences do not establish which model output
is more accurate.

| Image | Keys | Null input | Student predictions | Parameter gradients | Conditioned teacher | Null teacher |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 512 × 512 | 492 | Absent | 1.805% | 0.193% | 1.622% | Exact |
| 456 × 576 | 492 | Absent | 1.808% | 0.194% | 1.626% | 0.135% |
| 456 × 576 | Mixed | Absent | 1.578% | 0.179% | 1.410% | 0.135% |
| 256 × 256 | 492 | Absent | 1.847% | 0.296% | 1.627% | Exact |
| 96 × 128 | Mixed | Absent | 1.663% | 0.449% | 1.493% | 0.129% |
| 512 × 512 | 768 | Absent | 1.806% | 0.204% | 1.621% | Exact |
| 512 × 512 | 492 | Masked | 1.805% | 0.193% | 1.622% | Exact |

The two implementations use different attention arithmetic. Compaction
can also change reduction order. For the model timings the mixed masks
include prompts with one substituted key. The projected Flash
[single-key diagnostic](#single-key-cancellation-in-the-packed-control)
records cancellation residuals separately. The independent 1% per-head
FP64 limit applies to the attention checks. These model differences do
not measure training quality or convergence.

### Changing prompts under regional compilation

The caller test selected `kohaku-fa-auto` through the training controller
and compiled the coarse and fine text layers at 4,104 and 16,416 queries.
Each layer ran seven mask patterns and then repeated the first. The
patterns included holes, empty prompts, fully visible prompts and each
stream alone. Changing the mask reused the same graph and native
programs for each layer. Restoring the original mask reproduced the output
and all 12 input and parameter gradients exactly. Hidden input tokens
received zero gradient. Adding a projection hook restored the previous
routing.

For the first two prompts of each call, the test checked the actual
projected inputs and incoming gradient. Maximum FP64 relative norm errors
over 480 batch-heads were 0.2197% for O, 0.3801% for dQ, 0.3983% for dK
and 0.2663% for dV.

### Absent text and decoder rounding

The original no-text pass uses one visible key with unmasked CuTe. In
each of 38 calls its attention result equaled the projected V at every
query. For four image sizes, the input and BF16 output of both the
value and output projections matched the shortcut exactly. The largest
row norm errors against FP64 were 0.1822% for the value projection and
0.1770% for the output projection, using the actual rounded input of
each operation.

In the isolated null diagnostic the final predictions matched exactly
at 512 × 512, 256 × 256 and 96 × 128. At 456 × 576 the relative
norm difference was 0.135% and the largest absolute difference was
0.00012207. Reusing the original
output projection rows left that difference unchanged.

A second comparison supplied identical inputs to both versions of
each compiled block. In the three decoder blocks, Inductor fused the
residual additions, RMS normalization and time modulation before the
MLP. Its saved Triton configurations used eight rows and 512 reduction
elements for the original path, and 64 rows and 64 reduction elements
for the broadcast path. Both used 16 warps. The image and text
projections and modulation inputs agreed exactly.

Across those three normalized MLP inputs, 1,757 BF16 elements in
1,753 rows differed. Each implementation was within 0.194% of FP64 in
relative norm on every affected row. An independent CPU check of 128
affected rows per block found a difference of at most one BF16 step.
Replacing just the inputs to the MLP projection with the original rows
restored exact agreement at all 38 blocks and at the final prediction.

At 96 × 128 the full model run showed a 0.129% relative difference
despite the exact result in the isolated check. A replay using the full
run's saved compiler settings and student warmup reproduced that
difference. The same two reduction layouts appeared in the three
decoder blocks. The image and text projections and modulation inputs
matched. This time 80 elements in 80 rows of the MLP inputs differed.
A CPU check of all 80 rows found at most one BF16 step between the
two versions and less than 0.185% relative norm error against FP64 for
either one. Substituting just the original MLP inputs again restored
the exact final prediction.

In the 256 × 256 group with reuse enabled, the no-text pass differed
from the original by 0.132%. The no-text shortcut never reuses K or V
across loops. The first 256 × 256 comparison used the same 64 × 64
normalization tile for both callers and had exact agreement. This
second run used the 8 × 512 and 64 × 64 layouts again.

The 256 × 256 replay with the saved settings confirmed agreement on
image and text projection outputs and time modulation. The normalized
MLP inputs differed in 423 elements across 423 rows, all in the three
decoder blocks. Maximum row norm error relative to FP64 was
0.1905% across both versions. A CPU check of 128 rows per block
found at most one BF16 step between the two versions. Restoring
only the original MLP inputs recovered the exact original prediction.

### Compiled text layers

This test includes the Q, K, V and output projections, Q/K RMSNorm,
attention and gradients for inputs and parameters. It starts with
prepared text, before projection. Each call also measured a separate
no-grad forward. The inputs used batch 32 with 492 visible keys and
4,096 coarse or 16,384 fine queries. Inductor compiled the text layer
without graph replay.

Each row reports independent median milliseconds from 24 rounds,
rotating and reversing the order. Parentheses give the median absolute
deviation. One earlier run failed when saving trace metadata after
the coarse timing. Its samples are excluded. The rerun fixed the
recorder and used the same seeds and code for all measured operations.

| Site | Policy | Forward | Backward | Forward + backward | No-grad forward |
| --- | --- | ---: | ---: | ---: | ---: |
| Coarse | Packed Flash | 7.107 | 17.359 | 24.846 (2.415) | 6.377 (0.252) |
| Coarse | Compacted CuTe | 6.498 | 14.151 | 20.772 (2.366) | 6.208 (0.630) |
| Coarse | CuTe with joined K/V | 6.216 | 13.398 | 19.633 (1.490) | 6.215 (0.676) |
| Fine | Packed Flash | 4.537 | 11.494 | 16.021 (0.276) | 4.093 (0.057) |
| Fine | Compacted CuTe | 3.864 | 8.470 | 12.335 (0.149) | 3.644 (0.072) |
| Fine | CuTe with joined K/V | 3.897 | 8.421 | 12.294 (0.221) | 3.620 (0.046) |

With separate projections, compacted CuTe cut joint time by 16.4% at
the coarse layer and 23.0% at the fine layer. It led in 23 and 24 of the
24 rounds respectively. For the first two prompts at each site, both
CuTe variants were within 0.291% of FP64 per head for O and each
attention gradient. The layer outputs, input and parameter gradients
were within 0.532% of the packed implementation by tensor norm. The
separate layer diagnostic required the norm of each difference to be
below 2.5% of the corresponding Flash norm plus 10⁻⁶.

The joined control concatenated the two projection weights on every
call. It reduced the matrix multiplications recorded across training
and the no-grad forward from 16 to 12. Its outputs matched those with
separate projections, and its context and projection gradients differed.
It beat separate projections in 17 of 24 coarse training rounds and 11
of 24 fine rounds. The no-grad coarse medians differed by 0.007 ms.

The next experiment joined K and V only in gradient-enabled coarse
blocks of the 512 × 512 model. All student and teacher predictions
matched the separate version exactly. The 432 parameter gradients met
a separate limit of 1% of each gradient norm plus 10⁻⁶. The largest
relative difference was 0.694%. The student trace showed 1,825 calls
to `aten::mm` with the join and 1,953 without it.

In eight alternating pairs, student time went from 8.169 (0.019)
to 8.187 (0.019) seconds and combined time from 13.475 (0.019) to
13.483 (0.025) seconds. The join won three pairs on each metric and
added 18 MiB to peak allocated memory. The caller keeps separate K and
V projections.

## Projected attention with packed Flash

In this matrix both paths start with the same synthetic BF16 projections
in sequence-major storage. Flash uses `varlen_attn` with one dummy query
per padding sequence. CuTe consumes the compacted 768-slot key mask.
Both paths include forward and all three gradients. Projection and
once-per-context preparation are outside the timing boundary.
The split prompts keep 80 and 412 keys. Ragged prompts cycle through
2, 4, 152, 492, 650 and 768 keys. Full prompts keep all 768.

The table reports median milliseconds per call, with median absolute
deviation in parentheses. CuTe finished ahead in 196 of 196
alternating paired rounds across 20 cases.

| Batch | Coarse queries | Mask | Rounds | Flash coarse | CuTe coarse | Flash fine | CuTe fine |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | 192 | split | 8 | 1.132 (0.068) | 0.516 (0.009) | 0.628 (0.014) | 0.412 (0.011) |
| 32 | 1024 | split | 12 | 3.19 (0.13) | 1.929 (0.080) | 2.82 (0.13) | 1.866 (0.048) |
| 32 | 4096 | full | 10 | 14.62 (0.76) | 10.40 (0.51) | 14.83 (0.54) | 10.15 (0.53) |
| 32 | 4096 | ragged | 10 | 9.83 (0.34) | 5.55 (0.16) | 9.29 (0.26) | 5.48 (0.12) |
| 32 | 4096 | split | 12 | 11.08 (0.52) | 7.14 (0.22) | 10.61 (0.42) | 7.12 (0.22) |
| 32 | 4104 | ragged | 10 | 9.92 (0.59) | 5.65 (0.24) | 9.46 (0.34) | 5.59 (0.17) |
| 32 | 4104 | split | 12 | 11.29 (0.38) | 7.22 (0.25) | 10.69 (0.35) | 7.09 (0.17) |
| 32 | 4224 | split | 8 | 11.73 (0.67) | 7.65 (0.51) | 10.95 (0.50) | 7.43 (0.39) |
| 8 | 193 | full | 8 | 0.317 (0.009) | 0.205 (0.008) | 0.247 (0.001) | 0.149 (0.001) |
| 8 | 193 | ragged | 8 | 0.252 (0.002) | 0.124 (0.001) | 0.168 (0.002) | 0.084 (0.001) |

The maximum FP64 relative norm errors across 8,160 batch-heads were
measured independently for each tensor. Both paths passed the same 1%
criterion and the checks for hidden dK and dV rows.

| Implementation | Output | dQ | dK | dV |
| --- | ---: | ---: | ---: | ---: |
| Compacted CuTe | 0.2322% | 0.5649% | 0.5660% | 0.2984% |
| Packed Flash | 0.2329% | 0.5160% | 0.5563% | 0.2984% |

## Comparison with the existing masked kernel

The specialized schedule won all 216 paired rounds across 28 cases.
Coarse attention uses 24 heads. Fine attention uses six heads and four
times as many image queries. Both use head dimension 64. The split mask
keeps slots 0–79 and 256–667 in each prompt. The mixed mask cycles through
1, 4, 152, 492, 650 and 768 visible keys with about one third in the first
stream. Full and empty masks cover the extremes.

Both implementations received identical projected Q, K, V and dO.
Q and K were contiguous in batch, head, sequence, channel order. V and dO
had sequence-major storage within each image. These CUDA graph measurements
include mask classification, saved statistics, attention forward and all
three gradients. They exclude graph capture, input preparation and model
layers. The table reports median milliseconds per forward plus backward
call, with median absolute deviation in parentheses.

| Batch | Coarse queries | Mask | Rounds | Previous coarse | CuTe coarse | Previous fine | CuTe fine |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | 192 | split | 10 | 1.047 (0.058) | 0.555 (0.012) | 0.921 (0.027) | 0.462 (0.003) |
| 32 | 1024 | split | 10 | 4.54 (0.34) | 2.16 (0.02) | 4.46 (0.20) | 2.10 (0.05) |
| 32 | 4096 | mixed | 8 | 13.17 (0.56) | 5.79 (0.12) | 13.96 (1.40) | 5.78 (0.16) |
| 32 | 4096 | split | 10 | 18.09 (2.30) | 8.04 (0.07) | 18.53 (1.02) | 8.22 (0.07) |
| 32 | 4104 | mixed | 8 | 13.64 (1.31) | 5.87 (0.05) | 13.75 (1.47) | 5.87 (0.06) |
| 32 | 4104 | split | 10 | 18.18 (1.36) | 8.23 (0.08) | 18.07 (1.52) | 8.09 (0.15) |
| 32 | 4224 | split | 10 | 18.47 (1.40) | 8.25 (0.17) | 18.62 (0.95) | 8.43 (0.11) |
| 16 | 1008 | mixed | 6 | 1.649 (0.084) | 0.784 (0.004) | 1.725 (0.097) | 0.748 (0.013) |
| 8 | 193 | empty | 6 | 0.079 (<0.001) | 0.065 (<0.001) | 0.056 (<0.001) | 0.037 (<0.001) |
| 8 | 193 | full | 6 | 0.396 (0.010) | 0.198 (0.001) | 0.320 (0.009) | 0.147 (0.002) |
| 8 | 193 | mixed | 6 | 0.219 (0.001) | 0.123 (0.002) | 0.160 (0.002) | 0.085 (0.001) |
| 4 | 256 | split | 6 | 0.156 (0.001) | 0.087 (<0.001) | 0.138 (<0.001) | 0.081 (0.001) |
| 1 | 193 | split | 6 | 0.068 (<0.001) | 0.042 (<0.001) | 0.102 (<0.001) | 0.048 (<0.001) |
| 1 | 4223 | split | 6 | 0.618 (0.011) | 0.309 (0.002) | 1.539 (0.003) | 0.512 (0.001) |

The [benchmark](../benchmarks/experiments/hopper/hdit_text.py) warms
compilation and execution, then alternates baseline and candidate order.
Each timing sample averages 3–50 graph replays. The number of replays
depends on the number of queries, heads and batch items. Numerical checks
and profiling run outside the timing windows.

All four tensors matched the previous kernel exactly. Across 8,100
batch-heads, the maximum independent FP64 relative norm errors were
0.2308% for output, 0.3900% for dQ, 0.4114% for dK and 0.2764% for dV.
Each component had a 1% BF16 limit and zero reference norms required
exact zero results.

For 510 batch-heads in the mixed cases, a single valid key made O equal
to V and both score gradients exactly zero. The independent
`rounded_reference` has a 100% relative dQ/dK discrepancy there. Its
separate FP32 GEMM for dP and sum for the center can differ by up to
7.63 × 10⁻⁶ on these inputs. Replaying all eight mixed cases reproduced
the residuals from that subtraction, with maximum absolute dQ and dK
differences of 3.06 × 10⁻⁶ and 3.64 × 10⁻⁵. The kernel evaluates the
center with the same matrix reduction as dP. The other mixed prompts
were within 0.231% of the rounded diagnostic. All original mathematical
accuracy limits remained in force.

## Replay of projected model inputs

For two text sites, replay used the same rounded Q, K, V and incoming
gradient captured from a compiled 512 × 512 synthetic student. Each of
32 images had 492 visible tokens. The coarse site had 24 heads and 4,096
queries, and the fine site had six heads and 16,384 queries. For the
compacted and packed variants the check restored the original token order
for dK and dV. All three implementations gave exactly zero gradients on
hidden keys.

| Maximum FP64 relative norm error across 960 batch-heads | Output | dQ | dK | dV |
| --- | ---: | ---: | ---: | ---: |
| Original mask, specialized CuTe | 0.2280% | 0.2790% | 0.2969% | 0.2387% |
| Compacted CuTe | 0.2281% | 0.2787% | 0.2989% | 0.2387% |
| Packed PyTorch FlashAttention | 0.2274% | 0.2295% | 0.2408% | 0.2387% |

The comparison used 20 rotating rounds of five CUDA graph replays.
Times are independent medians in milliseconds. The joint column includes
the median absolute deviation in parentheses. All variants started with
the same rounded projections and upstream gradient in sequence-major
storage within each image, matching the new caller. The timing includes
per-layer Flash query padding and its backward pass. It excludes the
once-per-context reorder, K/V packing and projection costs.

| Site | Policy | Forward | Backward | Joint |
| --- | --- | ---: | ---: | ---: |
| Coarse | Previous masked CuTe | 3.447 | 12.964 | 16.411 (0.403) |
| Coarse | Specialized CuTe | 2.311 | 5.775 | 8.086 (0.299) |
| Coarse | Compacted CuTe | 2.116 | 5.373 | 7.489 (0.398) |
| Coarse | Packed Flash | 2.811 | 8.030 | 10.814 (0.411) |
| Fine | Previous masked CuTe | 3.361 | 13.411 | 16.781 (0.406) |
| Fine | Specialized CuTe | 2.472 | 6.216 | 8.688 (0.649) |
| Fine | Compacted CuTe | 2.120 | 5.418 | 7.548 (0.241) |
| Fine | Packed Flash | 2.838 | 7.766 | 10.601 (0.644) |

Compacted CuTe finished ahead of packed Flash in 20 of 20 coarse rounds
and 19 of 20 fine rounds. The joint medians fell by 30.7% and 28.8%.
Packed Flash uses a different arithmetic policy. The acceptance checks
use independent FP64 equations.

### Removing the dummy queries from Flash

A second run tested whether the speed difference depended on the
caller's extra query rows. This control kept the padding **keys** in
separate sequences and set their query lengths to zero. All three
implementations overwrote the published outputs and gradients after
three replays with poisoned buffers. They met the same FP64 limits
on the 960 captured batch-heads and wrote zero hidden gradients.

The following joint times are medians in milliseconds with median
absolute deviation. Each of 24 rounds rotated the three variants and
used five graph replays per variant. The separate graph trace counted
kernel launches, memory sets and copies together.

| Policy | Coarse | Fine | GPU operations per forward and backward |
| --- | ---: | ---: | ---: |
| Flash with dummy queries | 10.373 (0.352) | 10.083 (0.389) | 16 |
| Flash with zero-length padding queries | 10.034 (0.430) | 9.825 (0.510) | 10 |
| Compacted CuTe | 7.276 (0.278) | 7.330 (0.308) | 4 |

Removing the extra queries saved 3.3% on coarse calls and 2.6% on fine
calls. Compacted CuTe reduced time by 27.5% and 25.4% relative to that
faster Flash control and finished ahead in all 24 rounds at both sites.

### Forward-only controls

To separate the cost of query padding from the attention kernel, the
same projected sites were also measured without autograd. All inputs
were in sequence-major storage within each image and the context and
key lengths were already prepared. Times in milliseconds are medians
of 24 rotating rounds of 16 CUDA graph replays. Parentheses show
median absolute deviation.

| Forward policy | Coarse | Fine |
| --- | ---: | ---: |
| Packed Flash with dummy queries | 2.820 (0.095) | 2.770 (0.107) |
| Packed Flash with zero-length padding queries | 2.426 (0.068) | 2.452 (0.076) |
| Flash with `seqused_k` | 2.417 (0.101) | 2.403 (0.103) |
| Compacted CuTe | 2.022 (0.041) | 1.995 (0.043) |

CuTe finished ahead of the `seqused_k` control in all 24 rounds at both
sites. Both launched two kernels in the profiled graph. All four paths
met the output norm gate. These times exclude the rest of the teacher.

## Single-key cancellation in the packed control

With only one visible key, every query reads the same V. The exact
gradients of the scores are zero. The packed Flash control failed the
zero-norm check in two mixed-mask comparisons, one with batch 8 and
193 queries and the other with batch 32 and 4,096 queries. All 192 singleton batch-heads had
small nonzero dQ and dK. Their largest absolute components were
2.51 × 10⁻⁶ and 2.25 × 10⁻⁵. Both implementations returned exactly V
and their worst singleton dV norm error was 0.203%. CuTe returned exact
zeros for dQ and dK. A relative error with a zero denominator cannot
quantify the size of a cancellation residual. These two comparisons
contribute no timings. The same 1% criterion and exact-zero check apply
to every case in the timed matrices.

## What executed

Nsight Systems showed four CuTe launches in both eager execution and
graph replay at each site. One classifies the mask and the others compute
forward, dQ and dK/dV. The measured packed caller issued ten kernels,
five memory sets and one 384 MiB copy per forward and backward pair. Four
of those kernels were the Flash forward, center, main backward and dQ
conversion kernels. These counts apply to the projected calls. Inductor
can fuse preparation in the model.

The table uses the exact coarse kernel symbols in the trace and loaded
CUPTI modules. The loop columns count static SASS instructions between
the attention loop target and backedge for the same 64 × 64 tile, 128
threads and 64 channels. They include predicated code. Counts do not
measure issued instructions, memory traffic or stall time.

| Owner | Registers per thread | Dynamic shared memory in KiB | Loop LDG | Loop HGMMA | Warpgroup waits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous forward | 113 | 41 | 34 | 8 | 2 |
| Text forward | 93 | 41 | 16 | 8 | 2 |
| Previous dQ | 119 | 49 | 34 | 12 | 3 |
| Text dQ | 122 | 49 | 16 | 12 | 3 |
| Previous dK/dV | 199 | 49 | 130 | 16 | 4 |
| Text dK/dV | 159 | 50 | 0 | 16 | 4 |

The forward and dQ prologues each add two PTX ballots and a leading-zero
count. The dQ prologue uses four HGMMA instructions to compute the
center from the rounded output. Each CuTe owner has two initial TMA
load instructions and two more in the loop. The dK/dV owner tests
visibility before the initial loads. Staging the three query statistics
adds three scalar asynchronous copies and one barrier in that loop.
The epilogue reads the row mask and clears hidden gradients before
conversion. The disassembly has no local loads or stores in either
CuTe schedule.

Both CuTe schedules use BF16 operands and FP32 HGMMA accumulators.
The backward PTX retains separate FP32 subtractions and multiplies.
The compiled dQ and dK/dV symbols each contain 64 scalar FFMA
instructions in both schedules. They retain the same counts of packed
BF16 conversions, 48 for dQ and 80 for dK/dV. The final gradient stores
are 128 bits wide. The bitwise comparisons above check the actual
arithmetic, including any differences in instruction ordering.

The loaded Flash main kernels used HMMA with four-matrix LDSM loads,
255 registers per thread and 48 KiB forward or 144 KiB backward dynamic
shared memory. They contained local loads and stores, with stack frames
of 88 and 56 bytes per thread respectively. Their unrolled instruction
counts span different tiles and warp layouts.

For the exact loaded modules, the CUDA driver reported no static kernel
shared memory and 1 KiB reserved per block. With the traced block sizes
and dynamic allocations, the maximum resident blocks per SM were
4, 4 and 2 for the previous forward, dQ and dK/dV kernels and
5, 4 and 3 for their specialized versions. The Flash forward and main
backward limits were 2 and 1. These are resource limits. The trace
provides no measurement of achieved occupancy.

An export record links the emitted CuTe PTX to the SHA-256 digest of
each loaded cubin. The kernel symbols match the trace. The loaded Flash
modules contained no PTX. Nsight Compute denied access to hardware
counters, so the measurements do not establish cache or stall rates.

## Other schedules

An initial implementation with the original projection layouts and
uncompacted masks took 13.803 s in a 512 × 512 combined run, compared
with 13.690 s for packed Flash. After staging statistics and compacting
prompts, the original projection layout still yielded 13.685 s versus
13.681 s. Those preliminary comparisons used the earlier synthetic
teacher setup. They motivated changing the caller as well as the kernel.

On the captured coarse inputs, forcing a contiguous copy of the incoming
gradient increased joint time from 8.90 to 9.75 ms. Wider 128-query or
128-key tiles, a single shared-memory stage, and a warp ballot listing
only live tiles gave inconsistent changes across the two mask layouts.
The selected schedule retains 64 × 64 tiles and two stages. Issuing the
next score product before the current softmax increased forward time
at both sites. Sharing a wait between the two gradient products changed
the compacted joint medians by less than 0.5%.

A second experiment varied two decisions independently. The first used
a ballot to find the last occupied tile. The second reused the tile
states in registers for visibility and prefetch. The table compares both
changes together with the same specialized kernel without either change.
Each row uses 20 rotating rounds on the same projected layout. The first
row replays the model operands. The other rows vary the mask on synthetic
inputs with the same shape. All four schedules agreed exactly on output
and gradients for ten masks at each site, including a single late key,
random holes and all-hidden prompts.

| Visible keys | Coarse before → after (ms) | Fine before → after (ms) |
| --- | ---: | ---: |
| 492 compacted | 8.335 → 8.061 | 8.176 → 7.884 |
| Mixed, compacted | 6.614 → 6.271 | 6.624 → 6.258 |
| Mixed, original gaps | 7.005 → 6.678 | 6.854 → 6.539 |
| 768 | 11.713 → 11.591 | 11.674 → 11.549 |
| 48 | 2.905 → 2.311 | 2.928 → 2.356 |
| 1 | 2.815 → 2.250 | 2.798 → 2.237 |
| 492 with gaps | 9.312 → 9.189 | 9.263 → 9.184 |

## Qualification

The H100 checks changed both lengths through one cached program, including
767, 768 and 769 text slots, and crossed the query dispatch boundaries.
They covered negative and zero scales, broadcast padding, hidden tiles,
strided inputs, and graph replay with changed queries, changed masks and
poisoned output buffers. The precision fixtures and fallback tests also
covered causal attention, GQA, full masks, compiled backward and head
dimensions from 16 through 512.

Compute Sanitizer reported zero errors or hazards in memcheck, racecheck,
synccheck and initcheck for batch 1 with 193 coarse and 769 fine queries.
The checks used a negative scale, holes and all-hidden prompts. Memcheck
also covered 4,104 coarse and 16,416 fine queries. The host driver required
the matching compiler library for instrumentation. The sanitizer process
used that library at the same driver version after a startup probe failed.

## Hardware and reproduction

One full H100 SXM 80 GB HBM3 had 132 SMs, capability 9.0, 85,019,590,656
bytes of device memory and a 600 W power limit. The runtime matched the
profiled training stack with Python 3.13.18, PyTorch 2.15.0+cu132, CuTe
DSL 4.8.1, TVM FFI 0.1.15.post0, Triton 3.9.0 and driver 595.112.13.
The comparison kept these versions fixed to preserve the compiler and
attention backend used by the model. cuDNN SDPA was disabled. The newer
[PyTorch 2.16](https://docs.pytorch.org/docs/2.16/nn.attention.varlen.html)
and [CuTe DSL 4.9.1](https://pypi.org/project/nvidia-cutlass-dsl/4.9.1/)
were outside this qualification. Like
[PyTorch 2.15](https://docs.pytorch.org/docs/2.15/nn.attention.varlen.html),
2.16 documents `seqused_k` as an inference-only option.

The run containing both the 512 × 512 and 456 × 576 split cases
recorded 317 samples with at least 90% device utilization. The median
power, SM clock and temperature were 594.7 W, 900 MHz and 57 °C.
These coarse samples cover the entire run, including profiling.
Timing comparisons use the two implementations on the same device.
Absolute times can vary across machines and power limits.

The library used base revision `187c95ebd7a1` plus the text changes.
The library also passed CPU tests with both image branches applied
at `ddd74129b842` and `87290d9b9599`. The model comparison used
the caller's vendored implementation of those image paths in both
variants. Its shared kernel source differs from the library base. The
caller patch applies the same text changes to that source and uses
the existing full-H100 predicate. The table lists SHA-256 prefixes
for the final comparisons. Both caller patches include the same
vendored kernel changes.

| File | SHA-256 prefix |
| --- | --- |
| `src/kohakufa_cute/kernels.py` | `45b8a05934855d38` |
| `src/kohakufa_cute/h100_text.py` | `5d79609cb2ac8564` |
| `benchmarks/experiments/hopper/hdit_text.py` | `6079a61f0615f82e` |
| Caller shared kernel file with the patch | `0449c84bd2176d3b` |
| Caller image schedule | `02ef1f52c319a7cc` |
| Caller neighborhood kernels | `347897dbdd6abd18` |
| Model configuration | `d4f8de81d2f3faeb` |
| Model benchmark | `e7702f43d37b9005` |
| Model benchmark with teacher projection checks | `75087289c875e600` |
| Caller patch | `cb1de1f987800fe0` |
| Caller patch with teacher K/V reuse | `2e0f7f7c44b35277` |

These are the SHA-256 prefixes of the loaded modules for the projected
model replay. Both Flash sites used the same two modules. Compacted and
uncompacted text used the same specialized binaries at each site.

| Module | Forward | Backward |
| --- | --- | --- |
| Previous coarse | `1d7ff2e92909d` | `e40e4219d709e` |
| Specialized coarse | `8e00798a61f0b` | `c1eb22db0780f` |
| Packed Flash | `362284175a033` | `b108bd179585c` |
| Previous fine | `285b2cc55cf9d` | `3e922c29a2ab0` |
| Specialized fine | `63560ddf7af04` | `6b6b4a9aa8a6c` |

See the [benchmark commands](../benchmarks/experiments/hopper/README.md#hdit-text-cross-attention-on-h100-sxm).

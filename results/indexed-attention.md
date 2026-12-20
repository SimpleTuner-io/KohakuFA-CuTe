# Qwen4 indexed attention

[Indexed attention](../docs/api.md#indexed-attention) consumes the groups already
selected for each query. Timings include visibility preparation, forward and
dQ, dK and dV. They exclude indexer scoring, top-k selection, the rest of the
model and optimizer work.

## Isolating the dQ change

The previous schedule divided the query gradient across two blocks per
row tile, each responsible for 128 features. Both computed the same scores
and probability gradients. An eight-warp block now computes all 256 features
for its rows and shares that work. The
schedule applies to aligned BF16 indexed attention with batch size 1, 16 query
heads and 2 K/V heads on SM80, SM86, SM89, SM100, SM103, SM120 and SM121.
Hopper retains its existing schedule. Dense masks and automatic SDPA dispatch
are unchanged.

Each cell shows median milliseconds for the previous and new schedules on the
same inputs, in that order. Both use packed masks. The last column divides the
previous time by the new time at 32,768 keys.

| GPU | 67 × 579 | 512 × 2,048 | 512 × 8,192 | 512 × 32,768 | 32K speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| A100 SXM4 | 0.238 / 0.226 | 1.467 / 1.350 | 5.647 / 5.001 | 22.153 / 19.218 | 1.153× |
| RTX 3090 | 0.275 / 0.249 | 2.410 / 2.064 | 10.470 / 8.716 | 40.746 / 33.604 | 1.213× |
| RTX 4090 | 0.202 / 0.182 | 0.948 / 0.813 | 4.029 / 3.525 | 16.121 / 13.948 | 1.156× |
| B200 | 0.179 / 0.167 | 0.673 / 0.633 | 2.462 / 2.270 | 9.605 / 8.807 | 1.091× |
| B300 | 0.173 / 0.163 | 0.641 / 0.612 | 2.403 / 2.216 | 9.383 / 8.589 | 1.092× |
| RTX 5090 | 0.186 / 0.170 | 0.836 / 0.716 | 3.169 / 2.600 | 13.022 / 10.691 | 1.218× |
| GB10 | 0.207 / 0.158 | 2.028 / 1.769 | 9.467 / 8.066 | 40.939 / 35.078 | 1.167× |

Reproduce on one of these GPUs from the repository root with the CUDA
dependencies installed.

```sh
python -m benchmarks.experiments.shared.indexed_backward
```

The driver checks the selected tile and requires identical output and all
three gradients. It captures both schedules in one process, warms them up
and alternates their order over 24 CUDA-event samples. Each sample averages
five graph replays through 8,192 keys and two at 32,768. Graph replay excludes
compilation, capture and Python dispatch.

## Where the time went

The 512 × 8,192 traces below report median kernel time in microseconds over
four profiled replays. Forward and dK/dV use the new schedule's trace.
The two dQ columns show how much of the change comes from computing dQ.
Packing, classification, delta computation, fills and launch gaps are included
in the complete-call timings above and omitted from these kernel times.

| GPU | Forward | Previous dQ | New dQ | dK/dV | dQ registers per thread, previous / new |
| --- | ---: | ---: | ---: | ---: | ---: |
| A100 SXM4 | 1,952 | 2,935 | 2,144 | 2,229 | 220 / 152 |
| RTX 3090 | 2,717 | 4,759 | 2,814 | 4,437 | 220 / 152 |
| RTX 4090 | 907 | 1,661 | 1,108 | 1,804 | 220 / 152 |
| B200 | 548 | 974 | 783 | 917 | 210 / 122 |
| B300 | 560 | 942 | 755 | 893 | 210 / 122 |
| RTX 5090 | 626 | 1,453 | 880 | 1,057 | 196 / 125 |
| GB10 | 1,903 | 3,719 | 2,394 | 3,567 | 196 / 125 |

The new layout also changes the number of threads and the key tile width.
Register counts from the compiled kernels alone cannot predict the timing.
Hardware performance counters were unavailable on the rented hosts.

Staging K/V statistics slowed several devices. Two experimental eight-warp
K/V layouts failed gradient equality. Neither change is enabled.

## Eager comparison with a dense mask

Each cell shows median milliseconds for a dense boolean mask followed by
ordinary CuTe attention, then for the indexed API. Both include mask creation
from the same groups. These timings include host dispatch gaps. The H100 NVL
row comes from the earlier run on `a5deaa4`.

| GPU | 67 × 579 | 512 × 2,048 | 512 × 8,192 | 512 × 32,768 |
| --- | ---: | ---: | ---: | ---: |
| A100 SXM4 | 0.816 / 1.235 | 1.433 / 1.380 | 5.820 / 5.085 | 22.963 / 19.294 |
| RTX 3090 | 0.367 / 0.554 | 2.338 / 2.100 | 9.963 / 8.860 | 39.267 / 33.825 |
| RTX 4090 | 0.543 / 0.823 | 0.936 / 1.179 | 3.823 / 3.582 | 15.633 / 13.878 |
| B200 | 0.229 / 0.226 | 0.701 / 0.640 | 2.514 / 2.277 | 9.689 / 8.795 |
| B300 | 1.219 / 1.930 | 1.214 / 1.848 | 2.516 / 2.400 | 9.455 / 8.631 |
| RTX 5090 | 0.210 / 0.261 | 0.837 / 0.722 | 3.166 / 2.599 | 13.176 / 10.694 |
| GB10 | 0.362 / 0.406 | 2.023 / 1.838 | 9.484 / 8.004 | 45.733 / 34.947 |
| H100 NVL | 0.318 / 0.468 | 0.846 / 0.814 | 2.542 / 2.307 | 10.142 / 8.946 |

The indexed path can be slower on short eager calls. At 512 × 32,768,
the mask shrinks from 16 to 2 MiB and peak temporary training allocation
falls from 88.14 to 74.22 MiB. About 6.2% of keys are visible in this case.
Scattered groups can still touch almost every 64 × 64 block.

The dense control uses SimpleTuner's group scatter from `53bf583d8393`.
Each timing uses 24 alternating samples of 16 calls below 4,096 keys or
four calls otherwise. Each table uses synthetic strided BF16 inputs,
head dimension 256, 16 query heads, two K/V heads and groups of four.
Each query selects up to 512 complete groups and sees the unfinished causal
group. The first query is fully hidden.

## Qualification

The seven new runs used Python 3.13, PyTorch 2.15.0+cu132, Triton 3.9.0,
CUTLASS DSL 4.8.1 and apache-tvm-ffi 0.1.15.post0. The tested
`src/kohakufa_cute/kernels.py` has SHA-256
`1107150a246db595167b4c17b268395b303c7be2869ec0ed1c9220dc26770ecf`.
The A100 was a 40 GB SXM4 at 400 W. B200 and B300 ran at 1,000 and 1,100 W
limits. The RTX 3090, 4090 and 5090 limits were 350, 450 and 575 W.
GB10 ran on ARM64 with shared memory and no reported power limit.

- All six indexed tests passed on each GPU, including FP16 and BF16, signed
  and zero scale, padding, duplicate groups, dynamic compiled autograd and
  CUDA graph replay. The 8,192-key case also passed replay with changed
  selections and non-reentrant activation checkpointing.
- Output and gradients exactly matched dense CuTe on the timed shapes.
  Across the BF16 matrix, the largest per-head relative norm errors were
  0.301% against mathematical FP64 and 0.229% against the rounded
  reference using the actual forward output. The limits remain 1% for BF16
  and 0.5% for the FP16 test fixture.
- Compute Sanitizer passed memory checks for packing, replay and the
  67 × 579 BF16 backward path, plus synchronization checks on that path.
  Initial runs with CUDA 13.5 bindings reported unsupported driver API
  version probes. The clean sanitizer runs used CUDA 13.2 bindings.

# Qwen4 GDN and PLE layer measurements

Each cell gives median milliseconds for the existing layer → the same layer
using [CuTe primitives](../docs/api.md#qwen4-training-primitives). One call
includes the forward pass, an input gradient with a supplied upstream gradient
and any CP communication. Weights are frozen. These results exclude the rest
of the decoder, optimizer, checkpointing, data loading and compilation.

| Execution | GPUs | Global tokens | Gated DeltaNet | Per-layer embeddings |
| --- | --- | ---: | ---: | ---: |
| Eager | 1 × H100 | 8,192 | 25.09 → 16.20 | 13.96 → 4.34 |
| Eager | 1 × H100 | 32,768 | 97.69 → 62.35 | 54.22 → 16.38 |
| Eager | 2 × H100 | 8,192 | 14.48 → 9.78 | 7.59 → 2.64 |
| Eager | 2 × H100 | 32,768 | 54.88 → 36.50 | 28.77 → 9.47 |
| Eager | 1 × L40S | 8,192 | 72.42 → 57.69 | 46.74 → 15.52 |
| Eager | 1 × L40S | 32,768 | 301.86 → 241.60 | 186.48 → 61.54 |
| Eager | 2 × L40S | 8,192 | 37.88 → 30.98 | 23.67 → 8.82 |
| Eager | 2 × L40S | 32,768 | 170.81 → 140.91 | 98.66 → 35.99 |
| Inductor | 1 × H100 | 8,192 | 13.84 → 8.07 | 3.72 → 1.87 |
| Inductor | 2 × H100 | 8,192 | 8.15 → 5.10 | 2.44 → 1.15 |
| Inductor | 2 × H100 | 32,768 | 31.36 → 19.16 | 10.34 → 4.29 |
| Inductor | 1 × L40S | 8,192 | 34.84 → 30.53 | 9.51 → 6.82 |
| Inductor | 2 × L40S | 8,192 | 21.62 → 19.19 | 5.72 → 4.12 |
| Inductor | 2 × L40S | 32,768 | 91.46 → 82.46 | 24.99 → 16.66 |

The table uses batch size one, seeded BF16 activations, Qwen4 head widths
and a reduced GPU-resident n-gram table. Each pair uses identical input,
parameters and upstream gradient. Three warmups precede each seven-call window.
We took two windows per implementation in baseline, candidate, candidate,
baseline order. For two GPUs, the reported sample is the slower rank's CUDA
event time. The H100s were linked by NVLink and the L40S pair used PCIe.

An additional H100 check used pretrained Qwen4-35B-A3B weights, 8,192 tokens
from tokenized README text and the full 160,003,584-row BF16 n-gram table
on CPU. It replayed the first GDN and the following PLE with the first decoder
layer's output. GDN took 25.1 → 16.2 ms. With lookup and host transfer included,
PLE took 24.1 → 14.4 ms. This check used a random upstream gradient.

## What changed

- GDN uses a token-major four-tap convolution with SiLU, fused L2 normalization
  and an FP32 unit triangular solve. The existing recurrent scan and FP32
  state remain in place. Each solve thread owns one right-hand side, reusing a
  shared 64 × 64 system across 128 columns.
- PLE uses the same convolution with dilation three. In eager mode it also
  uses grouped CuTe RMS normalization. Under Inductor, keeping normalization
  inside the surrounding graph let the compiler fuse adjacent operations.
  At 8K on L40S, substituting the RMS kernels as well took 12.77 ms versus
  6.82 ms with the convolution alone.
- Both compiled variants use `emulate_precision_casts=True`. Without it,
  Inductor can elide BF16 rounding before the gate reduction. PLE applies
  a signed square root near zero, where small changes can alter the gradient
  substantially. On the unchanged 8K PLE, input-gradient relative L2 error
  against eager reached 48% on L40S and 72% on H100. Preserving casts
  brought both below 0.11%.

## Checks and limits

The harness checks output and input gradient separately. Across the table
and the two-rank 130-token tail check, the maximum relative L2 errors against
the matched baseline were 0.240% and 0.393%. Against unsharded eager they were
0.322% and 0.395%. The limits were 0.5% and 1% respectively. The short
tail case checks shard boundaries. L40S GDN took 5.63 → 5.74 ms in that case.
The benchmark does not establish convergence or end-to-end training speed.

The CUDA unit tests compare forward and backward with FP64 references,
including trainable convolution and normalization weights. The CP checks use
SimpleTuner's GDN all-to-all exchange and PLE history gathering. The separate
native CP tests cover indexed and dense attention. Nsight Systems recorded
the layer launches on both devices. Nsight Compute counters were available
only on H100. For Compute Sanitizer memory checks we matched CUDA Python
bindings to the 13.2 driver API to avoid unsupported API probes.

## Reproduce

Use PyTorch 2.15.0+cu132, CuTe DSL 4.8.1, TVM FFI 0.1.16, Triton 3.9.0,
Transformers 5.27.1 and SimpleTuner revision `6d00e2630`. The baseline uses
the Transformers reference depthwise convolution and SimpleTuner's GDN scan.
Run the benchmark in its own process. It temporarily substitutes functions
in SimpleTuner, Transformers and PyTorch for the candidate windows only.

```bash
python -m unittest -v -f tests.test_qwen4
python -m benchmarks.qwen4_layers --tokens 8192 32768
python -m benchmarks.qwen4_layers --tokens 8192 --compile
torchrun --standalone --nproc-per-node=2 -m benchmarks.qwen4_layers --tokens 130 8192 32768
torchrun --standalone --nproc-per-node=2 -m benchmarks.qwen4_layers --tokens 8192 --compile
torchrun --standalone --nproc-per-node=2 -m benchmarks.qwen4_layers --tokens 32768 --compile
```

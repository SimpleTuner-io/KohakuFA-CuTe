# Hopper experiment catalog

See the [shared invocation and status guidance](../README.md#source-catalogs).
Evidence links identify each study family, not a measured result for every helper.

## HDiT+ global image attention on H100 SXM

[The image benchmark](hdit_global.py) compares the preceding schedule, the
image schedule and PyTorch Flash on identical BF16 tensors.
The target is unmasked, noncausal self-attention with 24 heads of width 64.
Use `--length` for one or more coarse token counts. The default is 4,096.
The rotary case uses contiguous Q, K and dO with V transposed from
sequence-major projections. The other case transposes all four inputs.
Neither case includes the projections or the rotary operation.

```sh
python3 -m benchmarks.experiments.hopper.hdit_global \
  --source-revision "$(git rev-parse HEAD)" --output ../hdit-buckets.json \
  --batch 32 --length 4104 4056 1024 256 4096 --layout rotary --repeats 9
python3 -m benchmarks.experiments.hopper.hdit_global \
  --source-revision "$(git rev-parse HEAD)" --output ../hdit-global.json \
  --batch 32 --layout rotary transposed --repeats 9
python3 -m benchmarks.experiments.hopper.hdit_global \
  --source-revision "$(git rev-parse HEAD)" --output ../hdit-smaller.json \
  --batch 1 4 8 16 --layout rotary transposed --repeats 7
```

The image schedule runs automatically on a full 132-SM H100 SXM with
aligned inputs at batch 1, 4, 8, 16 or 32. Both sequence lengths must
match and fall between 192 and 4,224 inclusive. The host checks those
conditions on every launch. The benchmark disables the image selector
for its `previous` control, including at 4,096.

Complete 64 × 64 tiles skip redundant visibility and copy checks. Partial
tiles preserve memory bounds, exclude padded keys in forward and dQ,
and give padded queries zero probability in dK/dV. Both paths stage each
query's maximum, log normalization and FP32 output-gradient dot product
once per key tile. They retain [the standard operand conversions](../../../docs/precision.md)
and separate dQ and dK/dV owners.

The report contains rotated, warmed CUDA graph samples of forward and
backward, excluding compilation and capture. The harness changes inputs
and poisons destinations before replay. It requires exact agreement with
the previous schedule, checks each output and gradient independently per
head against FP64, and checks the candidate against the rounded reference
using the actual forward output. Each relative norm must be below 1%.
Flash is a separate implementation comparison. Isolated graph times do
not establish a training-step speedup. See the [HDiT+ results](../../../results/hdit-attention.md)
for the separately timed model and the captured dQ accuracy limits.

## Explicit H200 studies

Experimental pipeline, masking, persistent scheduling and initialization. [H200 limits](../../../docs/experimental/h200.md), [measured evidence](../../../results/h200.json).

| Module | Invocation / role | Question or retained purpose |
| --- | --- | --- |
| [compare_hopper_lpt](compare_hopper_lpt.py) | CLI | Compare the causal scheduler intervention in matched rotating rounds. |
| [compare_hopper_masking](compare_hopper_masking.py) | CLI | Compare separate masking against the same causal interleaved policy. |
| [compare_hopper_runner](compare_hopper_runner.py) | CLI | Compare the native Hopper host against the same interleaved Python policy. |
| [configured_hopper](configured_hopper.py) | Imported helper / snapshot; `make_attention` | Explicit Hopper native-host experiment with the causal interleaved policy. |
| [experimental_hopper_lpt](experimental_hopper_lpt.py) | Imported helper / snapshot; `make_attention`, `make_control_attention`, `make_ordinary_attention`, `make_separate_masking_attention` | Unqualified causal head-interleaving experiment; never selected by default. |
| [hopper_ordinary_gradient_stores](hopper_ordinary_gradient_stores.py) | Imported helper / snapshot | Explicit unqualified ordinary-store control for TMA initialization tracking. |
| [initcheck_hopper](initcheck_hopper.py) | CLI | Isolate static Hopper gradient-output tracking with optional NaN allocation. |
| [qualify_hopper](qualify_hopper.py) | CLI | Qualify a Hopper attention factory on directed inputs and changed graphs. |

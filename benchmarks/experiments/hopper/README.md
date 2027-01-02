# Hopper experiment catalog

See the [shared invocation and status guidance](../README.md#source-catalogs).
Evidence links identify each study family, not a measured result for every helper.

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

## HDiT+ text cross-attention on H100 SXM

The [text benchmark](hdit_text.py) times forward and backward CUDA graphs
on projected BF16 inputs. Use the [qualified runtime](../../../results/hdit-text.md)
on a full H100 SXM. From the repository root with the package installed, run

```sh
python3 -m benchmarks.experiments.hopper.hdit_text \
  --source-revision "$(git rev-parse HEAD)" --output ../text-split.json \
  --batch 32 --length 4096 4104 1024 192 4224 --pattern split --repeats 10
python3 -m benchmarks.experiments.hopper.hdit_text \
  --source-revision "$(git rev-parse HEAD)" --output ../text-flash.json \
  --baseline flash --batch 32 --length 4096 4104 1024 --pattern split --repeats 12
python3 -m benchmarks.experiments.hopper.hdit_text \
  --source-revision "$(git rev-parse HEAD)" --output ../text-ragged.json \
  --baseline flash --batch 32 --length 4096 4104 --pattern ragged --repeats 10
```

Each length selects a 24-head coarse call and a 6-head fine call with four
times as many queries. Each has 768 key slots and 64 channels per head.
`split` keeps the first 80 of 256 and 412 of 512 tokens. `mixed` cycles
through 1, 4, 152, 492, 650 and 768 visible keys. The one-key case represents
a dropped prompt after substitution. `ragged` changes only the shortest
prompt to two tokens. `full` and `empty` exercise mask extremes. The
packed caller requires at least one visible key per image.

Use `--baseline flash --pattern mixed` to reproduce the singleton
diagnostic. On the measured stack the packed control returned nonzero
score gradients with a single key. The command reports the absolute norm
on zero-reference heads, saves the failing inputs and outputs next to the
requested JSON file, and exits before timing that case.

- The default control uses the previous masked schedule with the same inputs
  and strides. It requires exact agreement on output and all three gradients.
- `--baseline flash` compares compacted CuTe with PyTorch `varlen_attn`.
  Both start with the same projected tokens in sequence-major storage.
  The Flash call includes query padding and the extra padding sequences.
  Context compaction, K/V packing, projections, and the permutation used to
  check gradients are outside the timed graphs. A separate profiler replay
  checks for both Flash kernels.
- Both controls record alternating samples, the median and median absolute
  deviation, per-head FP64 norm errors, and the rounded diagnostic using the
  actual CuTe output. Each case must pass before its timings are saved.

See the [model measurements](../../../results/hdit-text.md) for the costs of
the caller, checkpoint replay and teacher forwards.

# Attention API

```python
from kohakufa_cute import attention, scaled_dot_product_attention, automatic_scaled_dot_product_attention
```

## Strict CuTe calls

```python
attention(q, k, v, *, mask=None, causal=False, scale=None, center_keys=False, cp_group=None)
scaled_dot_product_attention(
    query, key, value, attn_mask=None, dropout_p=0.0,
    is_causal=False, scale=None, enable_gqa=False,
)
```

Inputs use `[batch, heads, sequence, head_dim]` (BHSD):

- Q/K/V share a CUDA device and FP16 or BF16 dtype.
- Tensors are four-dimensional and nonempty. Batch and head dimension match;
  K and V have equal shapes. Head dimension is 1–512.
- Query heads must be divisible by KV heads. `attention` enables GQA implicitly;
  SDPA wrappers require `enable_gqa=True` when head counts differ.
- Supported devices have capability SM80/86/89/90/100/103/120/121.
- Supported strided views use ordinary CuTe paths; tuned schedules often require
  contiguous, aligned, equal-shape tensors.

Boolean masks broadcast to the attention scores; `True` means visible. An
all-hidden query row returns zero. `attention` accepts `mask` and `causal=True`
together. For SDPA wrappers, fold causal visibility into an explicit mask.
The causal predicate uses token positions; rectangular causal alignment can
differ from standalone FlashAttention.

The default scale is `head_dim**-0.5`. Signed and zero scales are supported;
some tuned schedules select only positive normal FP32 scales. Optional key
centering is described in [precision](precision.md#optional-key-centering).
Dropout, additive masks, FP32 inputs, and packed variable-length inputs are
unsupported by CuTe. Strict APIs propagate validation, build, and kernel errors.

## Indexed attention

The indexed path has been tested on A100 SXM4, H100 NVL, B200, B300, GB10
and GeForce RTX 3090, 4090 and 5090. See the [measurements and tested
layouts](../results/indexed-attention.md) for timing and accuracy limits.

```python
from kohakufa_cute import indexed_attention

out = indexed_attention(q, k, v, groups, counts, positions, group_size=4, scale=None)
```

For Qwen4 training, pass a query tile of length Q and a K/V prefix of length K.
The strict CuTe input and precision rules apply. Supply three int32 or int64
tensors on the same GPU, shared across all query heads.

- `groups[B,Q,T]` contains selected complete groups, numbered from zero among
  valid tokens. Use -1 for unused slots. The caller performs top-k selection.
- `counts[B,Q]` gives the number of valid tokens up to and including each
  query. Set padded queries to zero. The unfinished group at the end of each
  prefix is visible in addition to the selected groups.
- `positions[B,K]` maps zero-based valid-token ranks to physical key positions
  in ascending order. A wider map can be shared across query tiles.

For example, valid keys at positions 0, 2, 3, 5 and 6 with group size 2,
count 5 and selected group 1 expose positions 3, 5 and 6. Supported group
sizes are 1, 2, 4 and 8. Use 4 for Qwen4.

The packer writes one bit per physical key directly from the selected groups.
Forward and backward share the resulting `B × Q × ceil(K / 32)` int32 words
and the 64 × 64 block classification. Empty blocks skip computation. A block
with even one visible token still incurs attention work, so cost depends on
the distribution of selected keys. Tiling Q bounds storage for long prefixes.

## Qwen4 training primitives

The `kohakufa_cute.qwen4` module provides explicit CUDA calls with first-order
autograd for Gated DeltaNet (GDN) and per-layer embeddings (PLE). Importing the
module leaves attention selection and the Transformers model unchanged.

```python
from kohakufa_cute.qwen4 import causal_conv1d_silu, gdn_l2_norm, gdn_solve, ple_rms_norm

# GDN, after exchanging sequence shards for local heads if using CP
mixed = causal_conv1d_silu(mixed, conv.weight.squeeze(1))
q = gdn_l2_norm(q.float()) * (128 ** -0.5)
k = gdn_l2_norm(k.float())
values = gdn_solve(system, values)
read = gdn_solve(system, damped)

# PLE, after reconstructing the preceding token window
normalized = ple_rms_norm(gated_value, norm_conv.weight)
out = gated_value + causal_conv1d_silu(normalized, short_conv.weight.squeeze(1), dilation=3)
```

| Operation | Input contract and arithmetic |
| --- | --- |
| `causal_conv1d_silu` | Token-major `[B,T,C]` BF16 or FP32 input, bias-free BF16 weights `[C,4]`, dilation 1 or 3. Cast input to BF16, accumulate taps in FP32 and round to BF16 before SiLU. Round the SiLU result and its input gradient to BF16. Return the original input dtype. |
| `gdn_l2_norm` | FP32 `[...,128]`. Divide by `sqrt(sum(x²) + 1e-6)`. Apply query scaling separately. |
| `gdn_solve` | Matching FP32 batches of `[...,64,64]` and `[...,64,128]`. The coefficient matrix is `I + tril(system, -1)`. Its stored diagonal and upper triangle are ignored. Backward solves the transposed system. |
| `ple_rms_norm` | BF16 or FP32 `[...,C]` with BF16 weights `[C]`. Normalize each 2048-channel group in FP32 with epsilon 1e-6, multiply by `1 + weight`, then restore input dtype. |

The caller owns padding, sequence exchange, masking, gate computation and
recurrent state. GDN needs each local head's full token order. PLE needs nine
preceding convolution inputs plus two tokens of n-gram history. Applying the
convolution directly to disjoint token shards introduces false sequence starts.
See [layer measurements](../results/qwen4-layers.md) for CP and compilation checks.

## Context parallelism

Pass an initialized NCCL process group to shard the sequence across GPUs.
Each rank supplies local BHSD tensors in group-rank order and gets its local
output and gradients back. Use the group for one sequence, which may be a
subgroup of a larger data-parallel job. Omitting `cp_group` keeps the local API.

```python
import torch.distributed as dist
from kohakufa_cute import attention, indexed_attention

# One process per GPU, with the process group and local CUDA device already set.
cp = dist.group.WORLD
out = attention(q_local, k_local, v_local, causal=True, cp_group=cp)

# For Qwen4, select groups with global indices for just the local query rows.
out = indexed_attention(
    q_local, k_local, v_local, groups_local, counts_local, positions,
    group_size=4, cp_group=cp,
)
```

- Use equal, nonempty shards with matching shapes, dtypes and options on every
  rank. Pad to a multiple of the group size and mask padding. All members
  must enter the same forward and backward collectives in the same order.
- Apply rotary positions in global coordinates before calling attention.
  Boolean masks broadcast to `[B, Hq, Q_local, K_global]`. With `causal=True`,
  local Q and K lengths must match. The first query on rank 1 can attend to
  every key on rank 0. Optional key centering is unavailable in this mode.
- Indexed attention uses **global** selected group numbers, causal valid-token
  counts and physical key positions. Each rank supplies `groups` and `counts`
  for its local queries and the full `positions` map. Compute top-k over the
  global candidates. Pass the local K/V tensors only once per layer.
- K and V share one all-gather. The packed visibility path pairs early and late
  query rows across mirror ranks, then restores output order. The K/V gradient
  kernel writes unscaled FP32 partials into a single sequence-major buffer.
  A sum reduce-scatter returns the owner's contributions before scaling dK
  and rounding both gradients. There is no division by the process count.
- The number of ranks can exceed the K/V head count. Each rank still needs
  memory for global K/V, their FP32 gradient partials and the local visibility
  mask. Model code owns sequence partitioning, index selection, recurrent
  state, cross-shard n-grams and loss normalization.

Run the distributed correctness tests from the repository root with
`torchrun --standalone --nproc-per-node=4 -m unittest tests.test_context_parallel`.

## Automatic selection

`automatic_scaled_dot_product_attention` takes the SDPA arguments above. It uses
CuTe for supported calls with available CUDA dependencies and native PyTorch
SDPA otherwise, including CPU/MPS. It never patches PyTorch globally.
Errors from an already selected CuTe kernel propagate.

Selection does not predict the fastest backend. Optional tuned routes have
narrower [device and workload bounds](README.md#gpu-guides).

## Compilation, graphs, and gradients

The standard APIs support eager and compiled autograd:

```python
compiled = torch.compile(automatic_scaled_dot_product_attention, fullgraph=True)
out = compiled(q, k, v, is_causal=True)
```

Compile and warm before capturing a CUDA graph. Replay must retain tensor
owners; changing data in retained input storage is supported. Optional eager
schedule selectors can fall back to ordinary CuTe for compiled calls.
Enable the desired [determinism policy](determinism.md) before forward and capture.
Atomic schedules do not promise bitwise-identical dQ between calls.

## Experimental neighborhood attention

`neighborhood_attention(q, k, v, *, spatial_shape, window_size, scale=None)`
adds an explicit noncausal 2D/3D path for matching FP16/BF16
`[batch, heads, prod(spatial_shape), 64]` inputs, with stride and dilation one.
`spatial_shape` is `(height, width)` or `(time, height, width)`.
`neighborhood_attention_3d(q, k, v, kernel_size, is_causal=None, scale=None)`
provides the [LTX layout adapter](neighborhood/3d.md) with per-axis window clipping.
It generates spatial tiles without a dense mask and uses shifted boundary
windows. See the [neighborhood guide](neighborhood/README.md) for the complete
input contract, asymmetric backward visibility, usage and current evidence.
2D qualification covers H100, B200, B300, RTX 4090, RTX 5090 and L40S; the guide
documents the corrected dQ+dK method now enabled by default on every device.
The [H100 schedule](neighborhood/reports/tuning.md#default-dispatch) is bounded
by device and workload and preserves the default precision contract.

## Qwen4 frozen MoE on Hopper

```python
from kohakufa_cute.qwen4_moe import qwen4_moe, supports_qwen4_moe

args = hidden_states, top_k_index, top_k_weights, experts.gate_up_proj, experts.down_proj
if supports_qwen4_moe(*args):
    output = qwen4_moe(*args)
```

This operation targets the routed experts of Qwen4-35B-A3B. It takes exactly
8192 local tokens of width 2048 in BF16 or FP32. Each token has eight integer
expert IDs in the range 0–255 and eight BF16 weights. Use contiguous tensors
on one SM90 device. The frozen BF16 parameters retain their original layouts
`[256, 1024, 2048]` and `[256, 2048, 512]`. Expert parallelism and sentinel
IDs are unsupported. Call the predicate before selecting this specialized
operation. It checks metadata and the toolchain. The router must supply valid IDs.

The gate/up kernel gathers rows directly and rounds the projections and SiLU
to BF16. The down projection accumulates in FP32 using WGMMA and overlaps TMA
loads and stores across tiles. The weighted sum returns the hidden-state dtype.
Autograd differentiates hidden states and routing weights with PyTorch grouped
matrix products. It saves the gate and up values for hidden-state gradients
and the projected rows for routing gradients.

Install the CUDA extra and a matching CUDA toolkit with NVCC. The first call
builds the SM90a extension. Warm it up before CUDA graph capture. The H100 tests
use PyTorch 2.15, CUDA 13.2 and Triton 3.9. Run
`python -m unittest -v tests.test_qwen4_moe` to check the local installation.

"""Strict CuTe attention and automatic per-call native SDPA selection."""

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from math import isfinite, prod

import torch
from packaging.version import Version

from . import _ops, context_parallel, fa4_sm80

_CAPABILITIES = {(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0), (12, 1)}
_CENTERED_CAPABILITIES = {(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0), (12, 1)}
_native_sdpa = torch.nn.functional.scaled_dot_product_attention


@lru_cache(maxsize=1)
def _extension():
    from .native import extension

    return extension()


def _try_rtx4090_s1024(q, k, v, mask, dropout, causal, scale, gqa):
    if (
        torch.compiler.is_compiling()
        or getattr(q, "ndim", None) != 4
        or q.device.type != "cuda"
        or q.shape[2] != 1024
        or q.shape[-1] not in (64, 128)
    ):
        return None
    from .fa4_sm80 import rtx4090

    return rtx4090.try_s1024_attention(q, k, v, mask, dropout, causal, scale, gqa)


@torch.compiler.assume_constant_result
def _runtime_available():
    for package, minimum in (
        ("nvidia-cutlass-dsl", "4.8"),
        ("apache-tvm-ffi", "0.1.14"),
        ("ninja", "1.11"),
        ("triton", "3.6"),
    ):
        try:
            installed = version(package)
        except PackageNotFoundError:
            return False
        if Version(installed) < Version(minimum):
            return False
    return True


def _compatible(q, k, v, mask, dropout, causal, gqa):
    return (
        dropout == 0.0
        and all(t.ndim == 4 for t in (q, k, v))
        and q.device.type == "cuda"
        and k.device == q.device == v.device
        and q.dtype in (torch.float16, torch.bfloat16)
        and k.dtype == q.dtype == v.dtype
        and all(q.shape)
        and all(k.shape)
        and k.shape == v.shape
        and q.shape[0] == k.shape[0]
        and q.shape[3] == k.shape[3]
        and q.shape[3] <= 512
        and q.shape[1] % k.shape[1] == 0
        and (gqa or q.shape[1] == k.shape[1])
        and (mask is None or (mask.dtype == torch.bool and mask.device == q.device and not causal))
        and torch.cuda.get_device_capability(q.device) in _CENTERED_CAPABILITIES
    )


def _validate(q, k, v, mask, dropout, causal, gqa, *, combined_mask=False):
    if dropout != 0.0:
        raise ValueError("CuTe attention does not support dropout.")
    if any(t.ndim != 4 for t in (q, k, v)):
        raise ValueError("CuTe attention requires 4D [batch, heads, sequence, dim] Q/K/V.")
    if q.device.type != "cuda" or k.device != q.device or v.device != q.device:
        raise ValueError("CuTe attention requires Q/K/V on the same CUDA device.")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("CuTe attention requires matching FP16/BF16 Q/K/V; FP32 attention is unsupported.")
    if not all(q.shape) or not all(k.shape) or k.shape != v.shape or q.shape[0] != k.shape[0] or q.shape[3] != k.shape[3]:
        raise ValueError("CuTe attention requires nonempty matching batch/head dimensions and equal K/V shapes.")
    if q.shape[1] % k.shape[1] or not 1 <= q.shape[3] <= 512:
        raise ValueError("CuTe attention requires head dimensions 1..512 and query heads divisible by K/V heads.")
    if not gqa and q.shape[1] != k.shape[1]:
        raise ValueError("CuTe SDPA requires enable_gqa=True for differing Q and K/V head counts.")
    if mask is not None:
        if mask.dtype != torch.bool or mask.device != q.device:
            raise ValueError("CuTe attention requires a boolean mask on the Q/K/V device.")
        if causal and not combined_mask:
            raise ValueError("CuTe attention requires causal visibility folded into the boolean mask.")
    if torch.cuda.get_device_capability(q.device) not in _CAPABILITIES:
        raise ValueError("CuTe attention requires sm_80, sm_86, sm_89, sm_90, sm_100, sm_103, sm_120 or sm_121.")


def _center_keys(k):
    """Subtract each batch/head's mean key in FP32 and round once to the input dtype."""
    keys = k.float()
    return (keys - keys.mean(dim=-2, keepdim=True)).to(k.dtype)


def _attention_scale(dim, scale):
    if scale is None:
        return dim**-0.5
    scale = float(scale)
    limit = torch.finfo(torch.float32).max
    if not -limit <= scale <= limit:
        raise ValueError("Expected a finite FP32 attention scale.")
    return scale


def attention(q, k, v, *, mask=None, causal=False, scale=None, center_keys=False, cp_group=None):
    """Strict CUDA attention; Q/K/V have shape [B, H, S, D], with implicit GQA.

    ``center_keys`` subtracts the mean key per batch and K/V head in FP32 before
    rounding back to the input dtype. Softmax is invariant to this shared logit
    shift in exact arithmetic, including with masks. Autograd differentiates
    through the mean, projecting the key gradient back to the original keys.

    With a distributed cp_group, each rank owns one equal sequence shard.
    Masks address local queries and globally ordered keys.
    """
    if cp_group is not None:
        _validate(q, k, v, mask, 0.0, causal, True, combined_mask=True)
        if center_keys:
            raise ValueError("Context parallelism does not support center_keys.")
        keys = k.shape[2] * cp_group.size()
        if causal:
            if q.shape[2] != k.shape[2]:
                raise ValueError("Causal context parallelism requires equal local Q and K lengths.")
            mask = context_parallel.causal_mask(q, keys, cp_group.rank() * k.shape[2], mask)
        elif mask is None:
            mask = torch.ones((), dtype=torch.bool, device=q.device)
        width = (keys + 31) // 32 if mask.dtype == torch.int32 else keys
        mask = mask.expand(*q.shape[:3], width)
        return context_parallel.apply(q, k, v, mask, _attention_scale(q.shape[-1], scale), cp_group)
    if center_keys or torch.compiler.is_compiling() or _extension.cache_info().currsize == 0:
        _validate(q, k, v, mask, 0.0, causal, True, combined_mask=True)
    if center_keys:
        k = _center_keys(k)
    if torch.compiler.is_compiling():
        return _ops.attention(q, k, v, mask=mask, causal=causal, scale=scale)
    selected = _try_rtx4090_s1024(q, k, v, mask, 0, causal, scale, True)
    if selected is not None:
        return selected
    if fa4_sm80.compatible(q, k, v, mask, 0, causal, scale, True):
        return fa4_sm80.attention(q, k, v, causal=causal, scale=scale)
    return _extension().attention(q, k, v, mask, scale, causal)


def indexed_attention(q, k, v, groups, counts, positions, *, group_size=4, scale=None, cp_group=None):
    """Qwen4 grouped visibility for a BHSD query tile and its K/V prefix.

    groups[B,Q,T] indexes complete groups of valid tokens with -1 for unused
    slots. counts[B,Q] gives the causal token count, zero for padded queries.
    positions[B,K or longer] maps valid-token ranks to physical key positions.
    The unfinished group up to each query is visible outside the selection.
    With cp_group, groups and counts are local rows in global token ranks,
    positions is global, and K/V are equal sequence shards in group order.
    """
    _validate(q, k, v, None, 0, False, True)
    if type(group_size) is not int or group_size not in (1, 2, 4, 8):
        raise ValueError("group_size must be 1, 2, 4 or 8.")
    if any(t.dtype not in (torch.int32, torch.int64) or t.device != q.device for t in (groups, counts, positions)):
        raise ValueError("groups, counts and positions must be int32 or int64 on the Q/K/V device.")
    batch, heads, queries, dim = q.shape
    keys = k.shape[2] if cp_group is None else k.shape[2] * cp_group.size()
    if groups.ndim != 3 or groups.shape[:2] != (batch, queries) or counts.shape != (batch, queries):
        raise ValueError("Expected groups[B,Q,T] and counts[B,Q] for this query tile.")
    if positions.ndim != 2 or positions.shape[0] != batch or positions.shape[1] < keys:
        raise ValueError("positions must map at least K token ranks per batch.")
    scale = _attention_scale(dim, scale)
    words = _ops.pack_groups(groups, counts, positions, group_size, keys)
    mask = words.expand(batch, heads, queries, -1)
    if cp_group is not None:
        return context_parallel.apply(q, k, v, mask, scale, cp_group)
    return _ops.forward(q, k, v, mask, scale, False)[0]


def neighborhood_attention(q, k, v, *, spatial_shape, window_size, scale=None):
    """Experimental noncausal 2D/3D attention, stride/dilation one, head dim 64.

    Q/K/V: matching FP16/BF16 CUDA tensors [B, heads, prod(spatial_shape), 64].
    ``spatial_shape`` is (height, width) or (depth, height, width).
    ``window_size`` is an int or a matching tuple; each window must fit its axis.
    Each axis starts at clamp(query - window//2, 0, extent - window),
    matching NATTEN's shifted boundary windows, including even windows.
    Normalized dQ and reconstructed dK corrections are enabled by default;
    see the neighborhood contract in docs/precision.md. Qualification details are in
    docs/neighborhood/README.md.
    """
    if (
        not isinstance(spatial_shape, (tuple, list))
        or len(spatial_shape) not in (2, 3)
        or any(type(n) is not int or n <= 0 for n in spatial_shape)
    ):
        raise ValueError("spatial_shape must contain two or three positive integers.")
    if type(window_size) is int:
        window_size = (window_size,) * len(spatial_shape)
    if (
        not isinstance(window_size, (tuple, list))
        or len(window_size) != len(spatial_shape)
        or any(type(n) is not int or n <= 0 or n > extent for n, extent in zip(window_size, spatial_shape))
    ):
        raise ValueError("window_size must contain positive integers no larger than spatial_shape.")
    _validate(q, k, v, None, 0, False, False)
    if q.shape != k.shape or q.shape[-1] != 64 or q.shape[2] != prod(spatial_shape):
        raise ValueError("Neighborhood attention requires matching [B, heads, prod(spatial_shape), 64] Q/K/V.")
    scale = 0.125 if scale is None else float(scale)
    if not isfinite(scale) or abs(scale) > torch.finfo(torch.float32).max:
        raise ValueError("Neighborhood attention requires a finite FP32 scale.")
    from .neighborhood_ops import forward

    # DLPack describes physical storage. Resolve logical view flags while
    # autograd can still map the logical operands back to their base tensors.
    q, k, v = (tensor.resolve_conj().resolve_neg() for tensor in (q, k, v))
    return forward(q, k, v, list(spatial_shape), list(window_size), scale)[0]


def neighborhood_attention_3d(q, k, v, kernel_size, is_causal=None, scale=None):
    """LTX-layout adapter: [B, T, H, W, heads, 64], noncausal unit dilation.

    Like LTX's decoder, clip oversized windows to each spatial extent. Unlike
    the strict flattened API, this accepts e.g. an 11-frame window on one frame.
    Pass scale=1.0 when Q already includes the scale (as in LTX RMS/RoPE).
    Arbitrary strided layouts are accepted; flattening may require a copy.
    """
    if any(t.ndim != 6 for t in (q, k, v)) or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("3D neighborhood attention requires matching [B, T, H, W, heads, 64] Q/K/V.")
    causal = (False,) * 3 if is_causal is None else ((is_causal,) * 3 if type(is_causal) is bool else is_causal)
    if not isinstance(causal, (tuple, list)) or len(causal) != 3 or any(value is not False for value in causal):
        raise ValueError("3D neighborhood attention supports only noncausal windows.")
    window = (kernel_size,) * 3 if type(kernel_size) is int else kernel_size
    if not isinstance(window, (tuple, list)) or len(window) != 3 or any(type(n) is not int or n <= 0 for n in window):
        raise ValueError("kernel_size must be a positive integer or three positive integers.")
    spatial = tuple(q.shape[1:4])
    window = tuple(min(n, extent) for n, extent in zip(window, spatial))
    inputs = [t.flatten(1, 3).transpose(1, 2) for t in (q, k, v)]
    out = neighborhood_attention(*inputs, spatial_shape=spatial, window_size=window, scale=scale)
    return out.transpose(1, 2).reshape(q.shape)


def scaled_dot_product_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False
):
    """Strict CuTe implementation with the PyTorch SDPA argument convention."""
    selected = _try_rtx4090_s1024(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa)
    if selected is not None:
        return selected
    if not torch.compiler.is_compiling() and fa4_sm80.compatible(
        query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa
    ):
        return fa4_sm80.attention(query, key, value, causal=is_causal, scale=scale)
    if torch.compiler.is_compiling() or _extension.cache_info().currsize == 0:
        _validate(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa)
        if torch.compiler.is_compiling():
            return _ops.attention(query, key, value, mask=attn_mask, causal=is_causal, scale=scale)
    return _extension().sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa)


def automatic_scaled_dot_product_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False
):
    """Select centered CuTe kernels on supported GPUs, native SDPA for unsupported calls."""
    if query.device.type == "cuda":
        selected = _try_rtx4090_s1024(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa)
        if selected is not None:
            return selected
        if not torch.compiler.is_compiling() and fa4_sm80.compatible(
            query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa
        ):
            return fa4_sm80.attention(query, key, value, causal=is_causal, scale=scale)
        if not torch.compiler.is_compiling() and _extension.cache_info().currsize:
            return _extension().automatic_sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa)
        if _compatible(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa) and _runtime_available():
            return scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa)
    return _native_sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa)

"""Spatial owners with normalized dQ and reconstructed dK corrections by default."""

from functools import lru_cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

from .kernels import Attention, JointBackward, copy_vector, descriptor
from .neighborhood_cache import load_or_compile
from .neighborhood_forward_precision import residual_product
from .neighborhood_geometry import (
    full_row_tile_bounds,
    normalize_exact_contiguous,
    spatial_bounds,
    spatial_tile,
    volume_bounds,
    volume_tile,
)
from .neighborhood_schedule import (
    BASELINE_COLUMNS,
    BASELINE_TRAVERSAL,
    DEFAULT_KEY_STATISTICS,
    DEFAULT_PRECISION,
    VolumeUnionSchedule,
    default_schedule,
    default_volume_schedule,
)

_bounds = cute.jit(spatial_bounds, preprocess=False)
_tile = cute.jit(spatial_tile, preprocess=False)
_volume_bounds = cute.jit(volume_bounds, preprocess=False)
_volume_tile = cute.jit(volume_tile, preprocess=False)
_full_rows = cute.jit(full_row_tile_bounds, preprocess=False)

# Explicit benchmark experiments only. A complete forward/backward call must
# run under one selection; changing this between forward and backward is not
# a supported public API. Benchmarks serialize these process-wide selections.
# None selects the bounded production scheduling policy. Arithmetic is identical
# on every device, including devices that retain the original C32 schedule.
_experiment_volume_schedule = None
_experiment_volume_precision = None
_experiment_columns = None
_experiment_exact_contiguous = None
_experiment_precision = DEFAULT_PRECISION
_experiment_key_statistics = DEFAULT_KEY_STATISTICS


def set_experiment_volume(configuration=None, *, residual=None):
    """Serialized 3D benchmark control; None restores production dispatch."""
    if residual is not None and type(residual) is not bool:
        raise ValueError("Expected a boolean or None for the 3D precision control.")
    if configuration is not None and configuration is not False:
        if isinstance(configuration, VolumeUnionSchedule):
            tile, columns = configuration
            if len(tile) != 3 or any(type(n) is not int or n < 1 for n in tile) or columns not in (16, 32, 64):
                raise ValueError("Expected a positive spatial tile and 16, 32 or 64 union columns.")
            configuration = VolumeUnionSchedule(tuple(tile), columns)
        else:
            tile, hopper = configuration
            if len(tile) != 3 or any(type(n) is not int or n < 1 for n in tile) or type(hopper) is not bool:
                raise ValueError("Expected a positive spatial tile and a boolean Hopper selection.")
            configuration = (tuple(tile), hopper)
    global _experiment_volume_schedule, _experiment_volume_precision
    previous = _experiment_volume_schedule, _experiment_volume_precision
    _experiment_volume_schedule, _experiment_volume_precision = configuration, residual
    return previous


def set_experiment_key_statistics(mode):
    """Select an explicit KV statistics load schedule, returning its predecessor."""
    if mode not in ("direct", "column", "staged", "column_staged"):
        raise ValueError("Unknown neighborhood KV statistics schedule.")
    global _experiment_key_statistics
    previous, _experiment_key_statistics = _experiment_key_statistics, mode
    return previous


def set_experiment_precision(name):
    """Override the default method for a serialized benchmark control."""
    if name not in (
        "baseline",
        "fp32_p",
        "weighted_dq",
        "fp32_p_weighted_dq",
        "legacy_weighted",
        "reconstructed_dk",
        "weighted_dq_reconstructed_dk",
    ):
        raise ValueError("Unknown neighborhood precision experiment.")
    global _experiment_precision
    previous, _experiment_precision = _experiment_precision, name
    return previous


def requires_separate_delta():
    """Reconstructed dK owns a second FP32 row buffer, including by default."""
    return _experiment_precision in ("reconstructed_dk", "weighted_dq_reconstructed_dk")


def set_experiment_configuration(columns):
    """Select forward/query/KV tile widths for a serialized experiment.

    Return the previous immutable selection so callers can restore it. This
    chooses scheduling only: all arithmetic and precision helpers are unchanged.
    """
    selected = None if columns is None else tuple(columns)
    if selected is not None and (
        len(selected) != 3 or any(type(value) is not int or value not in (16, 32, 64, 128) for value in selected)
    ):
        raise ValueError("Expected three experimental column widths from 16, 32, 64, or 128.")
    global _experiment_columns
    previous, _experiment_columns = _experiment_columns, selected
    return previous


def set_experiment_exact_contiguous(enabled):
    """Select a traversal-only experiment, returning the previous selection."""
    selected = None if enabled is None else normalize_exact_contiguous(enabled)
    global _experiment_exact_contiguous
    previous, _experiment_exact_contiguous = _experiment_exact_contiguous, selected
    return previous


@lru_cache(maxsize=None)
def _device_schedule_metadata(device):
    properties = torch.cuda.get_device_properties(device)
    return properties.name, (properties.major, properties.minor), properties.multi_processor_count


def effective_schedule(tensors, spatial, window):
    """Resolve concrete cache-key schedules for the actual runtime operands."""
    if _experiment_columns is not None and _experiment_exact_contiguous is not None:
        return _experiment_columns, _experiment_exact_contiguous
    if len(spatial) == 3:
        return (
            BASELINE_COLUMNS if _experiment_columns is None else _experiment_columns,
            BASELINE_TRAVERSAL if _experiment_exact_contiguous is None else _experiment_exact_contiguous,
        )
    q, k, v = tensors[:3]
    name, capability, sm_count = _device_schedule_metadata(q.device.index)
    columns, traversal = default_schedule(
        device_name=name,
        capability=capability,
        sm_count=sm_count,
        shape=tuple(q.shape),
        spatial=spatial,
        window=window,
        dtype=str(q.dtype).split(".")[-1],
        contiguous=all(tensor.is_contiguous() for tensor in (q, k, v)),
    )
    return (
        columns if _experiment_columns is None else _experiment_columns,
        traversal if _experiment_exact_contiguous is None else _experiment_exact_contiguous,
    )


class NeighborhoodAttention(Attention):
    def __init__(self, mode, spatial, window, vector, columns=32, exact_contiguous=False, key_statistics="direct"):
        # Keep the qualified generic warp MMA and unchanged precision policy.
        # The selected columns, traversal and statistics loads change scheduling only.
        if key_statistics not in ("direct", "column", "staged", "column_staged"):
            raise ValueError("Unknown neighborhood KV statistics schedule.")
        if mode != "kv" and key_statistics != "direct":
            raise ValueError("Neighborhood statistics schedules require KV ownership.")
        super().__init__(
            mode,
            False,
            False,
            columns=columns,
            width=64,
            warps=4,
            centered=mode != "forward",
            vector=vector,
            kv_column_statistics=key_statistics in ("column", "column_staged"),
            stage_statistics=key_statistics in ("staged", "column_staged"),
        )
        self.volume = len(spatial) == 3
        self.residual_probability = self.volume and mode == "forward"
        self.depth, self.height, self.image_width = spatial if self.volume else (1, *spatial)
        self.window_d, self.window_h, self.window_w = window if self.volume else (1, *window)
        # Every owner then covers complete image rows, including the tail. The
        # active tiles are one interval in exactly the original traversal order.
        self.exact_contiguous = not self.volume and exact_contiguous and self.rows % self.image_width == 0

    @cute.jit
    def product(self, weights, source, offset, mma, thread, tid, result, shared_weights: cutlass.Constexpr = False):
        if cutlass.const_expr(self.residual_probability):
            residual_product(self, weights, source, offset, mma, thread, tid, result)
        else:
            Attention.product(self, weights, source, offset, mma, thread, tid, result, shared_weights)

    @cute.jit
    def visible(self, mask, batch, head, row, col, sq, sk, full):
        query_y, key_y = row // self.image_width, col // self.image_width
        temporal = True
        if cutlass.const_expr(self.volume):
            query_y, key_y = query_y % self.height, key_y % self.height
            plane = self.height * self.image_width
            z = cutlass.min(cutlass.max(row // plane - self.window_d // 2, 0), self.depth - self.window_d)
            temporal = col // plane >= z and col // plane < z + self.window_d
        y = cutlass.min(cutlass.max(query_y - self.window_h // 2, 0), self.height - self.window_h)
        x = cutlass.min(cutlass.max(row % self.image_width - self.window_w // 2, 0), self.image_width - self.window_w)
        return (
            temporal
            and row < sq
            and col < sk
            and key_y >= y
            and key_y < y + self.window_h
            and col % self.image_width >= x
            and col % self.image_width < x + self.window_w
        )

    @cute.jit
    def block_visibility(self, blocks, batch, head, query, key, rows: cutlass.Constexpr, columns: cutlass.Constexpr):
        return True, False

    @cute.jit
    def traversal(self, start, length):
        if cutlass.const_expr(self.volume):
            bounds = _volume_bounds(
                start,
                self.rows,
                self.depth,
                self.height,
                self.image_width,
                self.window_d,
                self.window_h,
                self.window_w,
                self.mode == "kv",
                minimum=cutlass.min,
                maximum=cutlass.max,
            )
            z0, z1, y0, y1, x0, x1 = bounds
            slots = cute.ceil_div(x1 - x0 + self.columns - 1, self.columns)
            return 0, (z1 - z0) * (y1 - y0) * slots, bounds
        bounds = _bounds(
            start,
            self.rows,
            self.height,
            self.image_width,
            self.window_h,
            self.window_w,
            self.mode == "kv",
            minimum=cutlass.min,
            maximum=cutlass.max,
        )
        y0, y1, x0, x1 = bounds
        if cutlass.const_expr(self.exact_contiguous):
            first, stop = _full_rows(y0, y1, self.image_width, self.columns)
            return first, stop, bounds
        slots = cute.ceil_div(x1 - x0 + self.columns - 1, self.columns)
        return 0, (y1 - y0) * slots, bounds

    @cute.jit
    def traversal_block(self, iteration, bounds):
        if cutlass.const_expr(self.volume):
            z0, z1, y0, y1, x0, x1 = bounds
            return _volume_tile(
                iteration, z0, y0, y1, x0, x1, self.height, self.image_width, self.columns, maximum=cutlass.max
            )
        if cutlass.const_expr(self.exact_contiguous):
            return iteration, True
        y0, y1, x0, x1 = bounds
        return _tile(iteration, y0, x0, x1, self.image_width, self.columns, maximum=cutlass.max)


class NeighborhoodBackward(JointBackward):
    def __init__(
        self, spatial, window, vector, base_vector, columns=(32, 32), exact_contiguous=False, key_statistics="direct"
    ):
        query_columns, keyvalue_columns = columns
        query_exact, keyvalue_exact = (exact_contiguous,) * 2 if type(exact_contiguous) is bool else exact_contiguous
        query_configuration = (query_columns, 64, 4, False, True, False, False)
        keyvalue_configuration = (keyvalue_columns, 64, 4, False, True, False, False)
        super().__init__(False, False, query_configuration, keyvalue_configuration, vector, base_vector, True)
        self.query = NeighborhoodAttention("q", spatial, window, vector, query_columns, query_exact)
        self.keyvalue = NeighborhoodAttention(
            "kv", spatial, window, vector, keyvalue_columns, keyvalue_exact, key_statistics
        )


@lru_cache(maxsize=128)
def _compile(
    device,
    mode,
    spatial,
    window,
    descriptors,
    columns,
    exact_contiguous,
    precision=DEFAULT_PRECISION,
    key_statistics=DEFAULT_KEY_STATISTICS,
    volume_schedule=None,
    volume_precision=None,
):
    dtypes = {
        torch.float16: cutlass.Float16,
        torch.bfloat16: cutlass.BFloat16,
        torch.float32: cutlass.Float32,
        torch.bool: cutlass.Boolean,
        torch.int32: cutlass.Int32,
    }
    arguments = [
        make_fake_tensor(
            dtypes[dtype], tuple(shape), stride=tuple(stride), memspace=cute.AddressSpace.gmem, assumed_align=alignment
        )
        for dtype, shape, stride, alignment in descriptors
    ]
    vector = copy_vector(tuple(descriptors[i] for i in (0, 1, 2, 4, 7, 9, 10, 11)))
    selected = volume_schedule
    if mode == "forward":
        if len(spatial) == 3 and selected is None:
            name, capability, sm_count = _device_schedule_metadata(device)
            selected = default_volume_schedule(
                device_name=name,
                capability=capability,
                sm_count=sm_count,
                shape=descriptors[0][1],
                spatial=spatial,
                window=window,
                dtype=str(descriptors[0][0]).split(".")[-1],
                vector=vector,
            )
        if len(spatial) == 3 and selected and vector >= 2:
            from .neighborhood_volume_forward import UnionVolumeForward, VolumeForward

            if isinstance(selected, VolumeUnionSchedule):
                program = UnionVolumeForward(spatial, window, vector, selected.tile, selected.columns)
            else:
                tile, hopper = selected
                program = VolumeForward(spatial, window, vector, tile)
                program.hopper = hopper
        else:
            program = NeighborhoodAttention(mode, spatial, window, vector, columns[0], exact_contiguous[0])
        if len(spatial) == 3 and volume_precision is not None:
            program.residual_probability = volume_precision
    else:
        program = NeighborhoodBackward(
            spatial,
            window,
            vector,
            copy_vector((descriptors[4], descriptors[7])),
            columns[1:],
            exact_contiguous[1:],
            key_statistics,
        )
        reconstructed = precision in ("reconstructed_dk", "weighted_dq_reconstructed_dk")
        fp32_probability = precision in ("fp32_p", "fp32_p_weighted_dq", "legacy_weighted") or reconstructed
        weighted = precision in (
            "weighted_dq",
            "fp32_p_weighted_dq",
            "legacy_weighted",
            "weighted_dq_reconstructed_dk",
        )
        program.query.experiment_reconstruct_center = reconstructed
        program.keyvalue.experiment_reconstruct_center = reconstructed
        program.query.experiment_fp32_probability = fp32_probability
        program.keyvalue.experiment_fp32_probability = fp32_probability
        if weighted:
            # Reuse the qualified dual-product and row-sum ownership. The
            # actual-O center stays separate when reconstruction publishes t.
            program.query.baseline_precision = False
            program.query.experiment_weighted_dq = True
            program.query.experiment_normalized_mean = precision != "legacy_weighted"
    # Specialize on the actual schedule and all 14 operand descriptors. CUDA
    # ordinals, pointers, scale and the current stream are process-local inputs.
    signature = (
        _device_schedule_metadata(device),
        mode,
        spatial,
        window,
        descriptors,
        columns,
        exact_contiguous,
        precision,
        key_statistics,
        selected,
        volume_precision,
    )

    def compile_kernel():
        return cute.compile(
            program,
            *arguments,
            cutlass.Float32(1),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )

    with torch.cuda.device(device):
        return load_or_compile(signature, compile_kernel, cute.runtime.load_module)


def compile_for_tensors(mode, tensors, spatial, window):
    columns, traversal = effective_schedule(tensors, spatial, window)
    unique = {}
    for tensor in tensors:
        identity = id(tensor)
        if identity not in unique:
            unique[identity] = descriptor(tensor)
    return _compile(
        tensors[0].device.index,
        mode,
        spatial,
        window,
        tuple(unique[id(t)] for t in tensors),
        columns,
        traversal,
        _experiment_precision,
        _experiment_key_statistics if mode == "backward" else "direct",
        _experiment_volume_schedule if mode == "forward" else None,
        _experiment_volume_precision if mode == "forward" else None,
    )


def native_forward_enabled(spatial):
    return (
        len(spatial) == 3
        and _experiment_columns is None
        and _experiment_exact_contiguous is None
        and _experiment_volume_schedule is None
        and _experiment_volume_precision is None
    )


def launch(mode, tensors, spatial, window, scale):
    function = compile_for_tensors(mode, tensors, spatial, window)
    with torch.cuda.device(tensors[0].device):
        function(*tensors, scale)

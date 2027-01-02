"""Paired BF16 text attention calls on H100 SXM, starting from projected operands."""

import argparse
import hashlib
import json
import platform
import statistics
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.reference import fp64_reference, rounded_reference
from kohakufa_cute import automatic_scaled_dot_product_attention, h100_text


def visibility(batch, pattern, device):
    positions = torch.arange(768, device=device)
    if pattern in ("mixed", "ragged"):
        # Keep single-key cancellation separate from variable-length timing.
        shortest = 1 if pattern == "mixed" else 2
        counts = torch.tensor([shortest, 4, 152, 492, 650, 768], device=device)
        lengths = counts[torch.arange(batch, device=device) % len(counts)]
        # Split between streams with 256 and 512 slots respectively.
        first = (lengths + 2) // 3
        second = lengths - first
        return (positions < first[:, None]) | ((positions >= 256) & (positions < 256 + second[:, None]))
    if pattern in ("full", "empty"):
        return torch.full((batch, 768), pattern == "full", dtype=torch.bool, device=device)
    if pattern != "split":
        raise ValueError(pattern)
    return ((positions < 80) | ((positions >= 256) & (positions < 668))).repeat(batch, 1)


def operands(batch, heads, length, pattern, device):
    # Match the compiled Q/K and sequence-major V/dO projection layouts.
    options = dict(dtype=torch.bfloat16, device=device)
    q = torch.randn(batch, heads, length, 64, **options)
    k = torch.randn(batch, heads, 768, 64, **options)
    v = torch.randn(batch, 768, heads, 64, **options).transpose(1, 2)
    dout = torch.randn(batch, length, heads, 64, **options).transpose(1, 2)
    mask = visibility(batch, pattern, device)[:, None, None, :]
    return (q, k, v), dout, mask


class TrainingPair:
    """Hold the loaded programs and the separate forward and backward graphs."""

    def __init__(self, inputs, dout, mask, previous, stream):
        from kohakufa_cute import kernels, native

        self.programs = []
        compile_program = kernels.cute.compile

        def record(program, *args, **kwargs):
            if isinstance(program, kernels.TextTiles) == previous:
                raise AssertionError(f"Unexpected launch program {type(program).__name__}")
            function = compile_program(program, *args, **kwargs)
            self.programs.append(function)
            return function

        native.extension().clear_cache()
        kernels._compile_kernel.cache_clear()
        with ExitStack() as stack:
            if previous:
                stack.enter_context(patch.object(h100_text, "eligible", return_value=False))
            stack.enter_context(patch.object(kernels.cute, "compile", record))

            def attention():
                return automatic_scaled_dot_product_attention(*inputs, attn_mask=mask, scale=0.125)

            self.capture(attention, inputs, dout, stream)
            if len(self.programs) != 2:
                raise AssertionError("Expected one forward and one backward program")

    def capture(self, attention, inputs, dout, stream):
        self.forward = torch.cuda.CUDAGraph()
        self.backward = torch.cuda.CUDAGraph()
        for _ in range(3):
            torch.autograd.grad(attention(), inputs, dout)
        stream.synchronize()
        with torch.cuda.graph(self.forward, stream=stream):
            self.out = attention()
        self.forward.replay()
        stream.synchronize()
        with torch.cuda.graph(self.backward, stream=stream):
            self.grads = torch.autograd.grad(self.out, inputs, dout, retain_graph=True)

    def run(self):
        self.forward.replay()
        self.backward.replay()
        return self.out.detach(), *self.grads

    def measure(self, iterations):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2 * iterations + 1)]
        events[0].record()
        for i in range(iterations):
            self.forward.replay()
            events[2 * i + 1].record()
            self.backward.replay()
            events[2 * i + 2].record()
        events[-1].synchronize()
        times = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
        return {
            "forward": statistics.mean(times[::2]),
            "backward": statistics.mean(times[1::2]),
            "combined": events[0].elapsed_time(events[-1]) / iterations,
        }


def compact_inputs(values, mask):
    # Compaction normally happens once before projection, outside the measured call.
    q, k, v = values
    batch, heads, slots, width = k.shape
    kv = torch.stack([k.transpose(1, 2), v.transpose(1, 2)], dim=2).flatten(2)
    compact, keep = h100_text.compact_text_context(kv, mask[:, 0, 0])
    k, v = compact.reshape(batch, slots, 2, heads, width).unbind(2)
    return (
        q.transpose(1, 2).contiguous().transpose(1, 2),
        k.contiguous().transpose(1, 2),
        v.contiguous().transpose(1, 2),
    ), keep


def pack_flash(inputs, mask):
    """Give each prompt a real sequence and a nonempty padding sequence."""
    q, k, v = inputs
    batch, heads, slots, width = k.shape
    valid = mask[:, 0, 0]
    lengths = valid.sum(dim=1, dtype=torch.int32)
    sizes = torch.cat([lengths, slots + 1 - lengths])
    offsets = torch.nn.functional.pad(sizes.cumsum(0, dtype=torch.int32), (1, 0))
    order = torch.argsort((~valid).flatten().int(), stable=True)

    def pack(x):
        real = x.transpose(1, 2).flatten(0, 1).index_select(0, order)
        return torch.cat([real, x.new_zeros(batch, heads, width)]).detach().requires_grad_()

    def unpack(x):
        real = x[: batch * slots]
        original = torch.empty_like(real).index_copy_(0, order, real)
        return original.view(batch, slots, heads, width).transpose(1, 2)

    return (q, pack(k), pack(v)), offsets, unpack


class PackedFlash(TrainingPair):
    """Match the fixed-storage caller, including the per-layer query padding."""

    def __init__(self, inputs, dout, mask, stream):
        from torch.nn.attention.varlen import varlen_attn

        packed, offsets, self.unpack = pack_flash(inputs, mask)
        q, k, v = packed
        batch, heads, length, width = q.shape

        def attention():
            starts = torch.arange(batch, device=q.device, dtype=torch.int32) * length
            padding = torch.arange(batch + 1, device=q.device, dtype=torch.int32) + batch * length
            queries = torch.cat([q.transpose(1, 2).flatten(0, 1), q.new_zeros(batch, heads, width)])
            out = varlen_attn(queries, k, v, torch.cat([starts, padding]), offsets, length, mask.shape[-1] + 1)
            return out[: batch * length].view(batch, length, heads, width).transpose(1, 2)

        self.packed_inputs = packed, offsets
        self.capture(attention, packed, dout, stream)
        # Check the replay separately, outside all timing windows.
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profile:
            self.forward.replay()
            self.backward.replay()
            stream.synchronize()
        kernels = {event.name for event in profile.events() if event.device_type == torch.autograd.DeviceType.CUDA}
        if not all(any(tag in kernel for kernel in kernels) for tag in ("flash_fwd", "flash_bwd")):
            raise AssertionError("Expected packed FlashAttention forward and backward kernels")

    def run(self):
        out, dq, dk, dv = super().run()
        return out, dq, self.unpack(dk), self.unpack(dv)


@torch.no_grad()
def check(inputs, dout, mask, previous, actual, *, packed=False):
    if not packed and not all(torch.equal(a, b) for a, b in zip(previous, actual, strict=True)):
        raise AssertionError("Changed a result relative to the generic mask schedule")
    if packed and not all(torch.isfinite(t).all() for t in previous):
        raise AssertionError("Nonfinite packed FlashAttention result")
    for gradient in (*actual[2:], *previous[2:]):
        if gradient.masked_select(~mask.transpose(-1, -2)).count_nonzero().item():
            raise AssertionError("Hidden keys received a gradient")
    errors = {"fp64": [], "rounded": []}
    zero_residuals = {}
    if packed:
        errors["flash_fp64"] = []
    for i in range(len(dout)):
        # Bound reference storage to one image even on the longest fine grid.
        x = tuple(t[i : i + 1] for t in inputs)
        dy = dout[i : i + 1]
        keep = mask[i : i + 1]
        for name, fn, kwargs in (
            ("fp64", fp64_reference, {}),
            ("rounded", rounded_reference, {"output": actual[0][i : i + 1]}),
        ):
            ref = fn(x, dy, keep, scale=0.125, **kwargs)
            outputs = [(name, actual)]
            if name == "fp64" and packed:
                outputs.append(("flash_fp64", previous))
            for key, result in outputs:
                gaps = []
                zeros = []
                for got, expected in zip(result, ref, strict=True):
                    norm = expected.norm(dim=(-1, -2))
                    residual = (got[i : i + 1].double() - expected).norm(dim=(-1, -2))
                    if name == "fp64":
                        zeros.append(torch.where(norm == 0, residual, 0).amax())
                    relative = torch.where((norm == 0) & (residual == 0), 0, residual / norm)
                    gaps.append(relative[0])
                errors[key].append(torch.stack(gaps))
                if zeros:
                    zero_residuals.setdefault(key, []).append(torch.stack(zeros))
    result = {name: torch.stack(rows).amax(dim=(0, 2)).tolist() for name, rows in errors.items()}
    if not all(value <= 0.01 for key in ("fp64", "flash_fp64") for value in result.get(key, ())):
        absolute = {name: torch.stack(rows).amax(dim=0).tolist() for name, rows in zero_residuals.items()}
        raise AssertionError(dict(relative=result, zero_reference_absolute_norm=absolute))
    return result


def run_case(batch, heads, length, pattern, repeats, output, baseline):
    values, dout, mask = operands(batch, heads, length, pattern, "cuda")
    packed = baseline == "flash"
    if packed:
        values, mask = compact_inputs(values, mask)
    inputs = tuple(t.requires_grad_() for t in values)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        reference = PackedFlash(inputs, dout, mask, stream) if packed else TrainingPair(inputs, dout, mask, True, stream)
        pairs = {baseline: reference, "text": TrainingPair(inputs, dout, mask, False, stream)}
        previous, actual = reference.run(), pairs["text"].run()
        try:
            errors = check(inputs, dout, mask, previous, actual, packed=packed)
        except Exception:
            torch.save((inputs, dout, mask, previous, actual), output.with_suffix(".failed.pt"))
            raise
        del previous, actual
        iterations = max(3, min(50, 3 * 32 * 24 * 4096 // (batch * heads * length)))
        for _ in range(3):
            for pair in pairs.values():
                pair.measure(iterations)
        rows = []
        for i in range(repeats):
            order = (baseline, "text") if i % 2 == 0 else ("text", baseline)
            rows.append({name: pairs[name].measure(iterations) for name in order})
    stream.synchronize()
    summary = {}
    for name in pairs:
        costs = [r[name]["combined"] for r in rows]
        median = statistics.median(costs)
        summary[name] = dict(median_ms=median, mad_ms=statistics.median(abs(v - median) for v in costs))
    return dict(
        batch=batch,
        heads=heads,
        queries=length,
        keys=768,
        pattern=pattern,
        iterations=iterations,
        strides=[list(t.stride()) for t in (*inputs, dout, mask)],
        max_per_head_errors=errors,
        summary=summary,
        samples_ms=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", choices=("previous", "flash"), default="previous")
    parser.add_argument("--batch", type=int, choices=(1, 4, 8, 16, 32), default=32)
    parser.add_argument("--length", type=int, nargs="+", default=[4096], help="Coarse query lengths")
    parser.add_argument("--heads", type=int, nargs="+", choices=(6, 24), default=[24, 6])
    parser.add_argument("--pattern", nargs="+", choices=("split", "mixed", "ragged", "full", "empty"), default=["split"])
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 2 or args.repeats % 2 or any(not 192 <= n <= 4224 for n in args.length):
        parser.error("Use an even number of rounds and coarse lengths from 192 to 4224")
    if args.baseline == "flash" and "empty" in args.pattern:
        parser.error("The packed caller substitutes a visible null token for empty captions. Use mixed for this case.")
    props = torch.cuda.get_device_properties(0)
    if props.name != "NVIDIA H100 80GB HBM3" or props.multi_processor_count != 132:
        parser.error("This benchmark requires a full H100 SXM")
    torch.manual_seed(118)
    torch.backends.cuda.enable_cudnn_sdp(False)
    files = [Path(__file__), Path(h100_text.__file__), Path(h100_text.__file__).with_name("kernels.py")]
    result = dict(
        source=args.source_revision,
        hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cutlass=version("nvidia-cutlass-dsl"),
        ffi=version("apache-tvm-ffi"),
        device=props.name,
        sm_count=props.multi_processor_count,
        total_memory=props.total_memory,
        seed=118,
        baseline=args.baseline,
        metric_order=["O", "dQ", "dK", "dV"],
        fp64_limit=0.01,
        cases=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for length in args.length:
        for heads in args.heads:
            for pattern in args.pattern:
                queries = length * (4 if heads == 6 else 1)
                case = run_case(args.batch, heads, queries, pattern, args.repeats, args.output, args.baseline)
                result["cases"].append(case)
                args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                print(queries, heads, pattern, case["summary"], flush=True)


if __name__ == "__main__":
    main()

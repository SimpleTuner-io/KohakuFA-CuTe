"""Compare the HDiT+ dense image path with its previous schedule on a full H100."""

import argparse
import json
import math
import re
import statistics
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.reference import fp64_reference, rounded_reference
from kohakufa_cute import h100_image, scaled_dot_product_attention


def operands(batch, layout, device, length=4096):
    def projection():
        return torch.randn(batch, length, 24, 64, device=device, dtype=torch.bfloat16).transpose(1, 2)

    q, k, v, dout = (projection() for _ in range(4))
    if layout == "rotary":
        # The model rotates Q/K, then subtracts the output projection onto V
        # before merging heads. That layout also gives a contiguous dO.
        q, k, dout = q.contiguous(), k.contiguous(), dout.contiguous()
    return [x.requires_grad_() for x in (q, k, v)], dout


class Replay:
    """Hold compiled modules and saved forward tensors across native cache resets."""

    def __init__(self, name, inputs, dout, stream):
        from kohakufa_cute import kernels, native

        self.name = name
        self.programs = []
        self.forward = torch.cuda.CUDAGraph()
        self.backward = torch.cuda.CUDAGraph()
        with ExitStack() as stack:
            attention = scaled_dot_product_attention
            if name == "flash":
                stack.enter_context(torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION))
                attention = torch.nn.functional.scaled_dot_product_attention
            else:
                native.extension().clear_cache()
                kernels._compile_kernel.cache_clear()
                if name == "previous":
                    stack.enter_context(patch.object(h100_image, "eligible", return_value=False))
                compile_program = kernels.cute.compile

                def record(program, *args, **kwargs):
                    if isinstance(program, kernels.ImageTiles) != (name == "image"):
                        raise AssertionError(f"Unexpected {name} dispatch to {type(program).__name__}")
                    function = compile_program(program, *args, **kwargs)
                    self.programs.append(function)
                    return function

                stack.enter_context(patch.object(kernels.cute, "compile", record))
            for _ in range(3):
                out = attention(*inputs, scale=0.125)
                torch.autograd.grad(out, inputs, dout)
            stream.synchronize()
            with torch.cuda.graph(self.forward, stream=stream):
                self.out = attention(*inputs, scale=0.125)
            self.forward.replay()
            stream.synchronize()
            with torch.cuda.graph(self.backward, stream=stream):
                self.grads = torch.autograd.grad(self.out, inputs, dout, retain_graph=True)
            if name != "flash" and len(self.programs) != 2:
                raise AssertionError("Expected one forward and one backward program")

    def run(self):
        self.forward.replay()
        self.backward.replay()
        return self.out.detach(), *self.grads

    def sample(self, iterations):
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2 * iterations + 1)]
        events[0].record()
        for i in range(iterations):
            self.forward.replay()
            events[2 * i + 1].record()
            self.backward.replay()
            events[2 * i + 2].record()
        events[-1].synchronize()
        times = [start.elapsed_time(stop) for start, stop in zip(events, events[1:])]
        return {
            "forward": statistics.mean(times[::2]),
            "backward": statistics.mean(times[1::2]),
            "joint": events[0].elapsed_time(events[-1]) / iterations,
        }


@torch.no_grad()
def check(inputs, dout, actual, output, flash=None):
    """Bound the reference allocation while checking every batch and head."""
    maxima = {}
    for b in range(inputs[0].shape[0]):
        for h in range(0, inputs[0].shape[1], 4):
            index = (slice(b, b + 1), slice(h, h + 4))
            sample = [x[index] for x in inputs]
            got = [x[index] for x in actual]
            for policy, reference in (("fp64", fp64_reference), ("rounded", rounded_reference)):
                kwargs = {"output": got[0]} if policy == "rounded" else {}
                expected = reference(sample, dout[index], scale=0.125, **kwargs)
                comparisons = [(policy, got)]
                if flash is not None and policy == "fp64":
                    comparisons.append(("flash_fp64", [x[index] for x in flash]))
                for label, values in comparisons:
                    for field, tensor, target in zip(("output", "dq", "dk", "dv"), values, expected, strict=True):
                        error = (tensor.double() - target).norm(dim=(-1, -2))
                        norm = target.norm(dim=(-1, -2))
                        ratio = torch.where(norm > 0, error / norm, torch.where(error == 0, 0.0, torch.inf))
                        worst = ratio.max().item()
                        if not math.isfinite(worst) or worst >= 0.01:
                            saved = [t.detach().cpu() for t in (*sample, dout[index], *values)]
                            torch.save(saved, output.with_suffix(f".{label}-{field}-{b}-{h}.pt"))
                            raise AssertionError((label, field, b, h, worst))
                        key = f"{label}_{field}"
                        maxima[key] = max(maxima.get(key, 0.0), worst)
    return maxima


def run_case(batch, layout, repeats, output, length=4096):
    inputs, dout = operands(batch, layout, "cuda", length)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        paths = [Replay(name, inputs, dout, stream) for name in ("previous", "image", "flash")]
        with torch.no_grad():
            for value in (*inputs, dout):
                value.normal_()
            for path in paths:
                for tensor in (path.out, *path.grads):
                    tensor.fill_(torch.nan)
        control, actual, flash = [path.run() for path in paths]
        errors = check(inputs, dout, actual, output, flash)
        for field, got, expected in zip(("output", "dq", "dk", "dv"), actual, control, strict=True):
            if not torch.equal(got, expected):
                mismatch = (got != expected).flatten(2).any(-1).nonzero()[0]
                b, h = mismatch.tolist()
                saved = [t[b, h].detach().cpu() for t in (*inputs, dout, *actual, *control)]
                torch.save(saved, output.with_suffix(f".mismatch-{field}-{b}-{h}.pt"))
                raise AssertionError(("previous", field, b, h))
        iterations = max(1, math.ceil(100 / min(path.sample(1)["joint"] for path in paths)))
        samples = {p.name: [] for p in paths}
        for run in range(repeats + 1):
            shift = run % len(paths)
            for path in paths[shift:] + paths[:shift]:
                entry = path.sample(iterations)
                if run:
                    samples[path.name].append(entry)
        stream.synchronize()
    medians = {
        name: {field: statistics.median(e[field] for e in values) for field in ("forward", "backward", "joint")}
        for name, values in samples.items()
    }
    return dict(
        batch=batch,
        length=length,
        layout=layout,
        strides=[t.stride() for t in (*inputs, dout)],
        maximum_relative_error=errors,
        iterations=iterations,
        samples_ms=samples,
        median_ms=medians,
    )


def source_hashes():
    package = Path(h100_image.__file__).parent
    sources = {
        f"src/kohakufa_cute/{name}": package / name
        for name in ("api.py", "_ops.py", "native.py", "native.cpp", "kernels.py", "h100_image.py")
    }
    script = Path(__file__)
    sources["benchmarks/experiments/hopper/hdit_global.py"] = script
    sources["benchmarks/reference.py"] = script.parents[2] / "reference.py"
    return {name: sha256(path.read_bytes()).hexdigest() for name, path in sources.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, nargs="+", choices=(1, 4, 8, 16, 32), default=[32])
    parser.add_argument("--length", type=int, nargs="+", default=[4096], help="Equal query and key lengths, 192 to 4224")
    parser.add_argument("--layout", nargs="+", choices=("rotary", "transposed"), default=["rotary", "transposed"])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    args = parser.parse_args()
    if any(not 192 <= n <= 4224 for n in args.length):
        parser.error("Use image sequence lengths from 192 through 4224.")
    if args.repeats < 3 or args.output.exists():
        parser.error("Use at least three repeats and a new output path.")
    if not re.fullmatch(r"[0-9a-f]{40}", args.source_revision):
        parser.error("Provide the full commit or source tree object ID.")
    if not torch.cuda.is_available():
        parser.error("Expected a full H100 SXM.")
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if not h100_image.is_full_h100(device):
        parser.error("Expected a full H100 SXM.")
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(72)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    results = dict(
        source_revision=args.source_revision,
        source_sha256=source_hashes(),
        device=device.name,
        sm_count=device.multi_processor_count,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        stack={pkg: version(pkg) for pkg in ("triton", "apache-tvm-ffi", "nvidia-cutlass-dsl", "cuda-bindings")},
        capability=torch.cuda.get_device_capability(),
        device_bytes=device.total_memory,
        contract="BF16, D64, scale 0.125, unmasked dense. Relative L2 below 1% for each component and head.",
        timing="Warm CUDA graph replay. Groups rotate the three backends on the same inputs.",
        seed=72,
        cases=[],
    )
    for batch in args.batch:
        for length in args.length:
            for layout in args.layout:
                case = run_case(batch, layout, args.repeats, args.output, length)
                results["cases"].append(case)
                args.output.write_text(json.dumps(results, indent=2) + "\n")
                print(batch, length, layout, case["median_ms"], case["maximum_relative_error"], flush=True)


if __name__ == "__main__":
    main()

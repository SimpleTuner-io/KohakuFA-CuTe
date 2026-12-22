"""Profile the SimpleTuner Qwen4 training layers in an isolated process.

Run with torchrun --standalone --nproc-per-node=2 -m benchmarks.qwen4_layers
to include SimpleTuner's head exchange and PLE boundary reconstruction.
"""

import argparse
import os
import statistics
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import torch
import torch.distributed as dist
from simpletuner.helpers.models.qwen4 import context_parallel as st
from simpletuner.helpers.models.qwen4 import gated_delta
from torch.distributed.device_mesh import init_device_mesh
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from kohakufa_cute.qwen4 import causal_conv1d_silu, gdn_l2_norm, gdn_solve, ple_rms_norm


def _conv(x, weight, bias=None, activation=None, dilation=1, **kwargs):
    assert activation == "silu" and bias is None
    return causal_conv1d_silu(x.transpose(1, 2), weight, dilation).transpose(1, 2)


def _rms(module, x):
    assert module.group_size == 2048 and module.eps == 1e-6
    return ple_rms_norm(x, module.weight)


def _solve(system, rhs, *, upper, unitriangular):
    assert not upper and unitriangular
    return gdn_solve(system, rhs)


@contextmanager
def _candidate(compiled):
    # Bind only during the measured layer call. No installed model files are changed.
    with (
        patch.object(st, "causal_conv1d_fn", _conv),
        patch.object(hf, "causal_conv1d_fn", _conv),
        # Inductor fuses grouped RMS with the adjacent gate and residual operations.
        nullcontext() if compiled else patch.object(hf.Qwen4MoeTextRMSNorm, "forward", _rms),
        patch.object(gated_delta, "l2norm", gdn_l2_norm),
        patch.object(torch.linalg, "solve_triangular", _solve),
    ):
        yield


def _layer(name, tokens):
    torch.manual_seed(371)
    config = hf.Qwen4MoeTextConfig(
        ple_embed_dim=2048, ple_layer_ids=[2], ngram_vocab_size_base=16384, eos_token_id=248044, output_gate_type="sigmoid"
    )
    if name == "gdn":
        module = hf.Qwen4MoeTextGatedDeltaNet(config, 0)
        module.dt_bias.detach().fill_(-3)
        width = config.hidden_size

        def forward(x, cp):
            return st._linear_attention(module, x, qwen4_cp=cp)

    else:
        module = hf.Qwen4MoeTextPLELayer(config, 1, 0)
        width = config.hidden_size * config.hc_count
        ids = torch.randint(0, config.vocab_size, (1, tokens), device="cuda")

        def forward(x, cp):
            return st._ple(module, x, ids, None, qwen4_cp=cp)

    module.cuda().bfloat16().requires_grad_(False)
    x = torch.randn(1, tokens, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    return forward, x, torch.randn_like(x)


def _step(fn, x, dy, cp):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = fn(x, cp)
    return y.detach(), torch.autograd.grad(y, x, dy)[0]


def _time(fn, repeats, cp):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    if cp:
        dist.barrier()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
    for event in events[:-1]:
        event.record()
        fn()
    events[-1].record()
    torch.cuda.synchronize()
    samples = torch.tensor([a.elapsed_time(b) for a, b in zip(events, events[1:])], device="cuda")
    if cp:
        dist.all_reduce(samples, op=dist.ReduceOp.MAX)
    return samples.tolist()


def _check(actual, expected, cp, limit):
    ratios = torch.stack(
        [
            (x.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-30)
            for x, ref in zip(actual, expected, strict=True)
        ]
    )
    if cp:
        dist.all_reduce(ratios, op=dist.ReduceOp.MAX)
    if not (ratios <= limit).all().item():
        raise AssertionError(f"Output and input VJP relative L2 errors {ratios.tolist()} exceeded {limit}")
    return ratios.tolist()


def measure(name, tokens, cp, repeats, compile_layer):
    fn, x, dy = _layer(name, tokens)
    reference = _step(fn, x, dy, None)
    if cp:

        def local(t):
            return t.chunk(cp.size, dim=1)[cp.rank].contiguous()

        reference = tuple(local(t) for t in reference)
        x, dy = local(x).detach().requires_grad_(), local(dy)

    def bind():
        if not compile_layer:
            return fn
        # The signed square root amplifies gate changes if fusion drops BF16 casts.
        torch.compiler.reset()
        return torch.compile(fn, fullgraph=True, options={"emulate_precision_casts": True})

    active = bind()

    def step():
        return _step(active, x, dy, cp)

    base = step()
    baseline_error = _check(base, reference, cp, 0.01)
    samples = _time(step, repeats, cp)
    with _candidate(compile_layer):
        active = bind()
        result = step()
        error = _check(result, base, cp, 0.005)
        global_error = _check(result, reference, cp, 0.01)
        candidate = _time(step, repeats, cp) + _time(step, repeats, cp)
    active = bind()
    samples += _time(step, repeats, cp)
    if not cp or cp.rank == 0:
        print(name, tokens, "baseline vs global", baseline_error, "CuTe vs baseline", error, "CuTe vs global", global_error)
        for label, values in (("baseline", samples), ("CuTe", candidate)):
            print(name, tokens, label, "median ms", statistics.median(values), "samples", values, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[8192])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    size = int(os.environ.get("WORLD_SIZE", 1))
    if args.repeats < 1 or any(n <= 0 or n % size for n in args.tokens):
        parser.error("Use positive repetitions and sequence lengths divisible by the mesh size")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    cp = None
    if size > 1:
        mesh = init_device_mesh("cuda", (size,), mesh_dim_names=("cp",))
        cp = st.Qwen4Context(mesh["cp"].get_group())
    try:
        for tokens in args.tokens:
            for name in ("gdn", "ple"):
                measure(name, tokens, cp, args.repeats, args.compile)
    finally:
        if cp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

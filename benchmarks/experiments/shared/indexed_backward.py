"""Measure the effect of dQ ownership on complete indexed attention training calls."""

import json
import statistics
from contextlib import nullcontext
from unittest.mock import patch

import torch

from kohakufa_cute import indexed_attention, native
from tests.test_indexed_attention import _case


def _sliced_query(device, causal, masked, descriptors):
    return native.kernels.kernel_configuration(device, "q", descriptors)


def compare(queries, keys):
    torch.manual_seed(307 + queries + keys)
    inputs = tuple(
        torch.randn(1, length, heads, 256, device="cuda", dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
        for length, heads in ((queries, 16), (keys, 2), (keys, 2))
    )
    selection, _ = _case(queries, keys, batch=1, device="cuda", topk=512)
    dout = torch.randn_like(inputs[0])

    def train():
        output = indexed_attention(*inputs, *selection)
        return output, *torch.autograd.grad(output, inputs, dout)

    kernels = native.kernels
    graphs, results = {}, {}
    for name, control in (
        ("sliced", patch.object(kernels, "backward_query_configuration", _sliced_query)),
        ("default", nullcontext()),
    ):
        torch.cuda.synchronize()
        native.extension().clear_cache()
        with control, patch.object(kernels, "_compile_kernel", wraps=kernels._compile_kernel) as calls:
            train()
            backward = [call.args for call in calls.call_args_list if call.args[1] == "backward"]
            expected = (32, 128, 4) if name == "sliced" else (64, 256, 8)
            if len(backward) != 1 or backward[0][5][:3] != expected:
                raise RuntimeError(f"Expected {name} dQ tile {expected} on this device")
            train()
            graphs[name] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[name], stream=torch.cuda.current_stream()):
                results[name] = train()
            graphs[name].replay()

    for x, y in zip(results["default"], results["sliced"], strict=True):
        torch.testing.assert_close(x, y, atol=0, rtol=0)

    for _ in range(5):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    samples = {name: [] for name in graphs}
    repeats = 5 if keys <= 8192 else 2
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i in range(24):
        for name in reversed(graphs) if i % 2 else graphs:
            start.record()
            for _ in range(repeats):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / repeats)
    medians = {name: statistics.median(values) for name, values in samples.items()}
    return {"queries": queries, "keys": keys, "median_ms": medians, "samples_ms": samples}


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        for q, k in ((512, 8192), (512, 32768), (512, 2048), (67, 579)):
            print(json.dumps(compare(q, k)), flush=True)

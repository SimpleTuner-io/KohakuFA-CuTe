"""H100 image attention dispatch, dynamic cache boundaries and gradients."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from benchmarks.experiments.hopper.hdit_global import check, operands
from benchmarks.reference import fp64_reference, metrics, rounded_reference
from kohakufa_cute import h100_image, scaled_dot_product_attention


class ImagePolicyTests(unittest.TestCase):
    def setUp(self):
        self.props = SimpleNamespace(
            name="NVIDIA H100 80GB HBM3", major=9, minor=0, multi_processor_count=132, total_memory=85_000_000_000
        )
        self.enterContext(patch.object(torch.cuda, "get_device_properties", return_value=self.props))

    def selected(self, mode="backward", *, batch=32, heads=24, kv_heads=24, dim=64, dtype=torch.bfloat16, **changes):
        layouts = [(dtype, (batch, heads, -1, dim), (-8, -8, -8, 1), 16)] * 14
        layouts[1] = layouts[2] = (dtype, (batch, kv_heads, -1, dim), (-8, -8, -8, 1), 16)
        arguments = dict(
            device=0,
            mode=mode,
            causal=False,
            masked=False,
            layouts=layouts,
            configuration=(64, 64, 4, True, mode == "backward", True, True),
            kv_configuration=(64, 64, 4, True, True, True, True),
            vector=8,
            base_vector=8,
        )
        return h100_image.eligible(**(arguments | changes))

    def test_only_qualified_image_schedules(self):
        for mode in ("forward", "backward"):
            for batch in (1, 4, 8, 16, 32):
                self.assertTrue(self.selected(mode, batch=batch))
            for changes in (
                dict(masked=True),
                dict(causal=True),
                dict(kv_heads=8),
                dict(heads=6, kv_heads=6),
                *(dict(dim=dim) for dim in (16, 128, 256, 512)),
                dict(dtype=torch.float16),
                dict(vector=1),
                dict(base_vector=4),
                dict(batch=2),
                dict(batch=64),
                dict(configuration=(64, 64, 4, True, mode == "backward", False, False)),
                dict(kv_configuration=(32, 64, 4, True, True, True, True)),
            ):
                with self.subTest(mode=mode, changes=changes):
                    self.assertFalse(self.selected(mode, **changes))

    def test_other_hopper_devices_and_partitions_keep_the_original_schedule(self):
        for name, count in (("NVIDIA H100 PCIe", 114), ("NVIDIA H200", 132), ("NVIDIA H100 80GB HBM3", 66)):
            self.props.name, self.props.multi_processor_count = name, count
            self.assertFalse(self.selected())

        self.props.name = "NVIDIA H100 80GB HBM3"
        self.props.multi_processor_count = 132
        self.props.total_memory = 68_000_000_000
        self.assertFalse(self.selected())

    def test_specialization_does_not_modify_fallback(self):
        def owner():
            return SimpleNamespace(full_visibility=False, full_copies=False, stage_statistics=False)

        generic = SimpleNamespace(query=owner(), keyvalue=owner())
        tuned = h100_image.complete_tiles(generic, "backward")
        self.assertTrue(tuned.query.full_visibility and tuned.keyvalue.full_copies)
        self.assertTrue(tuned.keyvalue.stage_statistics)
        self.assertFalse(tuned.query.stage_statistics)
        self.assertFalse(generic.keyvalue.stage_statistics or generic.query.full_visibility or generic.keyvalue.full_copies)


class ImageBenchmarkTests(unittest.TestCase):
    def test_rotary_and_transposed_views(self):
        for layout in ("rotary", "transposed"):
            with self.subTest(layout=layout):
                (q, k, v), dout = operands(32, layout, "meta")
                for tensor in (q, k, v, dout):
                    self.assertEqual(tensor.shape, (32, 24, 4096, 64))
                    self.assertEqual(tensor.dtype, torch.bfloat16)
                self.assertEqual(q.is_contiguous(), layout == "rotary")
                self.assertEqual(q.stride(), k.stride())
                self.assertEqual(v.stride(), (6291456, 64, 1536, 1))
                self.assertEqual(dout.stride(), q.stride())

    def test_reference_checks_each_gradient_on_the_last_head(self):
        generator = torch.Generator().manual_seed(91)
        q, k, v, dout = [torch.randn(2, 5, 16, 8, generator=generator, dtype=torch.bfloat16) for _ in range(4)]
        inputs = [q, k, v]
        result = [tensor.bfloat16() for tensor in fp64_reference(inputs, dout, scale=0.125)]
        with TemporaryDirectory() as directory:
            output = Path(directory) / "results.json"
            errors = check(inputs, dout, result, output, flash=result)
            self.assertEqual(len(errors), 12)
            self.assertLess(max(errors.values()), 0.01)
            for index, name in enumerate(("output", "dq", "dk", "dv")):
                with self.subTest(field=name):
                    corrupt = [t.clone() for t in result]
                    corrupt[index][-1, -1].zero_()
                    with self.assertRaises(AssertionError) as caught:
                        check(inputs, dout, corrupt, output)
                    self.assertEqual(caught.exception.args[0][:4], ("fp64", name, 1, 4))
                    self.assertTrue(output.with_suffix(f".fp64-{name}-1-4.pt").is_file())


def _full_h100():
    return torch.cuda.is_available() and h100_image.is_full_h100(
        torch.cuda.get_device_properties(torch.cuda.current_device())
    )


@unittest.skipUnless(_full_h100(), "Requires a full H100 SXM")
class ImageAttentionTests(unittest.TestCase):
    def setUp(self):
        from kohakufa_cute import kernels, native

        self.kernels = kernels
        self.extension = native.extension()
        self.reset()
        self.addCleanup(self.reset)
        torch.manual_seed(7351)

    def reset(self):
        self.extension.clear_cache()
        self.kernels._compile_kernel.cache_clear()

    def inputs(self, queries, keys):
        def tensor(n):
            return torch.randn(1, n, 24, 64, dtype=torch.bfloat16, device="cuda").transpose(1, 2)

        return tensor(queries).contiguous(), tensor(keys).contiguous(), tensor(keys), tensor(queries).contiguous()

    def run_attention(self, operands, scale, call=scaled_dot_product_attention):
        q, k, v, dout = operands
        inputs = [x.detach().requires_grad_() for x in (q, k, v)]
        out = call(*inputs, scale=scale)
        return (out.detach(), *torch.autograd.grad(out, inputs, dout))

    def test_full_and_partial_tiles_reuse_native_programs_in_both_directions(self):
        # Both lengths are symbolic in the same native program. Reusing a full
        # kernel for either tail can access rows outside its allocation.
        cases = [
            ((4096, 4096), 0.125),
            ((4095, 4096), -0.125),
            ((4096, 4097), 0.25),
            ((4096, 4096), -0.125),
            ((4096, 4096), 0.0),
        ]
        tensors = [(self.inputs(*shape), scale) for shape, scale in cases]
        with patch.object(h100_image, "eligible", return_value=False):
            control = [self.run_attention(*case) for case in tensors]
        for indices in ((0, 1, 2, 3, 4), (1, 2, 3, 4, 0)):
            self.reset()
            with patch.object(h100_image, "complete_tiles", wraps=h100_image.complete_tiles) as select:
                for i in indices:
                    actual = self.run_attention(*tensors[i])
                    for got, expected in zip(actual, control[i]):
                        torch.testing.assert_close(got, expected, atol=0, rtol=0)
                self.assertCountEqual([call.args[1] for call in select.call_args_list], ["forward", "backward"])
                self.assertEqual(self.extension.cache_size(), 2)

    def test_sharp_signed_scale_preserves_rounded_key_cancellation(self):
        from tests.test_key_precision import key_cancellation

        (q, k, v), dout = key_cancellation(64, torch.bfloat16, "cuda", heads=24, square=True)
        for sign in (1, -1):
            with self.subTest(sign=sign):
                scale = sign * 0.125
                tensors = (q * sign, k, v, dout)
                self.reset()
                with patch.object(h100_image, "eligible", return_value=False):
                    control = self.run_attention(tensors, scale)
                self.reset()
                actual = self.run_attention(tensors, scale)
                for got, expected in zip(actual, control, strict=True):
                    torch.testing.assert_close(got, expected, atol=0, rtol=0)

                # The fixture repeats identical heads. Check the declared operand
                # rounding separately from compatibility with the old schedule.
                reference = rounded_reference(
                    [x[:, :1] for x in tensors[:3]], dout[:, :1], output=actual[0][:, :1], scale=scale
                )
                for got, expected in zip(actual, reference, strict=True):
                    error = metrics(got[:, :1], expected)
                    self.assertTrue(error["finite"])
                    if error["reference_norm"]:
                        self.assertLess(error["relative_error"], 0.01)
                    else:
                        self.assertEqual(error["max_absolute_error"], 0)

    def test_compiled_and_graph_replay_read_changed_operands(self):
        data = self.inputs(4096, 4096)
        compiled = torch.compile(scaled_dot_product_attention, backend="aot_eager", fullgraph=True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            expected = self.run_attention(data, 0.125)
            for got, want in zip(self.run_attention(data, 0.125, compiled), expected):
                torch.testing.assert_close(got, want, atol=0, rtol=0)
            for _ in range(3):
                self.run_attention(data, 0.125)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = self.run_attention(data, 0.125)
        with torch.cuda.stream(stream):
            for tensor in data:
                tensor.normal_()
            for value in actual:
                value.fill_(torch.nan)
            graph.replay()
            expected = self.run_attention(data, 0.125)
            for got, want in zip(actual, expected):
                torch.testing.assert_close(got, want, atol=0, rtol=0)
        stream.synchronize()

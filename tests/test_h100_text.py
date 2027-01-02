"""Scheduling and mask ownership for HDiT+ text attention."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from benchmarks.experiments.hopper.hdit_text import check, compact_inputs, operands, pack_flash, visibility
from benchmarks.reference import fp64_reference, rounded_reference
from kohakufa_cute import automatic_scaled_dot_product_attention, h100_text


class TextBenchmarkTests(unittest.TestCase):
    def test_two_stream_inputs(self):
        mixed = visibility(6, "mixed", "cpu")
        self.assertEqual(mixed.sum(1).tolist(), [1, 4, 152, 492, 650, 768])
        ragged = visibility(6, "ragged", "cpu")
        self.assertEqual(ragged.sum(1).tolist(), [2, 4, 152, 492, 650, 768])
        self.assertTrue(torch.equal(mixed[1:], ragged[1:]))
        inputs, dout, mask = operands(1, 6, 3, "split", "cpu")
        self.assertEqual(mask[0, 0, 0, :256].sum().item(), 80)
        self.assertEqual(mask[0, 0, 0, 256:].sum().item(), 412)
        self.assertEqual(inputs[1].stride(2), 64)
        self.assertEqual(inputs[2].stride(2), 6 * 64)
        self.assertEqual(dout.stride(2), 6 * 64)
        with self.assertRaises(ValueError):
            visibility(1, "unsupported", "cpu")

    def test_packed_control_preserves_key_value_order_and_layout(self):
        values, _, mask = operands(6, 6, 3, "mixed", "cpu")
        compact, keep = compact_inputs(values, mask)
        self.assertTrue(torch.equal(compact[0], values[0]))
        self.assertTrue(all(t.transpose(1, 2).is_contiguous() for t in compact))
        (q, k, v), offsets, unpack = pack_flash(compact, keep)
        self.assertIs(q, compact[0])
        self.assertEqual(offsets.dtype, torch.int32)
        self.assertEqual(offsets.diff().tolist(), [1, 4, 152, 492, 650, 768, 768, 765, 617, 277, 119, 1])
        for x, original, packed in zip(compact[1:], values[1:], (k, v), strict=True):
            self.assertTrue(torch.equal(x, unpack(packed)))
            self.assertTrue(torch.equal(original.transpose(1, 2)[mask[:, 0, 0]], packed[: offsets[6]]))

    def test_zero_reference_rejects_stale_gradients(self):
        inputs, dout, mask = operands(1, 6, 3, "empty", "cpu")
        result = tuple(torch.zeros_like(t) for t in (inputs[0], *inputs))
        self.assertEqual(check(inputs, dout, mask, result, result)["fp64"], [0] * 4)
        result[2][0, 0, 0, 0] = 1
        with self.assertRaisesRegex(AssertionError, "Hidden keys"):
            check(inputs, dout, mask, result, result)

    def test_singleton_does_not_hide_packed_control_errors(self):
        inputs, dout, mask = operands(1, 6, 3, "mixed", "cpu")
        v = inputs[2]
        out = v[:, :, :1].expand_as(inputs[0])
        dv = torch.zeros_like(v)
        dv[:, :, :1] = dout.float().sum(2, keepdim=True)
        result = out, torch.zeros_like(inputs[0]), torch.zeros_like(inputs[1]), dv
        check(inputs, dout, mask, result, result, packed=True)
        previous = tuple(t.clone() for t in result)
        previous[1][0, 0, 0, 0] = 1e-7
        with self.assertRaisesRegex(AssertionError, "zero_reference_absolute_norm"):
            check(inputs, dout, mask, previous, result, packed=True)


class TextContextTests(unittest.TestCase):
    def test_compaction_is_stable_with_holes_empty_and_full_prompts(self):
        context = torch.arange(3 * 7 * 5, dtype=torch.float32).reshape(3, 5, 7).transpose(1, 2).requires_grad_()
        saved = context.detach().clone()
        mask = torch.tensor([[0, 1, 1, 0, 0, 1, 0], [0] * 7, [1] * 7], dtype=torch.bool)
        compact, visible = h100_text.compact_text_context(context, mask)
        self.assertEqual(visible.shape, (3, 1, 1, 7))
        self.assertEqual(compact.shape, context.shape)
        active = visible[:, 0, 0, :]
        self.assertTrue(torch.equal(active, torch.arange(7)[None] < mask.sum(dim=1, keepdim=True)))
        self.assertTrue(torch.equal(compact[active], context[mask]))
        self.assertTrue(torch.equal(compact[~active], context[~mask]))
        self.assertTrue(torch.equal(context, saved))
        compact[active].sum().backward()
        self.assertTrue(torch.equal(context.grad, mask[..., None].expand_as(context).float()))

    def test_compaction_preserves_each_prompt_and_projection_gradients(self):
        torch.manual_seed(273)
        source = torch.randn(4, 12, 23, dtype=torch.float64, requires_grad=True)
        mask = torch.rand(4, 12) < 0.46
        mask[0] = False
        mask[2] = True
        query = torch.randn(4, 2, 9, 8, dtype=source.dtype, requires_grad=True)
        weights = torch.randn(2, 23, 16, dtype=source.dtype, requires_grad=True)
        dout = torch.randn_like(query)

        def attend(context, visibility):
            key, value = [(context @ w).reshape(4, 12, 2, 8).transpose(1, 2) for w in weights]
            result = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=visibility)
            return result, *torch.autograd.grad(result, (query, source, weights), dout)

        baseline = attend(source, mask[:, None, None, :])
        result = attend(*h100_text.compact_text_context(source, mask))
        for got, expected in zip(result, baseline, strict=True):
            torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-11)
        self.assertEqual(result[2][~mask].count_nonzero().item(), 0)

    def test_compaction_validates_mask_shape_dtype_and_device(self):
        context = torch.randn(3, 8, 5)
        with self.assertRaises(ValueError):
            h100_text.compact_text_context(context, torch.ones(1, 8, dtype=torch.bool))
        with self.assertRaises(TypeError):
            h100_text.compact_text_context(context, torch.ones(3, 8))
        with self.assertRaises(ValueError):
            h100_text.compact_text_context(context, torch.ones(3, 8, dtype=torch.bool, device="meta"))


class TextPolicyTests(unittest.TestCase):
    def setUp(self):
        self.gpu = SimpleNamespace(
            name="NVIDIA H100 80GB HBM3", major=9, minor=0, multi_processor_count=132, total_memory=85_000_000_000
        )
        self.enterContext(patch.object(torch.cuda, "get_device_properties", return_value=self.gpu))

    def selected(
        self,
        mode="backward",
        *,
        batch=32,
        heads=24,
        width=64,
        kv=None,
        dtype=torch.bfloat16,
        mask=torch.bool,
        stride=(-1, 0, 0, 1),
        partial=False,
        **changes,
    ):
        layouts = [(dtype, (batch, heads, -1, width), (-8, -8, -8, 1), 16)] * 14
        layouts[1] = layouts[2] = (dtype, (batch, kv or heads, -1, width), (-8, -8, -8, 1), 16)
        layouts[3] = (mask, (batch, heads, -1, -1), stride, 16)
        if partial:
            layouts[10] = (torch.float32, *layouts[10][1:])
        arguments = dict(
            device=0,
            mode=mode,
            causal=False,
            layouts=layouts,
            configuration=(64, 64, 4, True, mode == "backward", True, True),
            kv_configuration=(64, 64, 4, True, True, True, True),
            vector=8,
            base_vector=8,
        )
        return h100_text.eligible(**(arguments | changes))

    def test_key_mask_only(self):
        for mode in ("forward", "backward"):
            for batch in (1, 4, 8, 16, 32):
                for heads in (6, 24):
                    self.assertTrue(self.selected(mode, batch=batch, heads=heads))
            for changes in (
                dict(mask=torch.int32),
                dict(stride=(-1, 0, -1, 1)),
                dict(stride=(-1, -1, 0, 1)),
                dict(stride=(-1, 0, 0, 0)),
                dict(stride=(-1, 0, 0, -1)),
                dict(width=128),
                dict(kv=2),
                dict(batch=3),
                dict(heads=8),
                dict(causal=True),
                dict(vector=4),
                dict(base_vector=4),
                dict(dtype=torch.float16),
                dict(configuration=()),
                dict(kv_configuration=()),
            ):
                with self.subTest(mode=mode, changes=changes):
                    self.assertFalse(self.selected(mode, **changes))
        self.assertFalse(self.selected(partial=True))

    def test_device(self):
        for key, value in (
            ("name", "NVIDIA H100 PCIe"),
            ("major", 10),
            ("minor", 1),
            ("multi_processor_count", 66),
            ("total_memory", 40_000_000_000),
        ):
            with patch.object(self.gpu, key, value):
                self.assertFalse(self.selected())

    def test_fallback_preserves_mask_checks(self):
        original = SimpleNamespace(
            query=SimpleNamespace(key_padding=False), keyvalue=SimpleNamespace(masked=True, key_padding=False)
        )
        tuned = h100_text.text_tiles(original, "backward")
        self.assertTrue(original.keyvalue.masked)
        self.assertFalse(original.query.key_padding)
        self.assertTrue(tuned.query.key_padding)
        self.assertFalse(tuned.keyvalue.masked)
        self.assertTrue(tuned.keyvalue.key_padding)


def full_h100():
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3"
        and torch.cuda.get_device_properties(0).multi_processor_count == 132
    )


@unittest.skipUnless(full_h100(), "requires an H100 SXM")
class TextAttentionTests(unittest.TestCase):
    def setUp(self):
        from kohakufa_cute import kernels, native

        torch.manual_seed(432)
        self.kernels = kernels
        self.host = native.extension()
        self.clear()
        self.addCleanup(self.clear)

    def clear(self):
        self.host.clear_cache()
        self.kernels._compile_kernel.cache_clear()

    @staticmethod
    def operands(n, heads=24, slots=768, batch=1):
        def projected(length):
            return torch.randn(batch, length, heads, 64, device="cuda", dtype=torch.bfloat16).transpose(1, 2)

        i = torch.arange(slots, device="cuda")
        mask = ((i < 80) | ((i >= 256) & (i < 668))).repeat(batch, 1)
        return projected(n), projected(slots), projected(slots), projected(n), mask[:, None, None, :]

    @staticmethod
    def attention(operands, scale):
        q, k, v, dout, mask = operands
        inputs = [x.detach().requires_grad_() for x in (q, k, v)]
        output = automatic_scaled_dot_product_attention(*inputs, attn_mask=mask, scale=scale)
        return output.detach(), *torch.autograd.grad(output, inputs, dout)

    def exact(self, left, right):
        for name, a, b in zip(("O", "dQ", "dK", "dV"), left, right, strict=True):
            self.assertTrue(torch.equal(a, b), name)

    def reference(self, batch, got, scale):
        q, k, v, dout, mask = batch
        for function, options in ((fp64_reference, {}), (rounded_reference, dict(output=got[0]))):
            expected = function((q, k, v), dout, mask, scale=scale, **options)
            for name, a, b in zip(("O", "dQ", "dK", "dV"), got, expected, strict=True):
                error = (a.double() - b).norm(dim=(-2, -1))
                self.assertTrue(
                    torch.all(error <= 0.01 * b.norm(dim=(-2, -1))), (function.__name__, name, error.max().item())
                )
        for grad in got[2:]:
            self.assertEqual(torch.count_nonzero(grad.masked_select(~mask.transpose(-1, -2))).item(), 0)

    def test_dynamic_lengths_signed_scales_and_tails(self):
        pairs = [(191, 768), (192, 768), (193, 768), (256, 767), (257, 769), (4224, 768), (4225, 768)]
        batches = [self.operands(n, slots=s) for n, s in pairs]
        scales = (0.125, 0.0, -0.125, 0.125, 0.125, 0.125, 0.125)
        with patch.object(h100_text, "eligible", return_value=False):
            previous = [self.attention(b, s) for b, s in zip(batches, scales, strict=True)]
        self.clear()
        with patch.object(self.kernels.cute, "compile", wraps=self.kernels.cute.compile) as compile_program:
            for i, (b, s, expected) in enumerate(zip(batches, scales, previous, strict=True)):
                result = self.attention(b, s)
                self.exact(result, expected)
                if i in (1, 2):
                    self.reference(b, result, s)
        self.assertEqual([type(c.args[0]).__name__ for c in compile_program.call_args_list], ["TextTiles", "TextTiles"])

    def test_single_key_and_extreme_hidden_scores(self):
        # A broadcast key mask reuses one classification across images. Put a
        # score well beyond the exp2 overflow point in every hidden column.
        q, k, v, dout, _ = self.operands(769, heads=6, batch=4)
        q[..., 0] = 128
        key = 517
        mask = torch.zeros(1, 1, 1, 768, dtype=torch.bool, device=q.device)
        mask[..., key] = True
        for scale in (0.125, -0.125, 0.0):
            k[..., 0] = 128 if scale >= 0 else -128
            k[:, :, key, 0] = 0
            out, dq, dk, dv = self.attention((q, k, v, dout, mask), scale)
            self.assertTrue(torch.equal(out, v[:, :, key : key + 1].expand_as(q)))
            self.assertEqual(dq.count_nonzero().item(), 0)
            self.assertEqual(dk.count_nonzero().item(), 0)
            self.assertEqual(dv.masked_select(~mask.transpose(-1, -2)).count_nonzero().item(), 0)
            ref = dout.double().sum(dim=2)
            residual = (dv[:, :, key].double() - ref).norm(dim=-1)
            self.assertTrue(torch.all(residual <= 0.01 * ref.norm(dim=-1)))

    def test_hidden_owners_and_replay(self):
        values = self.operands(771, heads=6, batch=4)
        mask = values[-1]
        mask[0].zero_()
        mask[1].fill_(True)
        mask[2, ..., ::3] = True
        mask[3, ..., 64:320] = False
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            warm = self.attention(values, 0.125)
            self.reference(values, warm, 0.125)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                got = self.attention(values, 0.125)
            for i in range(3):
                mask.copy_(mask.roll(1, 0).roll(37, -1))
                values[0].normal_()
                for t in got:
                    t.fill_(float("nan"))
                graph.replay()
                self.exact(got, self.attention(values, 0.125))
                self.assertEqual(torch.count_nonzero(got[0][i + 1]).item(), 0)
                self.assertEqual(torch.count_nonzero(got[1][i + 1]).item(), 0)
                self.reference(values, got, 0.125)
        torch.cuda.current_stream().wait_stream(stream)

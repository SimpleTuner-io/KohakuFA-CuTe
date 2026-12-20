"""Qwen4's grouped causal visibility and packed CuTe attention."""

import unittest
from unittest.mock import patch

import torch

from kohakufa_cute import _ops, attention, indexed_attention


def _case(queries, keys, *, device, batch=2, group_size=4, topk=9):
    # The second row includes padding between valid keys. Query positions
    # correspond to the last tile of the prefix.
    valid = torch.ones(batch, keys + 7, dtype=torch.bool, device=device)
    valid[1:, ::7] = False
    prefix = valid.long().cumsum(1)
    positions = torch.searchsorted(prefix, torch.arange(1, keys + 8, device=device).repeat(batch, 1), out_int32=True)
    counts = prefix.masked_fill(~valid, 0)[:, keys - queries : keys]
    counts[:, 0] = 0
    full = counts[..., None] // group_size
    scores = torch.rand(batch, queries, -(-keys // group_size), device=device)
    scores.masked_fill_(torch.arange(scores.shape[-1], device=device) >= full, -torch.inf)
    values, groups = scores.topk(min(topk, scores.shape[-1]))
    groups.masked_fill_(~values.isfinite(), -1)

    # Independent dense reference using each physical key's group ID.
    ranks = prefix[:, None, :keys] - 1
    chosen = torch.zeros(batch, queries, scores.shape[-1] + 1, device=device, dtype=torch.bool)
    chosen.scatter_(2, groups + 1, True)
    mask = chosen.gather(2, (ranks // group_size + 1).expand(-1, queries, -1))
    mask |= ranks // group_size == full
    mask &= valid[:, None, :keys] & (ranks < counts[..., None])
    return (groups, counts, positions), mask[:, None]


class IndexedApiTests(unittest.TestCase):
    def test_reject_invalid_metadata_before_cuda(self):
        q = torch.randn(2, 4, 3, 64)
        k = torch.randn(2, 1, 9, 64)
        (g, c, p), _ = _case(3, 9, device="cpu")
        with self.assertRaisesRegex(ValueError, "CUDA"):
            indexed_attention(q, k, k, g, c, p)
        with patch("kohakufa_cute.api._validate"):
            for args in ((g.float(), c, p), (g, c[:, 1:], p), (g[0], c, p), (g, c, p[:, :8])):
                with self.assertRaises(ValueError):
                    indexed_attention(q, k, k, *args)
            for options in (dict(group_size=0), dict(group_size=3), dict(scale=float("nan"))):
                with self.assertRaises(ValueError):
                    indexed_attention(q, k, k, g, c, p, **options)

    def test_fake_layout_shares_words_across_heads(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode(), patch("kohakufa_cute.api._validate"):
            q = torch.empty(1, 16, 512, 256, dtype=torch.bfloat16)
            k = torch.empty(1, 2, 32769, 256, dtype=q.dtype)
            groups = torch.empty(1, 512, 512, dtype=torch.long)
            counts = torch.empty(1, 512, dtype=torch.long)
            positions = torch.empty(1, 65536, dtype=torch.int32)
            with patch.object(_ops, "forward", wraps=_ops.forward) as launch:
                out = indexed_attention(q, k, k, groups, counts, positions)
            packed = launch.call_args.args[3]
            self.assertEqual(out.shape, q.shape)
            self.assertEqual(packed.shape, (1, 16, 512, 1025))
            self.assertEqual(packed.stride(1), 0)
            self.assertEqual(packed.dtype, torch.int32)


@unittest.skipUnless(torch.cuda.is_available(), "Requires CuTe CUDA")
class IndexedCudaTests(unittest.TestCase):
    def test_pack_positions_padding_word_boundaries_duplicates_and_empty(self):
        for size in (1, 2, 4, 8):
            for length in (1, 31, 32, 33, 64, 65, 513, 2177):
                with self.subTest(size=size, length=length):
                    args, expected = _case(min(9, length), length, device="cuda", group_size=size, topk=512)
                    groups, counts, positions = args
                    groups = torch.cat((groups, groups[..., :1]), -1).int()
                    packed = _ops.pack_groups(groups, counts, positions.long(), size, length)
                    actual = (packed[..., None] >> torch.arange(32, device="cuda", dtype=torch.int32)) & 1
                    torch.testing.assert_close(actual.flatten(-2)[..., :length].bool(), expected)
                    self.assertFalse(actual.flatten(-2)[..., length:].any().item())

    def test_gqa_forward_and_gradients(self):
        from benchmarks.reference import fp64_reference, rounded_reference

        torch.manual_seed(224)
        for batch, dtype, scale in (
            (1, torch.bfloat16, None),
            (2, torch.bfloat16, None),
            (2, torch.float16, -0.125),
            (2, torch.float16, 0.0),
        ):
            with self.subTest(batch=batch, dtype=dtype, scale=scale):
                args, mask = _case(67, 579, device="cuda", batch=batch)
                inputs = [
                    torch.randn(batch, seq, heads, 256, dtype=dtype, device="cuda").transpose(1, 2).requires_grad_()
                    for seq, heads in ((67, 16), (579, 2), (579, 2))
                ]
                output = indexed_attention(*inputs, *args, scale=scale)
                dout = torch.randn_like(output)
                result = (output, *torch.autograd.grad(output, inputs, dout))
                regular = attention(*inputs, mask=mask, scale=scale)
                for got, want in zip(result, (regular, *torch.autograd.grad(regular, inputs, dout)), strict=True):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)
                self.assertFalse(output[:, :, 0].any().item())
                for reference in (
                    fp64_reference(inputs, dout, mask, scale=scale),
                    rounded_reference(inputs, dout, mask, scale=scale, output=output),
                ):
                    for got, want in zip(result, reference, strict=True):
                        error = (got.double() - want).norm(dim=(-1, -2))
                        allowed = want.norm(dim=(-1, -2)) * (0.01 if dtype == torch.bfloat16 else 0.005)
                        self.assertTrue((error <= allowed).all().item(), (error, allowed))

    def test_compiled_autograd_reuses_changed_group_selection(self):
        compiled = torch.compile(indexed_attention, fullgraph=True, dynamic=True)
        self.addCleanup(torch.compiler.reset)
        for length in (129, 137):
            args, mask = _case(29, length, device="cuda")
            inputs = [
                torch.randn(2, h, s, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
                for h, s in ((4, 29), (1, length), (1, length))
            ]
            output = compiled(*inputs, *args)
            dout = torch.randn_like(output)
            regular = attention(*inputs, mask=mask)
            got = (output, *torch.autograd.grad(output, inputs, dout))
            want = (regular, *torch.autograd.grad(regular, inputs, dout))
            for x, y in zip(got, want, strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_graph_replay_updates_visibility(self):
        args, mask = _case(65, 129, device="cuda")
        inputs = [
            torch.randn(2, heads, seq, 64, dtype=torch.float16, device="cuda", requires_grad=True)
            for heads, seq in ((4, 65), (1, 129), (1, 129))
        ]
        dout = torch.randn_like(inputs[0])

        def run():
            output = indexed_attention(*inputs, *args)
            return output, *torch.autograd.grad(output, inputs, dout)

        run()
        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = run()
        for seed in (33, 34):
            torch.manual_seed(seed)
            new_args, mask = _case(65, 129, device="cuda")
            for old, new in zip(args, new_args, strict=True):
                old.copy_(new)
            graph.replay()
            regular = attention(*inputs, mask=mask)
            for got, want in zip(result, (regular, *torch.autograd.grad(regular, inputs, dout)), strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)

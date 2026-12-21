import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from kohakufa_cute import qwen4_moe as moe


def reference(x, ids, w, gate_up, down):
    ordered, perm = ids.flatten().sort()
    ends = torch.histc(ordered.int(), bins=256, min=0, max=255).cumsum(0, dtype=torch.int32)
    pre = F.grouped_mm(x[perm // 8].bfloat16(), gate_up.transpose(1, 2), offs=ends)
    gate, value = pre.chunk(2, dim=-1)
    rows = F.grouped_mm(F.silu(gate) * value, down.transpose(1, 2), offs=ends)
    rows = torch.empty_like(rows).index_copy_(0, perm, rows)
    return (rows.view(8192, 8, 2048) * w[..., None]).sum(1).to(x.dtype)


class Qwen4DispatchTests(unittest.TestCase):
    def test_cpu_rejected_without_loading_cuda(self):
        x = torch.zeros(1)
        with patch.object(moe, "_extension") as build:
            self.assertFalse(moe.supports_qwen4_moe(x, x, x, x, x))
            with self.assertRaisesRegex(ValueError, "Hopper"):
                moe.qwen4_moe(x, x, x, x, x)
            build.assert_not_called()

    def test_contract(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode(), torch.device("cuda"), patch.object(moe, "_hopper", return_value=True):
            x = torch.empty(8192, 2048)
            ids = torch.empty(8192, 8, dtype=torch.long)
            w = torch.empty(8192, 8, dtype=torch.bfloat16)
            gate = torch.empty(256, 1024, 2048, dtype=torch.bfloat16)
            down = torch.empty(256, 2048, 512, dtype=torch.bfloat16)
            args = [x, ids, w, gate, down]
            self.assertTrue(moe.supports_qwen4_moe(*args))
            result = moe.qwen4_moe(*args)
            self.assertEqual((result.shape, result.dtype), (x.shape, x.dtype))
            for index, bad in (
                (0, torch.empty(4096, 2048)),
                (1, torch.empty(8192, 4, dtype=torch.long)),
                (2, torch.empty(8192, 8)),
                (3, torch.empty_strided(gate.shape, (2097152, 1, 1024), dtype=gate.dtype)),
                (4, torch.empty_like(down, requires_grad=True)),
            ):
                with self.subTest(index=index):
                    other = args.copy()
                    other[index] = bad
                    self.assertFalse(moe.supports_qwen4_moe(*other))


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0), "Requires SM90")
class Qwen4HopperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(174)
        cls.gate = torch.randn(256, 1024, 2048, device="cuda", dtype=torch.bfloat16).mul_(0.02)
        cls.down = torch.randn(256, 2048, 512, device="cuda", dtype=torch.bfloat16).mul_(0.02)
        cls.weights = torch.rand(8192, 8, device="cuda", dtype=torch.bfloat16)
        cls.hidden = torch.randn(8192, 2048, device="cuda")
        cls.ids = torch.randint(256, (8192, 8), device="cuda")

    def test_replay_and_tails(self):
        ids = self.ids.clone()
        x = self.hidden.bfloat16()
        args = x, ids, self.weights, self.gate, self.down
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                moe.qwen4_moe(*args)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = moe.qwen4_moe(*args)
        for mode in ("random", "empty", "partial"):
            if mode == "empty":
                ids.copy_(torch.arange(8, device="cuda").expand_as(ids))
            elif mode == "partial":
                for col, n in enumerate((1, 63, 64, 65, 127, 128, 129, 257)):
                    ids[:n, col] += 8
            x.neg_()
            graph.replay()
            torch.testing.assert_close(out, reference(*args), atol=0, rtol=0)

    def test_gradients_and_fullgraph(self):
        x = self.hidden.detach().requires_grad_()
        weights = self.weights.detach().requires_grad_()
        grad = torch.randn_like(x)

        def run(fn):
            out = fn(x, self.ids, weights, self.gate, self.down)
            return (out.detach(), *torch.autograd.grad(out, (x, weights), grad))

        for compiled in (False, True):

            def prepare(fn):
                if compiled:
                    return torch.compile(fn, fullgraph=True, options={"emulate_precision_casts": True})
                return fn

            expected = run(prepare(reference))
            actual = run(prepare(moe.qwen4_moe))
            torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
            for result, target in zip(actual[1:], expected[1:]):
                # Compiler fusion can change the order of the reductions.
                self.assertLess(((result.float() - target.float()).norm() / target.float().norm()).item(), 0.001)

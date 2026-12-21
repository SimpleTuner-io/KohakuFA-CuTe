"""Run GPU tests with torchrun --standalone --nproc-per-node=4 -m unittest tests.test_context_parallel."""

import os
import unittest
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist

from benchmarks.reference import fp64_reference, rounded_reference
from kohakufa_cute import attention, context_parallel, indexed_attention
from tests.test_indexed_attention import _case


class ContextLayoutTests(unittest.TestCase):
    def test_global_causal_words(self):
        q = torch.empty(2, 4, 33, 64)
        for rank in range(4):
            offset = 33 * rank
            packed = context_parallel.causal_mask(q, 132, offset, None)
            visible = ((packed[..., None] >> torch.arange(32)) & 1).flatten(1).bool()
            expected = torch.arange(160) <= torch.arange(offset, offset + 33)[:, None]
            torch.testing.assert_close(visible, expected)
            mask = torch.rand(2, 1, 1, 132) > 0.4
            torch.testing.assert_close(context_parallel.causal_mask(q, 132, offset, mask), mask & expected[:, :132])

    @patch("kohakufa_cute.api._validate")
    def test_shard_contract_before_collectives(self, validate):
        group = Mock()
        group.size.return_value = 4
        q = torch.empty(1, 16, 33, 256)
        k = torch.empty(1, 2, 33, 256)
        args, _ = _case(33, 33, device="cpu", batch=1)
        with self.assertRaisesRegex(ValueError, "positions"):
            indexed_attention(q, k, k, *args, cp_group=group)
        with self.assertRaisesRegex(ValueError, "equal local"):
            attention(q[:, :, :-1], k, k, causal=True, cp_group=group)
        with self.assertRaisesRegex(ValueError, "center_keys"):
            attention(q, k, k, center_keys=True, cp_group=group)
        with self.assertRaisesRegex(ValueError, "scale"):
            attention(q, k, k, scale=float("inf"), cp_group=group)


@unittest.skipUnless(torch.cuda.is_available() and int(os.environ.get("WORLD_SIZE", "1")) > 1, "Requires torchrun and CUDA")
class ContextParallelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
        cls.addClassCleanup(dist.destroy_process_group)
        cls.group = dist.group.WORLD
        cls.rank, cls.size = cls.group.rank(), cls.group.size()

    def _run(self, fn, *, indexed=False, dtype=torch.bfloat16, scale=None, causal=False, masked=False, seed=27, tokens=67):
        torch.manual_seed(seed)
        length = tokens * self.size
        batch, heads, dim = (1, 16, 256) if indexed else (2, 4, 64)
        inputs = [torch.randn(batch, length, h, dim, dtype=dtype, device="cuda").transpose(1, 2) for h in (heads, 2, 2)]
        dout = torch.randn_like(inputs[0])
        shard = slice(tokens * self.rank, tokens * (self.rank + 1))
        local = [x[:, :, shard].detach().requires_grad_() for x in inputs]
        mask = None
        if indexed:
            (groups, counts, positions), mask = _case(length, length, device="cuda", batch=batch)
            output = fn(*local, groups[:, shard], counts[:, shard], positions, cp_group=self.group, scale=scale)
        else:
            if masked:
                mask = torch.rand(batch, 1, length, length, device="cuda") > 0.45
                mask[:, :, 0] = False
            rows = None if mask is None else mask[:, :, shard]
            output = fn(*local, mask=rows, causal=causal, cp_group=self.group, scale=scale)
        result = (output, *torch.autograd.grad(output, local, dout[:, :, shard]))
        global_result = []
        for tensor in result:
            parts = [torch.empty_like(tensor.contiguous()) for _ in range(self.size)]
            dist.all_gather(parts, tensor.contiguous(), group=self.group)
            global_result.append(torch.cat(parts, dim=2))
        if indexed or masked:
            self.assertFalse(global_result[0][:, :, 0].any().item())
        for reference in (
            fp64_reference(inputs, dout, mask, causal, scale),
            rounded_reference(inputs, dout, mask, causal, scale, output=global_result[0]),
        ):
            for name, actual, want in zip(("O", "dQ", "dK", "dV"), global_result, reference, strict=True):
                error = (actual.double() - want).norm(dim=(-1, -2))
                allowed = want.norm(dim=(-1, -2)) * (0.01 if dtype == torch.bfloat16 else 0.005)
                self.assertTrue((error <= allowed).all().item(), (name, error, allowed))

    def test_indexed_global_groups(self):
        self._run(indexed_attention, indexed=True)

    def test_value_partials_are_reduced_before_rounding(self):
        # Two local queries contribute 257 and -255 on different ranks.
        # BF16 would round 257 to 256 before cancellation.
        x = torch.zeros(1, 1, 2, 64, dtype=torch.bfloat16, device="cuda")
        v = x.clone().requires_grad_()
        dout = torch.zeros_like(x)
        if self.rank < 2:
            dout[:, :, 0] = 256 if self.rank == 0 else -256
            dout[:, :, 1] = 1
        out = attention(x, x, v, cp_group=self.group)
        (dv,) = torch.autograd.grad(out, v, dout)
        torch.testing.assert_close(dv, torch.full_like(v, 1 / self.size), rtol=0, atol=0)

    def test_dense(self):
        self._run(attention)
        self._run(attention, causal=True)
        self._run(attention, causal=True, masked=True, dtype=torch.float16, scale=-0.125)
        self._run(attention, masked=True, scale=0.0)

    def test_compiled_reuse(self):
        compiled = torch.compile(indexed_attention, fullgraph=True)
        self.addCleanup(torch.compiler.reset)
        for seed, tokens in ((33, 67), (34, 67), (35, 64)):
            self._run(compiled, indexed=True, seed=seed, tokens=tokens)

    def test_subgroup_graph_replay(self):
        if self.size % 2:
            self.skipTest("Two-rank subgroups require an even world size")
        group, _ = dist.new_subgroups(group_size=2)
        rank = group.rank()
        torch.manual_seed(51 + self.rank // 2)
        xs = [torch.randn(1, heads, 130, 64, device="cuda", dtype=torch.float16) for heads in (4, 2, 2)]
        dout = torch.randn_like(xs[0])
        shard = slice(rank * 65, (rank + 1) * 65)
        local = [x[:, :, shard].detach().requires_grad_() for x in xs]

        def run():
            output = attention(*local, causal=True, cp_group=group)
            return output, *torch.autograd.grad(output, local, dout[:, :, shard])

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        self.addCleanup(graph.reset)
        with torch.cuda.graph(graph, stream=stream):
            actual = run()
        for _ in range(2):
            with torch.no_grad():
                for x in (*xs, dout):
                    x.normal_()
            graph.replay()
            expected = fp64_reference(xs, dout, causal=True)
            for got, want in zip(actual, expected, strict=True):
                ref = want[:, :, shard]
                error = (got.double() - ref).norm(dim=(-1, -2))
                self.assertTrue((error <= 0.005 * ref.norm(dim=(-1, -2))).all().item())

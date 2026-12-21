"""Local queries, globally ordered K/V and FP32 gradient reduction."""

import torch

from . import _ops


def causal_mask(q, keys, offset, mask):
    rows = torch.arange(q.shape[2], device=q.device) + offset
    if mask is not None:
        return mask & (torch.arange(keys, device=q.device) <= rows[:, None])
    # Pack prefixes directly. A full word needs the 33rd bit before subtraction.
    starts = torch.arange((keys + 31) // 32, device=q.device) * 32
    bits = (rows[:, None] + 1 - starts).clamp(0, 32)
    return ((1 << bits) - 1).int()


@torch.library.custom_op("kohakufa_cute::context_backward", mutates_args=())
def _backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    maximum: torch.Tensor,
    logsum: torch.Tensor,
    dout: torch.Tensor,
    blocks: torch.Tensor,
    out: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from .native import extension

    return tuple(extension().context_backward(q, k, v, mask, maximum, logsum, dout, blocks, out, scale))


@_backward.register_fake
def _backward_fake(q, k, v, mask, maximum, logsum, dout, blocks, out, scale):
    batch, heads, keys, dim = k.shape
    return torch.empty_like(q), k.new_empty((keys, 2, batch, heads, dim), dtype=torch.float32)


def _exchange(x, splits, name):
    # Pair early and late causal rows. Applying this permutation twice restores
    # the original owner, including on a middle rank paired with itself.
    keep, send = x.chunk(2, dim=2)
    ops = torch.ops._c10d_functional
    received = ops.all_to_all_single(send.movedim(2, 0).contiguous(), splits, splits, name)
    return torch.cat((keep, ops.wait_tensor(received).movedim(0, 2)), dim=2)


class _ContextAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, scale, size, name, splits):
        ops = torch.ops._c10d_functional
        local = torch.stack((k.movedim(2, 0), v.movedim(2, 0)), dim=1)
        gathered = ops.all_gather_into_tensor(local, size, name)
        if splits:
            q = _exchange(q, splits, name)
            mask = _exchange(mask[:, :1], splits, name).expand_as(mask)
        gathered = ops.wait_tensor(gathered)
        k, v = gathered.movedim(0, 3).unbind(0)
        out, maximum, logsum, blocks = _ops.forward(q, k, v, mask, scale, False)
        ctx.save_for_backward(q, k, v, mask, maximum, logsum, blocks, out)
        ctx.scale, ctx.size, ctx.group_name = scale, size, name
        ctx.splits = splits
        return _exchange(out, splits, name) if splits else out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, mask, maximum, logsum, blocks, out = ctx.saved_tensors
        if ctx.splits:
            dout = _exchange(dout, ctx.splits, ctx.group_name)
        dq, partials = _backward(q, k, v, mask, maximum, logsum, dout, blocks, out, ctx.scale)
        ops = torch.ops._c10d_functional
        reduced = ops.reduce_scatter_tensor(partials, "sum", ctx.size, ctx.group_name)
        if ctx.splits:
            dq = _exchange(dq, ctx.splits, ctx.group_name)
        local = ops.wait_tensor(reduced)
        dk, dv = local.movedim(0, 3).unbind(0)
        return dq, (dk * ctx.scale).to(k.dtype), dv.to(v.dtype), None, None, None, None, None


def apply(q, k, v, mask, scale, group):
    splits = []
    if mask.dtype == torch.int32 and q.shape[2] > 1 and group.size() > 1:
        splits = [0] * group.size()
        splits[group.size() - 1 - group.rank()] = q.shape[2] // 2
    return _ContextAttention.apply(q, k, v, mask, scale, group.size(), group.group_name, splits)

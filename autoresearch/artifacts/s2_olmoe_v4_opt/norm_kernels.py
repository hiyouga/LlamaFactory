"""Full-width BF16 RMSNorm with FP32 statistics for OLMoE, including Q/K."""

import torch
import triton
import triton.language as tl

if __package__:
    from . import kernel_tuning
else:
    import kernel_tuning


@triton.jit
def _rotate(x, Cos, Sin, row, BACKWARD: tl.constexpr):
    # Both halves of a 128-wide head use the same 64 pairs of angles.
    i = row * 128 + tl.arange(0, 64)
    c = tl.load(Cos + i).to(tl.float32)
    s = tl.load(Sin + i).to(tl.float32)
    if BACKWARD:
        s = -s
    a, b = tl.split(tl.permute(tl.reshape(x, (16, 2, 64)), (0, 2, 1)))
    ac = (a * c[None, :]).to(tl.bfloat16).to(tl.float32)
    bc = (b * c[None, :]).to(tl.bfloat16).to(tl.float32)
    ax = (a * s[None, :]).to(tl.bfloat16).to(tl.float32)
    bx = (b * s[None, :]).to(tl.bfloat16).to(tl.float32)
    pair = tl.join((ac - bx).to(tl.bfloat16), (bc + ax).to(tl.bfloat16))
    return tl.reshape(tl.permute(pair, (0, 2, 1)), (2048,))


@triton.jit
def _norm_fwd(X, W, Y, Inv, EPS: tl.constexpr, H: tl.constexpr, Add=None, Residual=None,
              K=None, WK=None, Cos=None, Sin=None):
    row = tl.program_id(0)
    if K is not None:
        key = tl.program_id(1) == 1
        X = tl.where(key, K, X)
        W = tl.where(key, WK, W)
        plane = tl.program_id(1) * tl.num_programs(0)
        Inv = Inv + plane
        Y = Y + plane * H
    col = tl.arange(0, H)
    idx = row * H + col
    x = tl.load(X + idx).to(tl.float32)
    if Add is not None:
        x = (x + tl.load(Add + idx).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        tl.store(Residual + idx, x)
    w = tl.load(W + col).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / H + EPS)
    # The model rounds the normalized input *before* multiplying by W.
    z = (x * inv).to(tl.bfloat16).to(tl.float32)
    y = z * w
    if K is not None:
        y = _rotate(y.to(tl.bfloat16).to(tl.float32), Cos, Sin, row, False)
    tl.store(Y + idx, y)
    tl.store(Inv + row, inv)


@triton.jit
def _norm_bwd(DY, X, W, Inv, DX, DWRows, H: tl.constexpr, DSkip=None,
              DK=None, K=None, WK=None, Cos=None, Sin=None):
    row = tl.program_id(0)
    if K is not None:
        key = tl.program_id(1) == 1
        X = tl.where(key, K, X)
        W = tl.where(key, WK, W)
        DY = tl.where(key, DK, DY)
        plane = tl.program_id(1) * tl.num_programs(0)
        Inv = Inv + plane
        DX = DX + plane * H
        DWRows = DWRows + plane * H
    col = tl.arange(0, H)
    idx = row * H + col
    x = tl.load(X + idx).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    dy = tl.load(DY + idx).to(tl.float32)
    if K is not None:
        dy = _rotate(dy, Cos, Sin, row, True).to(tl.float32)
    inv = tl.load(Inv + row)
    z = (x * inv).to(tl.bfloat16).to(tl.float32)
    tl.store(DWRows + idx, z * dy)
    dz = (dy * w).to(tl.bfloat16).to(tl.float32)
    dinv = tl.sum(dz * x, 0)
    dvar = -0.5 * dinv * (inv * inv * inv)
    dx = dz * inv + (dvar / H) * (2. * x)
    if DSkip is not None:
        dx = dx.to(tl.bfloat16).to(tl.float32) + tl.load(DSkip + idx).to(tl.float32)
    tl.store(DX + idx, dx)


@triton.jit(do_not_specialize=["count"])
def _norm_dw(Rows, DW, count, H: tl.constexpr, WIDTH: tl.constexpr, LIMIT: tl.constexpr):
    col = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    row = tl.arange(0, LIMIT)
    x = tl.load(Rows + row[:, None] * H + col[None, :], row[:, None] < count, 0.)
    tl.store(DW + col, tl.sum(x.to(tl.float32), 0))


def _reduce_rows(rows):
    # ATen uses just 16 CTAs for many short packs. Split the output into
    # narrower stripes, preserving BF16 products and an FP32 reduction.
    count, h = rows.shape
    if count > 2048 or h != 2048:
        return rows.sum(0)
    limit = 1024 if count <= 1024 else 2048
    dw = rows.new_empty(h)

    def launch(width, warps):
        if width:
            _norm_dw[(h // width,)](rows, dw, count, h, width, limit, num_warps=warps)
        else:
            torch.sum(rows, 0, out=dw)

    kernel_tuning.run(('norm_dw', rows.device, limit), ((0, 0), (16, 8), (16, 4), (8, 4), (8, 8)),
                      launch, verify_output=dw)
    return dw


class RMSNorm(torch.autograd.Function):
    """Save just the original BF16 input and one reciprocal RMS per row."""

    @staticmethod
    def forward(ctx, x, weight, eps):
        width = x.size(-1)
        inv = torch.empty(x.numel() // width, dtype=torch.float32, device=x.device)
        out = torch.empty_like(x)
        _norm_fwd[(inv.numel(),)](x, weight, out, inv, eps, width, num_warps=4)
        ctx.save_for_backward(x, weight, inv)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, weight, inv = ctx.saved_tensors
        dx = torch.empty_like(x)
        rows = torch.empty_like(x).view(-1, x.size(-1))
        _norm_bwd[(inv.numel(),)](dy.contiguous(), x, weight, inv, dx, rows, x.size(-1),
                                  num_warps=4, enable_fp_fusion=False)
        return dx, _reduce_rows(rows), None


class ResidualRMSNorm(torch.autograd.Function):
    """Write the rounded residual and the next sublayer's input in one pass."""

    @staticmethod
    def forward(ctx, x, add, weight, eps):
        width = x.size(-1)
        inv = x.new_empty(x.numel() // width, dtype=torch.float32)
        residual, y = torch.empty_like(x), torch.empty_like(x)
        _norm_fwd[(inv.numel(),)](x, weight, y, inv, eps, width, add, residual, num_warps=4)
        ctx.save_for_backward(residual, weight, inv)
        return residual, y

    @staticmethod
    def backward(ctx, skip, dy):
        residual, weight, inv = ctx.saved_tensors
        dx = torch.empty_like(residual)
        rows = torch.empty_like(residual).view(-1, residual.size(-1))
        _norm_bwd[(inv.numel(),)](dy.contiguous(), residual, weight, inv, dx, rows,
                                  residual.size(-1), skip.contiguous(),
                                  num_warps=4, enable_fp_fusion=False)
        return dx, dx, _reduce_rows(rows), None


class QKNormRoPE(torch.autograd.Function):
    """Normalize Q and K over all heads, then rotate each head in registers."""

    @staticmethod
    def forward(ctx, q, k, wq, wk, cos, sin, eps):
        rows = q.size(1)
        inv = q.new_empty((2, rows), dtype=torch.float32)
        out = q.new_empty((2, *q.shape))
        _norm_fwd[(rows, 2)](q, wq, out, inv, eps, 2048, K=k, WK=wk, Cos=cos, Sin=sin,
                             num_warps=4)
        ctx.save_for_backward(q, k, wq, wk, inv, cos, sin)
        return out.unbind(0)

    @staticmethod
    def backward(ctx, dq, dk):
        q, k, wq, wk, inv, cos, sin = ctx.saved_tensors
        rows = q.size(1)
        dx = q.new_empty((2, *q.shape))
        dw = q.new_empty((2, rows, 2048))
        _norm_bwd[(rows, 2)](dq.contiguous(), q, wq, inv, dx, dw, 2048,
                             DK=dk.contiguous(), K=k, WK=wk, Cos=cos, Sin=sin,
                             num_warps=4, enable_fp_fusion=False)
        return dx[0], dx[1], _reduce_rows(dw[0]), _reduce_rows(dw[1]), None, None, None

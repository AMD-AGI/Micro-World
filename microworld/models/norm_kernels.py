# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Single-launch Triton kernels for the causal Wan transformer block (WAN_OPT=1).

* `rms_norm(x, w, eps)`: one row per program. Same rounding sequence as the TorchScript (NNC)
  RMSNorm (pow -> mean-reduce -> fused add+rsqrt -> fused mul*mul):
      sq   = dtype(x * x)                         (aten::pow, rounded to the input dtype)
      mean = dtype(sum_fp32(sq) * (1/N))          (aten::mean, fp32 accumulation)
      r    = dtype(rsqrt(fp32(mean) + eps))       (fused add+rsqrt, fp32 inside)
      out  = dtype(fp32(x) * fp32(r) * fp32(w))   (fused mul*mul, single rounding)
  For the row lengths used here the fp32 summation order also reproduces ATen's reduce on a
  64-wide wavefront (`_aten_reduce_order`); elsewhere only the summation order differs.

* Per-frame AdaLN: the block modulation E is [B, F, 6, C] fp32, one row per latent frame, and the
  kernels index it with token // frame_seqlen instead of materializing a per-token tensor:
  `modulate_frames`, `gated_residual_frames` and `ln_modulate_frames` (non-affine LayerNorm +
  modulate, optionally with the preceding residual add). They compute x*(1+scale)+shift and
  x+y*gate as fp32 FMAs (what NNC fuses them to) and round to the output dtype once.

* `qk_norm_rope_kv(...)`: self-attention inside the captured graph. One launch does norm_q +
  norm_k, the fp64 RoPE of the new q/k tokens (rope_kernels math), writes the roped k / copied v
  into the attention window tail, and writes the normed k and v into the KV cache at the
  device-side write indices.
"""
import torch
import triton
import triton.language as tl

from .triton_launch import launch

_SUPPORTED = (torch.bfloat16, torch.float16)


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------

@triton.jit
def _sq(p):
    xr = tl.load(p)
    x = xr.to(tl.float32)
    return (x * x).to(xr.dtype).to(tl.float32)


@triton.jit
def _aten_sumsq(XROW, N_IT: tl.constexpr, LANES: tl.constexpr):
    """sum(dtype(x*x)) over a contiguous row of N_IT*LANES*4 elements, accumulated in exactly
    the order of ATen's vectorized (vec 4) single-warp reduce: lane j keeps 4 accumulators
    over x[4*(j + LANES*it) + v], combines them ((a0+a1)+a2)+a3, then a shuffle-down tree
    (offset 1, 2, 4, ...). Matching the order keeps the bf16-rounded mean bit-identical."""
    lane = tl.arange(0, LANES)
    offs = (4 * lane)[:, None] + tl.arange(0, 4)[None, :]
    acc = _sq(XROW + offs)
    for it in tl.static_range(1, N_IT):
        acc += _sq(XROW + it * 4 * LANES + offs)
    # columns v = 2*i + j of [LANES, 4] -> a0..a3
    lo, hi = tl.split(tl.reshape(acc, [LANES, 2, 2]))   # lo: v in {0, 2}, hi: v in {1, 3}
    a0, a2 = tl.split(lo)
    a1, a3 = tl.split(hi)
    a = ((a0 + a1) + a2) + a3
    # LANES == 64 (enforced by _aten_reduce_order): 6 shuffle-down levels
    a = tl.sum(tl.reshape(a, [32, 2]), axis=1)
    a = tl.sum(tl.reshape(a, [16, 2]), axis=1)
    a = tl.sum(tl.reshape(a, [8, 2]), axis=1)
    a = tl.sum(tl.reshape(a, [4, 2]), axis=1)
    a = tl.sum(tl.reshape(a, [2, 2]), axis=1)
    return tl.sum(a, axis=0)


@triton.jit
def _rmsnorm_kernel(X, W, Y, N, sx, sy, eps, inv_n, BLOCK_N: tl.constexpr,
                    N_IT: tl.constexpr, LANES: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    m = offs < N
    xr = tl.load(X + row * sx + offs, mask=m, other=0.0)
    x = xr.to(tl.float32)
    if N_IT > 0:
        ss = _aten_sumsq(X + row * sx, N_IT, LANES)
    else:
        ss = tl.sum((x * x).to(xr.dtype).to(tl.float32), axis=0)
    mean = (ss * inv_n).to(xr.dtype).to(tl.float32)
    r = (1.0 / tl.sqrt_rn(mean + eps)).to(xr.dtype).to(tl.float32)
    w = tl.load(W + offs, mask=m, other=0.0).to(tl.float32)
    y = x * r * w
    tl.store(Y + row * sy + offs, y.to(Y.dtype.element_ty), mask=m)


def _last_pow2(n):
    return 1 << (int(n).bit_length() - 1)


def _aten_reduce_order(M, N):
    """(N_IT, LANES) such that _aten_sumsq reproduces ATen's mean-reduce order for M rows of N
    contiguous elements (ATen setReduceConfig, vectorized input, 512 max threads, 64-wide
    wavefront), or (0, 0) when the configuration is not the modelled single-warp one."""
    if N % 4 or N <= 512 or M < 1:
        return 0, 0
    dim0, dim1 = N // 4, M
    p0 = min(_last_pow2(dim0), 512)
    p1 = min(_last_pow2(dim1), 512)
    bw = min(p0, 64)
    bh = min(p1, 512 // bw)
    bw = min(p0, 512 // bh)
    vpt = -(-dim0 // bw)
    if bw != 64 or vpt >= bh * 16 or vpt >= 256 or dim0 % bw:
        return 0, 0
    return dim0 // bw, bw


def rms_norm_ok(x, weight):
    return (x.is_cuda and x.dtype in _SUPPORTED and weight.dtype == x.dtype
            and weight.dim() == 1 and weight.is_contiguous() and x.shape[-1] == weight.shape[0]
            and x.stride(-1) == 1 and x.shape[-1] <= 16384)


def rms_norm(x, weight, eps):
    N = x.shape[-1]
    x2 = x.reshape(-1, N) if not x.is_contiguous() else x.view(-1, N)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M = x2.shape[0]
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if M == 0:
        return out
    BLOCK_N = triton.next_power_of_2(N)
    n_it, lanes = _aten_reduce_order(M, N)
    launch(_rmsnorm_kernel, (M, 1), (x2, weight, out, N, x2.stride(0), N, float(eps), 1.0 / N),
           dict(BLOCK_N=BLOCK_N, N_IT=n_it, LANES=lanes), 4 if BLOCK_N <= 4096 else 8)
    return out


# ---------------------------------------------------------------------------
# Per-frame AdaLN
# ---------------------------------------------------------------------------

_FRAMES_BLOCK_C = 1024


@triton.jit
def _modulate_frames_kernel(x_ptr, e_ptr, out_ptr, L, C, NF, frame_seqlen, idx,
                            BLOCK_C: tl.constexpr):
    row = tl.program_id(0)            # flat token index over B*L
    pid_c = tl.program_id(1)
    b = row // L
    f = (row - b * L) // frame_seqlen
    ebase = ((b * NF + f) * 6 + idx).to(tl.int64) * C
    offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    m = offs < C
    xo = row.to(tl.int64) * C + offs
    x = tl.load(x_ptr + xo, mask=m).to(tl.float32)
    shift = tl.load(e_ptr + ebase + offs, mask=m)
    scale = tl.load(e_ptr + ebase + C + offs, mask=m)
    out = tl.fma(x, 1.0 + scale, shift)
    tl.store(out_ptr + xo, out.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _gated_residual_frames_kernel(x_ptr, y_ptr, e_ptr, out_ptr, L, C, NF, frame_seqlen, idx,
                                  BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = row // L
    f = (row - b * L) // frame_seqlen
    ebase = ((b * NF + f) * 6 + idx).to(tl.int64) * C
    offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    m = offs < C
    xo = row.to(tl.int64) * C + offs
    x = tl.load(x_ptr + xo, mask=m).to(tl.float32)
    y = tl.load(y_ptr + xo, mask=m).to(tl.float32)
    gate = tl.load(e_ptr + ebase + offs, mask=m)
    out = tl.fma(y, gate, x)
    tl.store(out_ptr + xo, out.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _ln_modulate_frames_kernel(X, Y, XO, E, OUT, L, C, NF, frame_seqlen, idx, eps, inv_n,
                               BLOCK_C: tl.constexpr, HAS_Y: tl.constexpr):
    row = tl.program_id(0)
    b = row // L
    f = (row - b * L) // frame_seqlen
    ebase = ((b * NF + f) * 6 + idx).to(tl.int64) * C
    offs = tl.arange(0, BLOCK_C)
    m = offs < C
    xo = row.to(tl.int64) * C + offs
    xr = tl.load(X + xo, mask=m, other=0.0)
    if HAS_Y:
        yr = tl.load(Y + xo, mask=m, other=0.0)
        xr = (xr.to(tl.float32) + yr.to(tl.float32)).to(XO.dtype.element_ty)
        tl.store(XO + xo, xr, mask=m)
    x = xr.to(tl.float32)
    mean = tl.sum(x, axis=0) * inv_n
    xc = tl.where(m, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) * inv_n
    rstd = 1.0 / tl.sqrt_rn(var + eps)
    ln = (xc * rstd).to(xr.dtype).to(tl.float32)
    shift = tl.load(E + ebase + offs, mask=m)
    scale = tl.load(E + ebase + C + offs, mask=m)
    out = tl.fma(ln, 1.0 + scale, shift)
    tl.store(OUT + xo, out.to(OUT.dtype.element_ty), mask=m)


def modulate_frames(x, e, idx, frame_seqlen, out_dtype):
    """(x * (1 + E[:, f, idx+1]) + E[:, f, idx]).to(out_dtype) with f = token // frame_seqlen.

    x: [B, L, C], e: [B, F, 6, C] fp32 with L == F * frame_seqlen.
    """
    B, L, C = x.shape
    x, e = x.contiguous(), e.contiguous()
    out = torch.empty((B, L, C), device=x.device, dtype=out_dtype)
    launch(_modulate_frames_kernel, (B * L, triton.cdiv(C, _FRAMES_BLOCK_C)),
           (x, e, out, L, C, e.shape[1], frame_seqlen, idx), dict(BLOCK_C=_FRAMES_BLOCK_C))
    return out


def gated_residual_frames(x, y, e, idx, frame_seqlen, out_dtype):
    """(x + y * E[:, f, idx]).to(out_dtype) with f = token // frame_seqlen."""
    B, L, C = x.shape
    x, y, e = x.contiguous(), y.contiguous(), e.contiguous()
    out = torch.empty((B, L, C), device=x.device, dtype=out_dtype)
    launch(_gated_residual_frames_kernel, (B * L, triton.cdiv(C, _FRAMES_BLOCK_C)),
           (x, y, e, out, L, C, e.shape[1], frame_seqlen, idx), dict(BLOCK_C=_FRAMES_BLOCK_C))
    return out


def ln_modulate_ok(x, e, norm):
    return (x.is_cuda and x.dim() == 3 and e.dtype == torch.float32
            and x.dtype in _SUPPORTED and isinstance(norm, torch.nn.LayerNorm)
            and norm.weight is None and norm.bias is None
            and tuple(norm.normalized_shape) == (x.shape[-1],) and x.shape[-1] <= 16384)


def ln_modulate_frames(x, e, idx, frame_seqlen, out_dtype, eps, y=None):
    """Returns modulate(LN(x')) with x' = x (+ y). If y is given returns (x', out)."""
    B, L, C = x.shape
    has_y = y is not None
    x, e = x.contiguous(), e.contiguous()
    out = torch.empty((B, L, C), device=x.device, dtype=out_dtype)
    if has_y:
        y = y.contiguous()
        xo = torch.empty((B, L, C), device=x.device, dtype=x.dtype)
    else:
        y, xo = x, x
    BLOCK_C = triton.next_power_of_2(C)
    launch(_ln_modulate_frames_kernel, (B * L, 1),
           (x, y, xo, e, out, L, C, e.shape[1], frame_seqlen, idx, float(eps), 1.0 / C),
           dict(BLOCK_C=BLOCK_C, HAS_Y=has_y), 4 if BLOCK_C <= 4096 else 8)
    return (xo, out) if has_y else out


# ---------------------------------------------------------------------------
# q/k norm + RoPE + KV-cache write (graph path)
# ---------------------------------------------------------------------------

@triton.jit
def _rms_r(xr, XROW, inv_n, eps, N_IT: tl.constexpr, LANES: tl.constexpr):
    if N_IT > 0:
        ss = _aten_sumsq(XROW, N_IT, LANES)
    else:
        x = xr.to(tl.float32)
        ss = tl.sum(tl.sum((x * x).to(xr.dtype).to(tl.float32), axis=1), axis=0)
    mean = (ss * inv_n).to(xr.dtype).to(tl.float32)
    return (1.0 / tl.sqrt_rn(mean + eps)).to(xr.dtype).to(tl.float32)


@triton.jit
def _qk_norm_rope_kv_kernel(
    Q, K, V, WQ, WK, COS, SIN, YQ, YK, YV, KC, VC, WIDX,
    row_off,
    sq_b, sq_t, sk_b, sk_t, sv_b, sv_t,
    syq_b, syq_t, syk_b, syk_t, syv_b, syv_t,
    skc_b, skc_t, svc_b, svc_t,
    eps, inv_n,
    H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr,
    N_IT: tl.constexpr, LANES: tl.constexpr, NSPLIT: tl.constexpr,
):
    t = tl.program_id(0)
    pid1 = tl.program_id(1)
    b = (pid1 // NSPLIT).to(tl.int64)
    hs = pid1 % NSPLIT
    t64 = t.to(tl.int64)
    h = hs * HP + tl.arange(0, HP)
    d = tl.arange(0, D)
    hm = (h < H)[:, None]
    off = h[:, None] * D + d[None, :]
    offp = h[:, None] * D + (d ^ 1)[None, :]
    trow = (row_off + t).to(tl.int64)
    cs = tl.load(COS + trow * D + d)[None, :]
    sn = tl.load(SIN + trow * D + d)[None, :]
    widx = tl.load(WIDX + t).to(tl.int64)

    # ---- q: norm + rope
    qb = Q + b * sq_b + t64 * sq_t
    xr = tl.load(qb + off, mask=hm, other=0.0)
    r = _rms_r(xr, qb, inv_n, eps, N_IT, LANES)
    w = tl.load(WQ + off, mask=hm, other=0.0).to(tl.float32)
    n = (xr.to(tl.float32) * r * w).to(xr.dtype)
    xp = tl.load(qb + offp, mask=hm, other=0.0).to(tl.float32)
    wp = tl.load(WQ + offp, mask=hm, other=0.0).to(tl.float32)
    npair = (xp * r * wp).to(xr.dtype)
    y = n.to(tl.float64) * cs + npair.to(tl.float64) * sn
    tl.store(YQ + b * syq_b + t64 * syq_t + off, y.to(tl.float32).to(YQ.dtype.element_ty), mask=hm)

    # ---- k: norm, store normed k to the cache, rope into the window tail
    kb = K + b * sk_b + t64 * sk_t
    xr = tl.load(kb + off, mask=hm, other=0.0)
    r = _rms_r(xr, kb, inv_n, eps, N_IT, LANES)
    w = tl.load(WK + off, mask=hm, other=0.0).to(tl.float32)
    n = (xr.to(tl.float32) * r * w).to(xr.dtype)
    tl.store(KC + b * skc_b + widx * skc_t + off, n.to(KC.dtype.element_ty), mask=hm)
    xp = tl.load(kb + offp, mask=hm, other=0.0).to(tl.float32)
    wp = tl.load(WK + offp, mask=hm, other=0.0).to(tl.float32)
    npair = (xp * r * wp).to(xr.dtype)
    y = n.to(tl.float64) * cs + npair.to(tl.float64) * sn
    tl.store(YK + b * syk_b + t64 * syk_t + off, y.to(tl.float32).to(YK.dtype.element_ty), mask=hm)

    # ---- v: copy into the cache and the window tail
    vv = tl.load(V + b * sv_b + t64 * sv_t + off, mask=hm, other=0.0)
    tl.store(VC + b * svc_b + widx * svc_t + off, vv, mask=hm)
    tl.store(YV + b * syv_b + t64 * syv_t + off, vv, mask=hm)


def _row_stride_ok(t, H, D):
    """[B, T, H*D]-like (3D) or [B, T, H, D] view with unit inner strides spanning H*D."""
    if t.dim() == 3:
        return t.stride(2) == 1
    return t.dim() == 4 and t.stride(3) == 1 and t.stride(2) == D


_QK_HEADS_PER_PROG = 4


def qk_norm_rope_kv(q_raw, k_raw, v_raw, wq, wk, eps, cos, sin, row_off,
                    roped_q, k_tail, v_tail, k_cache, v_cache, write_idx, H, D):
    """roped_q = rope(norm_q(q_raw)); k_tail = rope(norm_k(k_raw)); v_tail = v_raw;
    k_cache[:, write_idx] = norm_k(k_raw); v_cache[:, write_idx] = v_raw. One launch."""
    B, T = q_raw.shape[0], q_raw.shape[1]
    for t_ in (q_raw, k_raw, v_raw, roped_q, k_tail, v_tail, k_cache, v_cache):
        if not _row_stride_ok(t_, H, D):
            raise RuntimeError("qk_norm_rope_kv: unsupported layout")
    n_it, lanes = _aten_reduce_order(B * T, H * D)
    hp = 1
    while hp < _QK_HEADS_PER_PROG and H % (hp * 2) == 0:
        hp *= 2
    if H % hp:
        hp = triton.next_power_of_2(H)
    nsplit = triton.cdiv(H, hp)
    args = (q_raw, k_raw, v_raw, wq, wk, cos, sin, roped_q, k_tail, v_tail, k_cache, v_cache,
            write_idx, int(row_off),
            q_raw.stride(0), q_raw.stride(1), k_raw.stride(0), k_raw.stride(1),
            v_raw.stride(0), v_raw.stride(1),
            roped_q.stride(0), roped_q.stride(1), k_tail.stride(0), k_tail.stride(1),
            v_tail.stride(0), v_tail.stride(1),
            k_cache.stride(0), k_cache.stride(1), v_cache.stride(0), v_cache.stride(1),
            float(eps), 1.0 / (H * D))
    launch(_qk_norm_rope_kv_kernel, (T, B * nsplit), args,
           dict(H=H, HP=hp, D=D, N_IT=n_it, LANES=lanes, NSPLIT=nsplit))

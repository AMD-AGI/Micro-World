# Modifications Copyright(C)[2025] Advanced Micro Devices, Inc. All rights reserved.
"""Triton 3D (F, H, W) RoPE kernels for the causal Wan transformer (WAN_OPT=1).

The reference `causal_rope_apply` upcasts bf16 q/k to complex128, rebuilds the per-token freqs
with torch.cat on every call and multiplies with several elementwise kernels. Here:

* cos/sin tables are built once per (freqs, H, W) from the complex128 `freqs`, one row per token
  (row = frame * H * W + h * W + w), so `start_frame` becomes a row offset. They are expanded to
  the full head_dim with the sign folded into `sin`
  (cos_full[2i] = cos_full[2i+1] = cos_i, sin_signed[2i] = -sin_i, sin_signed[2i+1] = +sin_i),
  so out[d] = x[d] * cos_full[d] + x[d ^ 1] * sin_signed[d], i.e. the complex product.
* The math runs in fp64 like the reference and is rounded fp64 -> fp32 -> bf16 like c10's
  double -> BFloat16 conversion, so the output is bit-identical to the reference.
* `rope_fused` ropes up to two tensors (q and k) with the same positions and copies a third (v)
  in one launch; `rope_history_all_layers` does the window-history RoPE of every layer in one
  launch per window segment (see kv_window.py).
"""
import torch
import triton
import triton.language as tl

from .triton_launch import launch

_TABLES = {}
_OLD_TABLES = []


def _split_sizes(c):
    return [c - 2 * (c // 3), c // 3, c // 3]


def get_rope_tables(freqs, h, w, n_frames, device):
    """Return (cos_full, sin_signed) fp64 of shape [>= n_frames*h*w, 2*c] for row = f*h*w + y*w + x."""
    key = (freqs.data_ptr(), str(device), int(h), int(w))
    ent = _TABLES.get(key)
    if ent is not None and ent[0] >= n_frames:
        return ent[1], ent[2]
    cap = max(int(n_frames), 32)
    if ent is not None:
        cap = max(cap, 2 * ent[0])
    c = freqs.shape[1]
    f0, f1, f2 = freqs.split(_split_sizes(c), dim=1)
    cap = min(cap, f0.shape[0])
    assert cap >= n_frames, "rope table request exceeds freqs length"
    fr = torch.cat([
        f0[:cap].view(cap, 1, 1, -1).expand(cap, h, w, -1),
        f1[:h].view(1, h, 1, -1).expand(cap, h, w, -1),
        f2[:w].view(1, 1, w, -1).expand(cap, h, w, -1),
    ], dim=-1).reshape(cap * h * w, c).to(device)
    cos = fr.real.to(torch.float64)
    sin = fr.imag.to(torch.float64)
    cos_full = torch.stack([cos, cos], dim=-1).flatten(-2).contiguous()
    sin_signed = torch.stack([-sin, sin], dim=-1).flatten(-2).contiguous()
    if ent is not None:
        # Keep superseded tables alive: a captured graph may still reference them.
        _OLD_TABLES.append(ent)
    _TABLES[key] = (cap, cos_full, sin_signed)
    return cos_full, sin_signed


@triton.jit
def _rope_fused_kernel(
    X1, Y1, X2, Y2, V, VO, COS, SIN,
    row_off, n_tok, H,
    sx1_t, sx1_h, sy1_t, sy1_h,
    sx2_t, sx2_h, sy2_t, sy2_h,
    sv_t, sv_h, svo_t, svo_h,
    D: tl.constexpr, BLOCK_T: tl.constexpr, HEADS_PER_PROG: tl.constexpr,
    HAS_X2: tl.constexpr, HAS_V: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    d = tl.arange(0, D)
    dp = d ^ 1
    tmask = t < n_tok
    m2 = tmask[:, None]
    trow = (row_off + t).to(tl.int64)
    tab_off = trow[:, None] * D + d[None, :]
    cs = tl.load(COS + tab_off, mask=m2, other=0.0)
    sn = tl.load(SIN + tab_off, mask=m2, other=0.0)
    t64 = t.to(tl.int64)
    for hh in range(HEADS_PER_PROG):
        h = pid_h * HEADS_PER_PROG + hh
        hm = m2 & (h < H)
        xo = t64[:, None] * sx1_t + h * sx1_h
        x = tl.load(X1 + xo + d[None, :], mask=hm, other=0.0)
        xp = tl.load(X1 + xo + dp[None, :], mask=hm, other=0.0)
        y = x.to(tl.float64) * cs + xp.to(tl.float64) * sn
        yo = t64[:, None] * sy1_t + h * sy1_h + d[None, :]
        tl.store(Y1 + yo, y.to(tl.float32).to(Y1.dtype.element_ty), mask=hm)
        if HAS_X2:
            xo2 = t64[:, None] * sx2_t + h * sx2_h
            x2 = tl.load(X2 + xo2 + d[None, :], mask=hm, other=0.0)
            xp2 = tl.load(X2 + xo2 + dp[None, :], mask=hm, other=0.0)
            y2 = x2.to(tl.float64) * cs + xp2.to(tl.float64) * sn
            yo2 = t64[:, None] * sy2_t + h * sy2_h + d[None, :]
            tl.store(Y2 + yo2, y2.to(tl.float32).to(Y2.dtype.element_ty), mask=hm)
        if HAS_V:
            vv = tl.load(V + t64[:, None] * sv_t + h * sv_h + d[None, :], mask=hm, other=0.0)
            tl.store(VO + t64[:, None] * svo_t + h * svo_h + d[None, :], vv, mask=hm)


def _ts(x):
    # [T, H, D] view with unit stride on D
    assert x.dim() == 3 and x.stride(2) == 1
    return x.stride(0), x.stride(1)


def rope_fused(x1, y1, cos, sin, row_off, x2=None, y2=None, v=None, vo=None):
    """y1 = rope(x1) (and y2 = rope(x2)); vo = v (copy). All are [T, H, D] views (unit D-stride).

    Token t uses table row `row_off + t`. Single launch.
    """
    T, H, D = x1.shape
    if T == 0:
        return
    has_x2 = x2 is not None
    has_v = v is not None
    sx1, sy1 = _ts(x1), _ts(y1)
    sx2, sy2 = (_ts(x2), _ts(y2)) if has_x2 else ((0, 0), (0, 0))
    sv, svo = (_ts(v), _ts(vo)) if has_v else ((0, 0), (0, 0))
    BLOCK_T = 8
    HPP = 4 if H % 4 == 0 else 1
    args = (x1, y1, x2 if has_x2 else x1, y2 if has_x2 else y1,
            v if has_v else x1, vo if has_v else y1, cos, sin,
            int(row_off), T, H, *sx1, *sy1, *sx2, *sy2, *sv, *svo)
    launch(_rope_fused_kernel, (triton.cdiv(T, BLOCK_T), triton.cdiv(H, HPP)), args,
           dict(D=D, BLOCK_T=BLOCK_T, HEADS_PER_PROG=HPP, HAS_X2=has_x2, HAS_V=has_v))


def grid_fhw(grid_sizes):
    """Accept a [3] / [B, 3] tensor or a tuple/list of ints; return host ints (f, h, w)."""
    if isinstance(grid_sizes, torch.Tensor):
        g = grid_sizes if grid_sizes.dim() == 1 else grid_sizes[0]
        f, h, w = g.tolist()
        return int(f), int(h), int(w)
    g = grid_sizes
    if len(g) and isinstance(g[0], (tuple, list)):
        g = g[0]
    return int(g[0]), int(g[1]), int(g[2])


def causal_rope_apply_fused(x, grid_sizes, freqs, start_frame=0):
    """Drop-in for causal_rope_apply (same per-sample grid assumed for all batch entries)."""
    f, h, w = grid_fhw(grid_sizes)
    b, s, n, dd = x.shape
    seq_len = f * h * w
    assert seq_len <= s
    cos, sin = get_rope_tables(freqs, h, w, start_frame + f, x.device)
    out = torch.empty_like(x) if x.is_contiguous() else torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if seq_len < s:
        out[:, seq_len:] = x[:, seq_len:]
    for i in range(b):
        rope_fused(x[i, :seq_len], out[i, :seq_len], cos, sin, start_frame * h * w)
    return out


@triton.jit
def _rope_history_kernel(
    PTRS, COS, SIN,
    src_off, row_off, n_tok, H,
    s_t, s_h, d_t, d_h,
    D: tl.constexpr, BLOCK_T: tl.constexpr, HEADS_PER_PROG: tl.constexpr,
):
    # Same per-element math as _rope_fused_kernel; program_id(2) picks the layer, whose
    # (k, v, window_k, window_v) base pointers are row `layer` of the PTRS table.
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    lyr = tl.program_id(2)
    X1 = tl.load(PTRS + lyr * 4 + 0).to(tl.pointer_type(tl.bfloat16))
    V = tl.load(PTRS + lyr * 4 + 1).to(tl.pointer_type(tl.bfloat16))
    Y1 = tl.load(PTRS + lyr * 4 + 2).to(tl.pointer_type(tl.bfloat16))
    VO = tl.load(PTRS + lyr * 4 + 3).to(tl.pointer_type(tl.bfloat16))
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    d = tl.arange(0, D)
    tmask = t < n_tok
    m2 = tmask[:, None]
    trow = (row_off + t).to(tl.int64)
    tab_off = trow[:, None] * D + d[None, :]
    cs = tl.load(COS + tab_off, mask=m2, other=0.0)
    sn = tl.load(SIN + tab_off, mask=m2, other=0.0)
    ts = (src_off + t).to(tl.int64)
    td = (row_off + t).to(tl.int64)
    for hh in range(HEADS_PER_PROG):
        h = pid_h * HEADS_PER_PROG + hh
        hm = m2 & (h < H)
        xo = ts[:, None] * s_t + h * s_h
        x = tl.load(X1 + xo + d[None, :], mask=hm, other=0.0)
        # x[d ^ 1] via an in-register pair swap (no second gather load).
        xa, xb = tl.split(tl.reshape(x, (BLOCK_T, D // 2, 2)))
        xp = tl.reshape(tl.join(xb, xa), (BLOCK_T, D))
        y = x.to(tl.float64) * cs + xp.to(tl.float64) * sn
        yo = td[:, None] * d_t + h * d_h + d[None, :]
        tl.store(Y1 + yo, y.to(tl.float32).to(tl.bfloat16), mask=hm)
        vv = tl.load(V + xo + d[None, :], mask=hm, other=0.0)
        tl.store(VO + yo, vv, mask=hm)


def rope_history_all_layers(ptr_table, n_layers, cos, sin, src_off, dst_off, n_tok, H, D,
                            src_strides, dst_strides):
    """For every layer l (row l of ptr_table = k, v, window_k, window_v base pointers, bf16
    [T, H, D] with the given token / head strides):
        window_k[dst_off + t] = rope(k[src_off + t], table row dst_off + t)
        window_v[dst_off + t] = v[src_off + t]            for t in [0, n_tok). One launch."""
    BLOCK_T = 8
    HPP = 12 if H % 12 == 0 else (4 if H % 4 == 0 else 1)
    grid = (triton.cdiv(n_tok, BLOCK_T), triton.cdiv(H, HPP), n_layers)
    args = (ptr_table, cos, sin, int(src_off), int(dst_off), int(n_tok), H,
            *src_strides, *dst_strides)
    launch(_rope_history_kernel, grid, args, dict(D=D, BLOCK_T=BLOCK_T, HEADS_PER_PROG=HPP))

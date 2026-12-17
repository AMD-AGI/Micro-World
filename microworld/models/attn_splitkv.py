# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Split-KV wrapper around aiter's asm FMHA forward (fmha_v3_fwd) for under-filled shapes
(WAN_OPT=1 WAN_OPT_AMD=1).

The asm kernel uses a fixed 256-row q-tile and launches one workgroup per (q-tile, head, batch).
For the self-attention of this model (Lq=660, Lk=4620, 24 heads, batch 1) that is only
3*24 = 72 workgroups on a 256-CU MI350X, so most of the GPU idles. Here the key/value sequence is
cut into S contiguous chunks that are presented to the kernel as S batch entries (q is broadcast
with a zero batch stride; k/v are plain views), giving 72*S workgroups. Each chunk returns its
partial output together with its log-sum-exp, and a small Triton kernel merges them:
    out = sum_s exp(lse_s - max_s lse) * o_s / sum_s exp(lse_s - max_s lse)
Everything is static-shape, sync-free and allocation-through-the-caching-allocator, so it is
graph capturable.
"""
import torch
import triton
import triton.language as tl

from .triton_launch import launch

try:
    from aiter.ops.mha import fmha_v3_fwd as _fmha_v3_fwd
except Exception:  # pragma: no cover
    _fmha_v3_fwd = None

_Q_TILE = 256            # q rows per workgroup of the gfx950 asm fwd kernel
_MIN_KEYS_PER_SPLIT = 1024
_MAX_SPLITS = 8
# Fraction of the CUs the split grid may occupy. Measured end-to-end on MI350X at 660x4620x24h:
# S=2 (144 WGs) 97.0 ms/chunk, S=3 (216 WGs) 99.0, S=4 (288) 102.2, S=6 99.2, no split 101.7 --
# the asm kernel's per-WG rate drops sharply once most CUs are busy, so stay near ~60% fill.
_FILL_FRAC = 0.6
try:
    _NUM_CU = torch.cuda.get_device_properties(0).multi_processor_count
except Exception:  # pragma: no cover
    _NUM_CU = 256
_BLOCK_R = 16


@triton.jit
def _lse_combine_kernel(o_ptr, lse_ptr, out_ptr, LQ, H,
                        S: tl.constexpr, D: tl.constexpr, BLOCK_R: tl.constexpr):
    # o: [S, LQ, H, D] contiguous; lse: [S, H, LQ] fp32 contiguous; out: [LQ, H, D].
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)   # row = t * H + h
    R = LQ * H
    rmask = rows < R
    t = rows // H
    h = rows - t * H
    d = tl.arange(0, D)
    lse_off = h * LQ + t
    m = tl.full([BLOCK_R], float("-inf"), tl.float32)
    for s in tl.static_range(S):
        l = tl.load(lse_ptr + s * R + lse_off, mask=rmask, other=0.0)
        m = tl.maximum(m, l)
    acc = tl.zeros([BLOCK_R, D], tl.float32)
    den = tl.zeros([BLOCK_R], tl.float32)
    for s in tl.static_range(S):
        l = tl.load(lse_ptr + s * R + lse_off, mask=rmask, other=0.0)
        w = tl.exp(l - m)
        den += w
        o = tl.load(o_ptr + s * R * D + rows[:, None] * D + d[None, :],
                    mask=rmask[:, None], other=0.0)
        acc += o.to(tl.float32) * w[:, None]
    acc = acc / den[:, None]
    tl.store(out_ptr + rows[:, None] * D + d[None, :], acc.to(out_ptr.dtype.element_ty),
             mask=rmask[:, None])


def choose_splits(b, lq, lk, nheads):
    """Largest S (dividing lk, >= _MIN_KEYS_PER_SPLIT keys each) whose workgroup count stays
    within _FILL_FRAC of the CUs; 1 means "do not split"."""
    wgs = b * nheads * ((lq + _Q_TILE - 1) // _Q_TILE)
    best = 1
    for s in range(2, _MAX_SPLITS + 1):
        if lk % s or lk // s < _MIN_KEYS_PER_SPLIT:
            continue
        if wgs * s > _FILL_FRAC * _NUM_CU:
            break
        best = s
    return best


def can_use(q, k, v, causal, window_size, dropout_p):
    """Number of splits to use for this attention call (1 = not applicable)."""
    if _fmha_v3_fwd is None:
        return 1
    if q.dim() != 4 or q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return 1
    if causal or dropout_p != 0.0 or tuple(window_size) != (-1, -1):
        return 1
    b, lq, h, d = q.shape
    if k.shape != v.shape or k.shape[0] != b or k.shape[2] != h or d != 128 or v.shape[-1] != 128:
        return 1
    if lq <= 128 or b != 1:
        return 1
    return choose_splits(b, lq, k.shape[1], h)


def splitkv_attention(q, k, v, S, softmax_scale=None):
    """q: [1, Lq, H, 128], k/v: [1, Lk, H, 128] bf16 (non-causal, no window). Returns [1, Lq, H, 128]."""
    b, lq, h, d = q.shape
    lk = k.shape[1]
    if softmax_scale is None:
        softmax_scale = d ** (-0.5)
    q = q if q.stride(-1) == 1 else q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    qs = q.expand(S, lq, h, d)
    ks = k.view(S, lk // S, h, d)
    vs = v.view(S, lk // S, h, d)
    o, lse, _, _ = _fmha_v3_fwd(qs, ks, vs, 0.0, softmax_scale, False, -1, -1, True, False, 1,
                                None, None, None, None)
    if not o.is_contiguous():
        o = o.contiguous()
    lse = lse.contiguous()
    out = torch.empty((b, lq, h, d), device=q.device, dtype=q.dtype)
    launch(_lse_combine_kernel, (triton.cdiv(lq * h, _BLOCK_R),), (o, lse, out, lq, h),
           dict(S=S, D=d, BLOCK_R=_BLOCK_R))
    return out

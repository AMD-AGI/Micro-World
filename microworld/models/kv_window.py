# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Persistent attention-window buffers for KV-cache inference (WAN_OPT=1).

The reference path of CausalWanSelfAttention.forward rebuilds the attended window on every
forward: slice sink + local window out of the KV cache, RoPE them in complex128 and torch.cat
them. Here each layer keeps the window in two persistent buffers kv_cache["_wk"/"_wv"]
([B, cap, H, D]):

    rows [0, hist_len)        roped history: the window minus the new tokens
    rows [hist_len, win_len)  the new tokens (roped k / copied v)

Window row j gets RoPE row j (sink -> virtual frames [0, sink), local window -> the following
frames), the same relative positions as the reference, with bit-identical fp64 RoPE. The history
rows only depend on cache contents that are identical for all denoising forwards and the clean
forward of a chunk (same current_start / local_end), so they are written once per chunk (tracked
by kv_cache["_wkey"]) and only the new tokens are written per forward.

eager_window          per layer, eager forwards
prepare_graph_history all layers in one launch per window segment, outside the captured graph
graph_window          inside the graph: one kernel for norm_q/norm_k + RoPE + KV-cache write
"""
import torch

from . import norm_kernels, rope_kernels
from .wan_transformer3d import WanRMSNorm


def _history_key(current_start, local_end, segs, num_new_tokens, hw, cos, kv_cache):
    return (int(current_start), int(local_end), segs, num_new_tokens, hw, cos.data_ptr(),
            kv_cache["k"].data_ptr(), kv_cache["v"].data_ptr())


def _history_spans(segs, hist_len):
    """(cache_row, window_row, length) spans that make up the window history."""
    spans, dst = [], 0
    for s, e in segs:
        e_h = min(e, s + (hist_len - dst))
        if e_h > s:
            spans.append((s, dst, e_h - s))
            dst += e_h - s
    return spans


def eager_window(q, k, v, kv_cache, grid_sizes, freqs, current_start, local_end, sink_tokens,
                 max_attention_size, may_evict):
    """Same window as the reference path of CausalWanSelfAttention.forward, as
    (roped_q, window_k, window_v) in the persistent buffers, or None if the layout is unsupported.

    q, k, v: [B, Lq, H, D] new tokens (normed, not roped), already written to the cache rows
    ending at local_end. may_evict: the cache can be shifted in place (local attention).
    """
    b, num_new = q.shape[:2]
    gf, gh, gw = rope_kernels.grid_fhw(grid_sizes)
    hw = gh * gw
    kv_cache_size = kv_cache["k"].shape[1]
    window_start = max(0, local_end - max_attention_size)
    if sink_tokens > 0 and window_start > 0:
        local_start = max(sink_tokens, local_end - (max_attention_size - sink_tokens))
        segs = ((0, sink_tokens), (local_start, local_end))
    else:
        segs = ((window_start, local_end),)
    # History reuse is only safe when no eviction (in-place shift of the cache) can happen.
    cacheable = not may_evict or local_end < kv_cache_size
    cap = min(kv_cache_size, max_attention_size)
    win_len = sum(e - s for s, e in segs)
    last_len = segs[-1][1] - segs[-1][0]
    if gf * hw != num_new or win_len % hw or last_len % hw or last_len < num_new:
        return None
    hist_len = win_len - num_new

    wk = kv_cache.get("_wk")
    if wk is None or wk.shape[1] < win_len or wk.shape[0] != b:
        wk = torch.empty((b, max(win_len, cap)) + tuple(kv_cache["k"].shape[2:]),
                         dtype=v.dtype, device=v.device)
        kv_cache["_wk"] = wk
        kv_cache["_wv"] = torch.empty_like(wk)
        kv_cache["_wkey"] = None
    wv = kv_cache["_wv"]
    cos, sin = rope_kernels.get_rope_tables(freqs, gh, gw, win_len // hw, q.device)

    key = _history_key(current_start, local_end, segs, num_new, hw, cos, kv_cache) if cacheable else None
    if key is None or kv_cache.get("_wkey") != key:
        kv_cache["_wkey"] = None
        for src, dst, n in _history_spans(segs, hist_len):
            for i in range(b):
                rope_kernels.rope_fused(
                    kv_cache["k"][i, src:src + n], wk[i, dst:dst + n], cos, sin, dst,
                    v=kv_cache["v"][i, src:src + n], vo=wv[i, dst:dst + n])
        kv_cache["_wkey"] = key

    roped_q = torch.empty(q.shape, dtype=v.dtype, device=q.device)
    for i in range(b):
        rope_kernels.rope_fused(
            q[i], roped_q[i], cos, sin, hist_len,
            x2=k[i], y2=wk[i, hist_len:win_len], v=v[i], vo=wv[i, hist_len:win_len])
    return roped_q, wk[:, :win_len], wv[:, :win_len]


# ----------------------------------------------------------------------------- graph path

_PTR_TABLES = {}


def _ptr_table(kv_caches, i):
    """int64 device table of (k, v, window_k, window_v) base pointers of batch entry i, one row
    per layer; built once per set of cache buffers."""
    key = tuple((c["k"].data_ptr(), c["v"].data_ptr(), c["_wk"].data_ptr(), c["_wv"].data_ptr())
                for c in kv_caches) + (i,)
    tab = _PTR_TABLES.get(key)
    if tab is None:
        rows = []
        for c in kv_caches:
            rows += [c["k"][i].data_ptr(), c["v"][i].data_ptr(),
                     c["_wk"][i].data_ptr(), c["_wv"][i].data_ptr()]
        tab = torch.tensor(rows, dtype=torch.int64).to(kv_caches[0]["k"].device)
        _PTR_TABLES[key] = tab
    return tab


def _graph_attn_ok(attn):
    nq, nk = attn.norm_q, attn.norm_k
    return (isinstance(nq, WanRMSNorm) and isinstance(nk, WanRMSNorm) and nq.eps == nk.eps
            and nq.weight.dtype == torch.bfloat16 and nk.weight.dtype == torch.bfloat16)


def _graph_buffers_ok(kv_caches, win_len):
    """All layers: bf16 [B, T, H, D] caches and window buffers (allocated by eager_window during
    the warm-up chunks) with identical layouts, so one pointer table + strides serve every layer."""
    k0, wk0 = kv_caches[0]["k"], kv_caches[0].get("_wk")
    if wk0 is None or not k0.is_cuda or k0.dim() != 4 or wk0.shape[0] != k0.shape[0]:
        return False
    d = k0.shape[3]
    if k0.stride(3) != 1 or wk0.stride(3) != 1 or d < 2 or d & (d - 1) or wk0.shape[1] < win_len:
        return False
    for c in kv_caches:
        for t, ref in ((c["k"], k0), (c["v"], k0), (c.get("_wk"), wk0), (c.get("_wv"), wk0)):
            if (t is None or t.dtype != torch.bfloat16 or t.shape != ref.shape
                    or t.stride() != ref.stride()):
                return False
    return True


def prepare_graph_history(blocks, kv_caches, freqs, gh, gw, sink_tokens, local_start, local_end,
                          num_new_tokens, current_start):
    """Eager, outside the graph: write every layer's window history (sink + local window minus
    the new tokens) into its window buffers unless already done for this chunk, and record the
    window layout in kv_cache["_gwin"] for graph_window. Returns False if the graph path cannot
    be used for this layout (nothing is modified then)."""
    hw = gh * gw
    segs = ((0, sink_tokens), (local_start, local_end))
    win_len = sink_tokens + (local_end - local_start)
    if win_len % hw or num_new_tokens % hw or (local_end - local_start) < num_new_tokens:
        return False
    if not (all(_graph_attn_ok(blk.self_attn) for blk in blocks)
            and _graph_buffers_ok(kv_caches, win_len)):
        return False
    hist_len = win_len - num_new_tokens
    k0, wk0 = kv_caches[0]["k"], kv_caches[0]["_wk"]
    H, D = k0.shape[2], k0.shape[3]
    cos, sin = rope_kernels.get_rope_tables(freqs, gh, gw, win_len // hw, k0.device)
    keys = [_history_key(current_start, local_end, segs, num_new_tokens, hw, cos, c)
            for c in kv_caches]
    if any(c.get("_wkey") != key for c, key in zip(kv_caches, keys)):
        for c in kv_caches:
            c["_wkey"] = None
        for i in range(k0.shape[0]):
            tab = _ptr_table(kv_caches, i)
            for src, dst, n in _history_spans(segs, hist_len):
                rope_kernels.rope_history_all_layers(
                    tab, len(kv_caches), cos, sin, src, dst, n, H, D,
                    k0.stride()[1:3], wk0.stride()[1:3])
        for c, key in zip(kv_caches, keys):
            c["_wkey"] = key
    for c in kv_caches:
        c["_gwin"] = (hist_len, win_len, cos, sin)
    return True


def graph_window(attn, q_raw, k_raw, v_raw, kv_cache, write_idx):
    """Graph-capturable (roped_q, window_k, window_v): one kernel applies norm_q / norm_k to the
    raw projections, ropes q and the new k, fills the window tail, and writes the normed k and v
    into the KV cache rows given by the device tensor write_idx."""
    hist_len, win_len, cos, sin = kv_cache["_gwin"]
    b, s = q_raw.shape[:2]
    n, d = attn.num_heads, attn.head_dim
    if hist_len + s != win_len or write_idx.numel() != s:
        raise RuntimeError("graph window: length mismatch")
    wk, wv = kv_cache["_wk"], kv_cache["_wv"]
    roped_q = torch.empty((b, s, n, d), dtype=v_raw.dtype, device=q_raw.device)
    norm_kernels.qk_norm_rope_kv(
        q_raw, k_raw, v_raw, attn.norm_q.weight, attn.norm_k.weight, attn.norm_q.eps,
        cos, sin, hist_len, roped_q, wk[:, hist_len:win_len], wv[:, hist_len:win_len],
        kv_cache["k"], kv_cache["v"], write_idx, n, d)
    return roped_q, wk[:, :win_len], wv[:, :win_len]

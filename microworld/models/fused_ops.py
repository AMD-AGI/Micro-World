# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Building blocks shared by the Wan transformer blocks. Without WAN_OPT every function here is
exactly the original inline expression; the optimized variants (see microworld/opt_config.py):

  modulate / gated_residual  AdaLN x*(1+scale)+shift / x+y*gate   TorchScript (NNC) fusion  WAN_OPT
  rms_norm                   WanRMSNorm                            one-launch Triton kernel  WAN_OPT
  fused_qkv / fused_kv       self-attn q/k/v, cross-attn k/v       one concatenated GEMM     WAN_OPT
  embed_context /            prompt embedding and per-layer        cached across denoising   WAN_OPT
    cross_attn_kv              cross-attn k/v                        steps and chunks
  linear / ffn / proj        nn.Linear GEMMs                       pinned hipBLASLt          WAN_OPT_AMD

Streaming inference runs small per-chunk tensors, so it is bound by kernel-launch and host
overhead rather than by compute: the fusions cut launches, the caches skip recomputation of
prompt-only work. All of them are bit-exact versus the original code except the pinned GEMMs.
"""
import itertools
from collections import OrderedDict

import torch

from .. import opt_config
from . import hipblaslt_gemm, norm_kernels


# ---------------------------------------------------------------------------
# AdaLN modulate / gated residual
# ---------------------------------------------------------------------------

def _modulate_eager(x, shift, scale):
    return x * (1 + scale) + shift


def _gated_residual_eager(x, y, gate):
    return x + y * gate


# TorchScript fuses each expression into one kernel instead of two. Its autograd backward is
# slower than eager, one more reason to leave WAN_OPT unset for training.
if opt_config.GENERIC:
    modulate = torch.jit.script(_modulate_eager)
    gated_residual = torch.jit.script(_gated_residual_eager)
else:
    modulate = _modulate_eager
    gated_residual = _gated_residual_eager


# ---------------------------------------------------------------------------
# RMSNorm (WanRMSNorm._norm(x) * weight): ~5 elementwise/reduce launches in eager PyTorch.
# ---------------------------------------------------------------------------

def rms_norm(x, weight, eps: float = 1e-5):
    """out = x * rsqrt(mean(x**2, dim=-1) + eps).to(x.dtype) * weight"""
    if opt_config.GENERIC and norm_kernels.rms_norm_ok(x, weight):
        return norm_kernels.rms_norm(x, weight, eps)
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype) * weight


# ---------------------------------------------------------------------------
# Projection GEMMs
# ---------------------------------------------------------------------------

if opt_config.AMD:
    linear, ffn, proj = hipblaslt_gemm.linear, hipblaslt_gemm.ffn, hipblaslt_gemm.proj
else:
    def linear(x, w, b, gelu=False):
        y = torch.nn.functional.linear(x, w, b)
        return torch.nn.functional.gelu(y, approximate="tanh") if gelu else y

    def ffn(seq, x):
        return seq(x)

    def proj(mod, x):
        return mod(x)


# ---------------------------------------------------------------------------
# QKV / KV projection fusion
#
# q/k/v (and cross-attention k/v) are nn.Linear(dim, dim) projections of the same input. The
# chunked GEMMs are tiny-M and launch-bound, so one F.linear over the concatenated [3*dim, dim]
# weight computes the same products with a third of the launches. LoRA is merged into the
# weights before inference; the concatenation is cached and invalidated when a weight tensor's
# identity or in-place version changes (e.g. load_state_dict or a LoRA re-merge).
# ---------------------------------------------------------------------------

_fused_linear_cache = {}  # cache_key -> (weight, bias_or_None, fingerprint)


def _fingerprint_equal(a, b):
    """Compare two weight fingerprints. Tensors are matched by *identity*: `==` on two distinct
    tensors would return an elementwise mask, and the cache keys embed id(module), which the
    allocator may hand out again to a different module once the first one is freed."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if isinstance(x, tuple) or isinstance(y, tuple):
            if not (isinstance(x, tuple) and isinstance(y, tuple) and _fingerprint_equal(x, y)):
                return False
        elif torch.is_tensor(x) or torch.is_tensor(y):
            if x is not y:
                return False
        elif x != y:
            return False
    return True


def get_fused_linear_weight(cache_key, linears):
    """Concatenate N nn.Linear layers sharing the same input into one
    [sum(out_features), in_features] weight (+ bias), cached per cache_key."""
    fingerprint = tuple((l.weight, l.weight._version) for l in linears)
    entry = _fused_linear_cache.get(cache_key)
    if entry is not None and _fingerprint_equal(entry[2], fingerprint):
        return entry[0], entry[1]
    w = torch.cat([l.weight for l in linears], dim=0)
    b = torch.cat([l.bias for l in linears], dim=0) if linears[0].bias is not None else None
    if not torch.is_grad_enabled():
        # Store the weights once: the layers become views of the concatenation.
        off = 0
        for l in linears:
            n = l.weight.shape[0]
            l.weight.data = w[off:off + n]
            if b is not None:
                l.bias.data = b[off:off + n]
            off += n
        fingerprint = tuple((l.weight, l.weight._version) for l in linears)
    _fused_linear_cache[cache_key] = (w, b, fingerprint)
    return w, b


def fused_qkv(attn_module, x):
    """(self.q(x), self.k(x), self.v(x)) as one GEMM; outputs are views of shape [..., dim]."""
    w, b = get_fused_linear_weight(
        ("qkv", id(attn_module)), [attn_module.q, attn_module.k, attn_module.v])
    dim = attn_module.dim
    out = linear(x, w, b)
    return out[..., :dim], out[..., dim:2 * dim], out[..., 2 * dim:]


def fused_kv(attn_module, context, k_attr="k", v_attr="v"):
    """(self.k(context), self.v(context)) (or the k_img / v_img pair) as one GEMM."""
    k_layer = getattr(attn_module, k_attr)
    v_layer = getattr(attn_module, v_attr)
    w, b = get_fused_linear_weight(("kv", id(attn_module), k_attr, v_attr), [k_layer, v_layer])
    dim = attn_module.dim
    out = torch.nn.functional.linear(context, w, b)
    return out[..., :dim], out[..., dim:]


# ---------------------------------------------------------------------------
# Prompt-context cache across denoising steps and chunks
#
# The prompt is encoded once before the chunk loop and the same `prompt_embeds` tensor is passed
# to every transformer forward. Everything that depends only on it is therefore recomputed
# identically on every call: the forward preamble (zero-pad to text_len -> cast ->
# text_embedding, 2 GEMMs + GELU) and, per cross-attention layer, context.to(dtype) -> k/v
# projection -> norm_k -> view. Memoizing both is bit-exact (same kernels, same inputs).
#
# Invalidation: the embedded context is keyed on the identity (data_ptr, shape, dtype, device,
# in-place version) of the raw `context` argument, and a strong reference keeps that address
# from being recycled, so a new prompt always misses. Only the tensor returned by
# embed_context() is tagged as cacheable, so derived tensors (e.g. the i2v concat with the CLIP
# context) are recomputed. Cached k/v also carry a fingerprint of the projection/norm weights.
# Cost: 30 layers x (k, v) x [1, text_len, dim] bf16 ~= 180 MB per distinct prompt.
# ---------------------------------------------------------------------------

_CTX_CACHE_MAX = 2      # distinct prompts kept (cond + uncond); a new prompt evicts the oldest
_CTX_CACHE_WARMUP = 1   # first computations of each k/v entry that are not cached (see below)

_ctx_embed_cache = OrderedDict()  # embed_key -> _CachedContext
_ctx_kv_cache = {}  # kv_key -> (k, v, weight_fingerprint)
_ctx_kv_warmup = {}  # kv_key -> computations still to discard before caching
_ctx_uid_counter = itertools.count(1)


class _CachedContext:
    __slots__ = ("uid", "raw_refs", "embedded")

    def __init__(self, uid, raw_refs, embedded):
        self.uid = uid
        self.raw_refs = raw_refs  # keeps the source tensors alive => data_ptr stays unique
        self.embedded = embedded


def _context_input_key(context):
    """Identity key of the raw `context` argument plus the tensors it is made of, or
    (None, None) for anything that is not a tensor / list of tensors (not cached)."""
    tensors = list(context) if isinstance(context, (list, tuple)) else [context]
    key = []
    for t in tensors:
        if not torch.is_tensor(t):
            return None, None
        key.append((t.data_ptr(), tuple(t.shape), t.dtype, str(t.device), t._version))
    return tuple(key), tensors


def _drop_kv_entries(uid):
    for d in (_ctx_kv_cache, _ctx_kv_warmup):
        for k in [k for k in d if k[0] == uid]:
            del d[k]


def clear_context_cache():
    """Drop every cached prompt context and its per-layer k/v. Safe to call at any time."""
    _ctx_embed_cache.clear()
    _ctx_kv_cache.clear()
    _ctx_kv_warmup.clear()


def embed_context(model, context):
    """WanModel.forward's prompt-embedding preamble: zero-pad each sequence to model.text_len,
    cast to the text_embedding dtype, apply model.text_embedding. With WAN_OPT=1 memoized on the
    identity of `context` and tagged so cross_attn_kv can cache per-layer k/v."""

    def _compute():
        c = torch.stack([
            torch.cat([u, u.new_zeros(model.text_len - u.size(0), u.size(1))])
            for u in context
        ])
        c = c.to(dtype=next(model.text_embedding.parameters()).dtype)
        return model.text_embedding(c)

    if not opt_config.GENERIC:
        return _compute()
    key, refs = _context_input_key(context)
    if key is None:
        return _compute()
    key = (id(model),) + key

    entry = _ctx_embed_cache.get(key)
    if entry is not None:
        _ctx_embed_cache.move_to_end(key)
        return entry.embedded

    out = _compute()
    entry = _CachedContext(next(_ctx_uid_counter), refs, out)
    out._wan_ctx_uid = entry.uid
    _ctx_embed_cache[key] = entry
    while len(_ctx_embed_cache) > _CTX_CACHE_MAX:
        _, evicted = _ctx_embed_cache.popitem(last=False)
        _drop_kv_entries(evicted.uid)
    return out


def _kv_weight_fingerprint(k_layer, v_layer, norm):
    w = getattr(norm, "weight", None)
    return (k_layer.weight, k_layer.weight._version,
            v_layer.weight, v_layer.weight._version,
            w, None if w is None else w._version)


def _cross_attn_kv_compute(attn_module, context, dtype, b, n, d, k_attr, v_attr, norm_attr):
    """The original inline cross-attention key/value path: cast the context, project it to k/v,
    RMSNorm the keys, and reshape both to [B, L, N, D]."""
    context_dt = context.to(dtype)
    if opt_config.GENERIC:
        k_raw, v_raw = fused_kv(attn_module, context_dt, k_attr, v_attr)
    else:
        k_raw = getattr(attn_module, k_attr)(context_dt)
        v_raw = getattr(attn_module, v_attr)(context_dt)
    k = getattr(attn_module, norm_attr)(k_raw).view(b, -1, n, d)
    v = v_raw.view(b, -1, n, d)
    return k, v


def cross_attn_kv(attn_module, context, dtype, b, n, d,
                  k_attr="k", v_attr="v", norm_attr="norm_k"):
    """Cross-attention k/v for `context`, served from the prompt cache when `context` came from
    embed_context() with WAN_OPT=1, otherwise computed exactly as before."""
    uid = getattr(context, "_wan_ctx_uid", None) if opt_config.GENERIC else None
    if uid is None:
        return _cross_attn_kv_compute(
            attn_module, context, dtype, b, n, d, k_attr, v_attr, norm_attr)

    key = (uid, id(attn_module), k_attr, v_attr, dtype, b)
    fingerprint = _kv_weight_fingerprint(
        getattr(attn_module, k_attr), getattr(attn_module, v_attr),
        getattr(attn_module, norm_attr))
    entry = _ctx_kv_cache.get(key)
    if entry is not None and _fingerprint_equal(entry[2], fingerprint):
        return entry[0], entry[1]

    k, v = _cross_attn_kv_compute(
        attn_module, context, dtype, b, n, d, k_attr, v_attr, norm_attr)
    # A TorchScript-fused op interprets its graph on the first call and only then swaps in the
    # fused kernel, whose rounding can differ by ~1 bf16 ULP. Not caching the first result keeps
    # the cache pinned to the steady-state value the uncached model would produce.
    pending = _ctx_kv_warmup.get(key, _CTX_CACHE_WARMUP)
    if pending > 0:
        _ctx_kv_warmup[key] = pending - 1
        return k, v
    _ctx_kv_warmup.pop(key, None)
    _ctx_kv_cache[key] = (k, v, fingerprint)
    return k, v

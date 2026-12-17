# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Per-shape hipBLASLt solution pinning for the transformer's nn.Linear GEMMs
(WAN_OPT=1 WAN_OPT_AMD=1).

M = 660 tokens per forward (3 latent frames x 220). The default hipBLASLt heuristic picks
under-filled tiles for these shapes (e.g. a 220-WG MT160x64x128 tile for every N=3072 GEMM on a
256-CU part). Every solution returned by hipblaslt_ext::getAllAlgos (bf16, TN, fp32 accum, bias
epilogue) was timed for each exact (M, N, K, epilogue) with cold weights inside a HIP graph and
the argmin index frozen below (all are stream-K "SK3" kernels). FFN-up additionally uses the
GELU_BIAS epilogue, which hipBLASLt implements with the tanh approximation (verified to match
nn.GELU(approximate='tanh')).

Graph contract: the index is resolved (getAlgosFromIndex + isAlgoSupported) once per shape on
the first, eager call; a call made during stream capture for an unresolved shape takes the
default path. run() only packs kernel args and launches on the current stream (no sync, no
allocation besides the output). Solution indices are hipBLASLt-version-locked: if one fails to
resolve we warn once and fall back to F.linear. The extension (csrc/mw_hipblaslt.cpp) is built
on first use with torch.utils.cpp_extension.
"""
import os
import warnings

import torch

# (M, N, K, gelu) -> (hipBLASLt solution index, splitK). hipBLASLt 1.0 (ROCm 7.0.2), gfx950.
_GEMM_FROZEN = {
    (660, 9216, 3072, False): (618497, 0),    # fused QKV        MT128x224x64 SK3
    (660, 14336, 3072, True): (618466, 0),    # FFN-up + GELU    MT256x192x64 SK3
    (660, 14336, 3072, False): (618466, 0),   # FFN-up (no-GELU fallback)
    (660, 3072, 14336, False): (618556, 0),   # FFN-down         MT128x96x128 SK3
    (660, 3072, 3072, False): (618556, 0),    # o / cross-q / cross-o  MT128x96x128 SK3
}
_GEMM_MAX_WS = 64 << 20  # workspace cap offered to a solution (all frozen ones need 0 B)

_ext = None
_ext_failed = False
_resolved = {}  # (M, N, K, gelu) -> (idx, splitk) or None
_ws = None
_warned = set()


def _warn_once(key, msg):
    if key not in _warned:
        _warned.add(key)
        warnings.warn(msg)


def _load_ext():
    global _ext, _ext_failed
    if _ext is not None or _ext_failed:
        return _ext
    try:
        from torch.utils.cpp_extension import load
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "mw_hipblaslt.cpp")
        rocm = os.environ.get("ROCM_PATH", "/opt/rocm")
        _ext = load(
            name="mw_hipblaslt", sources=[src],
            extra_cflags=["-O2", "-D__HIP_PLATFORM_AMD__=1", f"-I{rocm}/include"],
            extra_ldflags=[f"-L{rocm}/lib", "-lhipblaslt", "-lamdhip64"], verbose=False)
    except Exception as exc:  # pragma: no cover - build/env failure
        _ext_failed = True
        _warn_once("build", f"[hipblaslt_gemm] extension unavailable ({exc!r}); using F.linear.")
    return _ext


def _resolve(x2, w, b, out, gelu):
    global _ws
    key = (x2.shape[0], w.shape[0], w.shape[1], gelu)
    if key in _resolved:
        return _resolved[key]
    sol = _GEMM_FROZEN[key]
    if torch.cuda.is_current_stream_capturing():
        return None  # resolve eagerly only (never inside a capture)
    ext = _load_ext()
    res = None
    if ext is not None:
        try:
            ws = ext.prepare(x2, w, b, out, gelu, sol[0], sol[1], _GEMM_MAX_WS, False)
        except Exception as exc:
            ws = -1
            _warn_once(("prep", key), f"[hipblaslt_gemm] prepare failed: {exc!r}")
        if ws >= 0:
            need = max(int(ws), 1 << 20)
            if _ws is None or _ws.numel() < need:
                _ws = torch.empty(need, dtype=torch.uint8, device=x2.device)
            res = sol
            print(f"[hipblaslt_gemm] M={key[0]} N={key[1]} K={key[2]} gelu={gelu} -> "
                  f"solution {sol[0]} (splitK={sol[1]}, ws={ws}B)")
    if res is None:
        _warn_once(("unresolved", key),
                   f"[hipblaslt_gemm] frozen solution {sol} for (M,N,K,gelu)={key} did not "
                   f"resolve on this hipBLASLt; using F.linear.")
    _resolved[key] = res
    return res


def linear(x, w, b, gelu=False):
    """F.linear(x, w, b) (optionally followed by tanh-GELU) through a frozen per-shape solution."""
    if (x.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16
            and x.is_contiguous() and w.is_contiguous()
            and (b is None or (b.dtype == torch.bfloat16 and b.is_contiguous()))
            and not (torch.is_grad_enabled() and (x.requires_grad or w.requires_grad
                                                  or (b is not None and b.requires_grad)))):
        N, K = w.shape
        x2 = x.view(-1, K)
        key = (x2.shape[0], N, K, gelu)
        if key in _GEMM_FROZEN and _resolved.get(key, True) is not None:
            out = torch.empty((x2.shape[0], N), dtype=torch.bfloat16, device=x.device)
            sol = _resolve(x2, w, b, out, gelu)
            if sol is not None:
                _ext.run(x2, w, b, out, gelu, sol[0], sol[1], _ws, False)
                return out.view(*x.shape[:-1], N)
    y = torch.nn.functional.linear(x, w, b)
    if gelu:
        y = torch.nn.functional.gelu(y, approximate="tanh")
    return y


def ffn(seq, x):
    """seq = nn.Sequential(Linear, GELU(approximate='tanh'), Linear): FFN-up with the GELU fused
    into the GEMM epilogue, then FFN-down."""
    if (len(seq) == 3 and type(seq[0]) is torch.nn.Linear
            and type(seq[1]) is torch.nn.GELU and getattr(seq[1], "approximate", "none") == "tanh"
            and type(seq[2]) is torch.nn.Linear):
        h = linear(x, seq[0].weight, seq[0].bias, gelu=True)
        return linear(h, seq[2].weight, seq[2].bias)
    return seq(x)


def proj(mod, x):
    """mod(x) for an nn.Linear projection."""
    if type(mod) is torch.nn.Linear:
        return linear(x, mod.weight, mod.bias)
    return mod(x)

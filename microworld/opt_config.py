# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Inference optimization level of the 2.0 causal model. Two switches, read once at import:

    (neither)                  original code path, the baseline
    WAN_OPT=1                  GPU-agnostic optimizations (any CUDA or ROCm GPU with Triton):
                               fused AdaLN / RMSNorm / QKV, prompt-context cache, per-frame
                               AdaLN, Triton RoPE and norm kernels, host-sync-free KV
                               bookkeeping, CUDA/HIP graph replay of the steady-state forward
    WAN_OPT=1 WAN_OPT_AMD=1    additionally the AMD-only paths: AITER flash attention with
                               split-KV, and pinned hipBLASLt GEMM solutions (ROCm, gfx950)

Leave both unset for training.
"""
import os
import warnings

import torch

GENERIC = os.environ.get("WAN_OPT", "0").strip() == "1"
AMD = os.environ.get("WAN_OPT_AMD", "0").strip() == "1"

if AMD and not GENERIC:
    warnings.warn("[opt_config] WAN_OPT_AMD=1 only takes effect together with WAN_OPT=1.")
    AMD = False
if AMD and torch.version.hip is None:
    warnings.warn("[opt_config] WAN_OPT_AMD=1 needs a ROCm build of PyTorch; ignored.")
    AMD = False

print(f"[opt_config] WAN_OPT={int(GENERIC)} WAN_OPT_AMD={int(AMD)}")

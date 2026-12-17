# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Run a module on the GPU while its weights stay in host memory.

Each submodule's parameters are uploaded right before its forward and dropped right after, so
only one submodule's weights are on the GPU at a time. Uploads go through a small pinned staging
buffer: copying a memory-mapped (torch.load(mmap=True)) tensor to the GPU directly pins its pages,
which turns the whole read-only file mapping into private memory, whereas a plain memcpy into the
staging buffer leaves it as reclaimable page cache.
"""
import torch


def offload_to_host(model: torch.nn.Module, device, stage_bytes: int = 64 << 20):
    stage = torch.empty(stage_bytes, dtype=torch.uint8, pin_memory=True)

    def upload(t):
        out = torch.empty(t.shape, dtype=t.dtype, device=device)
        src = t.contiguous().view(-1).view(torch.uint8)
        dst = out.view(-1).view(torch.uint8)
        for off in range(0, src.numel(), stage_bytes):
            n = min(stage_bytes, src.numel() - off)
            stage[:n].copy_(src[off:off + n])
            # Blocking copy from pinned memory: the staging buffer is free again on return.
            dst[off:off + n].copy_(stage[:n])
        return out

    def add_hooks(module, host):
        def pre(mod, args, kwargs):
            for name, p in host.items():
                mod._parameters[name] = torch.nn.Parameter(upload(p.data), requires_grad=False)
            # Callers may build inputs on the parameters' (host) device before the forward.
            return (tuple(a.to(device) if torch.is_tensor(a) else a for a in args),
                    {k: v.to(device) if torch.is_tensor(v) else v for k, v in kwargs.items()})

        def post(mod, args, output):
            for name, p in host.items():
                mod._parameters[name] = p

        module.register_forward_pre_hook(pre, with_kwargs=True)
        module.register_forward_hook(post)

    for module in model.modules():
        for name, b in module._buffers.items():
            if b is not None:
                module._buffers[name] = b.to(device)
        host = {n: p for n, p in module._parameters.items() if p is not None}
        if host:
            add_hooks(module, host)
    return model

# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""Low-overhead Triton kernel launch (WAN_OPT=1).

Triton's generic JIT dispatch (argument binding, specialization, cache lookup) costs ~20-55 us
of host time per call on this stack versus ~7 us for calling the CompiledKernel directly, and
streaming inference is launch-bound. launch() compiles through the normal JIT path on the first
call per specialization and calls CompiledKernel.run afterwards. The cache key covers everything
Triton specializes on: pointer dtype and 16-byte alignment, int == 1 / % 16 / int64 range, and
the constexpr values. Launches are CUDA/HIP-graph-capture safe.
"""
import torch
from triton import knobs


_CACHE = {}


def _spec(a):
    if torch.is_tensor(a):
        return (a.dtype, a.data_ptr() % 16 == 0, a.device.index)
    if isinstance(a, int):
        return (a == 1, a % 16 == 0, -2 ** 31 <= a < 2 ** 31)
    return type(a)


def launch(kernel, grid, args, consts, num_warps=4):
    """kernel[grid](*args, **consts, num_warps=num_warps).

    args: runtime arguments in signature order (args[0] must be a tensor).
    consts: constexpr arguments; they follow the runtime arguments in the kernel signature.
    """
    key = (kernel, num_warps, tuple(consts.items()), tuple(_spec(a) for a in args))
    ck = _CACHE.get(key)
    if ck is None:
        _CACHE[key] = kernel[grid](*args, **consts, num_warps=num_warps)
        return
    grid = tuple(grid) + (1,) * (3 - len(grid))
    stream = torch.cuda.current_stream(args[0].device).cuda_stream
    ck.run(grid[0], grid[1], grid[2], stream, ck.function, ck.packed_metadata, None,
           knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook,
           *args, *consts.values())

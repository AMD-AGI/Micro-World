# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""CUDA/HIP-graph replay of the causal action model's forward in KV-cache steady state (WAN_OPT=1).

Once the attended KV window is full (sink + fixed-length local window, no eviction), every
forward of a chunk-sized input has identical shapes; only the KV write offset and the window
start move, by one chunk per chunk. The write offset is fed to the attention as a device index
tensor (kv_cache["_graph_ctx"], see CausalWanSelfAttention._forward_graph) and the roped window
history is prepared eagerly before the replay (kv_window.prepare_graph_history), so one captured
graph of preamble + blocks + head + unpatchify serves every steady-state forward, removing
~2.6k host-side kernel launches per forward.

Flow per graph key (shapes + buffer identities):
  1st steady forward  -> eager, through the graph code path (warm-up)
  2nd steady forward  -> capture, then replay
  later               -> copy inputs into the static buffers, update the index tensor, replay
Anything that does not match the steady layout returns None and runs the eager path.
"""
from collections import OrderedDict

import torch

from . import kv_window

_MAX_GRAPHS = 2


class _GraphCtx:
    """Device KV write indices of one steady-state forward (a host int would be baked into the graph)."""

    def __init__(self, device, write_len):
        self.write_idx = torch.empty(write_len, dtype=torch.long, device=device)
        self._arange = torch.arange(write_len, dtype=torch.long, device=device)

    def update(self, write_start):
        torch.add(self._arange, write_start, out=self.write_idx)


class _Entry:
    def __init__(self, ctx):
        self.ctx = ctx
        self.graph = None
        self.static_in = None
        self.static_out = None
        self.af_src = None


class CausalGraphRunner:
    def __init__(self):
        self.entries = OrderedDict()
        self.disabled = False

    def _plan(self, model, lq, g, kv_caches, current_start):
        """(sink_tokens, local_start, write_start, current_end, local_end) when this forward is
        in the fixed-layout steady state, else None. Host ints only."""
        attn = model.blocks[0].self_attn
        if attn.local_attn_size == -1 or attn.sink_size <= 0:
            return None
        c0 = kv_caches[0]
        if "global_end_py" not in c0:
            return None
        pg, pl = c0["global_end_py"], c0["local_end_py"]
        for c in kv_caches:
            if c.get("global_end_py") != pg or c.get("local_end_py") != pl or "_graph_ctx" in c:
                return None
        frame_seqlen = g[1] * g[2]
        if lq != g[0] * frame_seqlen:
            return None
        sink_tokens = attn.sink_size * frame_seqlen
        max_attn = frame_seqlen * attn.local_attn_size
        kv_size = c0["k"].shape[1]
        current_end = current_start + lq
        if current_end > pg and lq + pl > kv_size:
            return None  # eviction step
        local_end = pl + current_end - pg
        write_start = local_end - lq
        if write_start < 0 or local_end > kv_size or local_end <= max_attn:
            return None  # window not full yet
        local_start = max(sink_tokens, local_end - (max_attn - sink_tokens))
        if local_end - local_start != max_attn - sink_tokens:
            return None
        return sink_tokens, local_start, write_start, current_end, local_end

    def _prepare(self, model, lq, g, kv_caches, current_start, freqs):
        plan = self._plan(model, lq, g, kv_caches, current_start)
        if plan is None:
            return None
        sink_tokens, local_start, _, _, local_end = plan
        if not kv_window.prepare_graph_history(model.blocks, kv_caches, freqs, g[1], g[2],
                                               sink_tokens, local_start, local_end, lq,
                                               current_start):
            return None
        return plan

    def early_prep(self, model, lq, g, kv_caches, current_start, freqs):
        """Write the chunk's window history before the host-heavy eager preamble so the GPU works
        on it meanwhile; run() later finds it done and launches nothing."""
        if not (self.disabled or torch.is_grad_enabled()):
            self._prepare(model, lq, g, kv_caches, current_start, freqs)

    @staticmethod
    def _set_ctx(kv_caches, ctx):
        for c in kv_caches:
            if ctx is None:
                c.pop("_graph_ctx", None)
            else:
                c["_graph_ctx"] = ctx

    def run(self, model, pre_fn, inputs, kwargs, kv_caches, current_start, grid_sizes, dtype,
            extra_key):
        """pre_fn(x_raw, tf, af) -> (x, e, e_blocks) followed by blocks + head + unpatchify, from a
        graph. pre_fn runs inside the capture on persistent copies of `inputs` ({"x", "tf", "af"},
        "af" may be None); everything else it reads must be prepared eagerly by the caller, with
        its pointers in `extra_key`. Returns the output, or None to take the eager path."""
        xr = inputs["x"]
        if self.disabled or not xr.is_cuda or torch.is_grad_enabled():
            return None
        context = kwargs["context"]
        if not torch.is_tensor(context):
            return None
        g = grid_sizes.reshape(-1, 3)[0].tolist()
        lq = g[0] * g[1] * g[2]
        plan = self._prepare(model, lq, g, kv_caches, current_start, kwargs["freqs"])
        if plan is None:
            return None
        sink_tokens, local_start, write_start, current_end, local_end = plan

        af = inputs.get("af")
        key = (
            tuple(xr.shape), xr.dtype, tuple(inputs["tf"].shape), inputs["tf"].dtype,
            None if af is None else (tuple(af.shape), af.dtype), tuple(extra_key),
            context.data_ptr(), tuple(context.shape), getattr(context, "_wan_ctx_uid", None),
            kwargs["freqs"].data_ptr(), kwargs["seq_lens"].data_ptr(), dtype,
            tuple(grid_sizes.reshape(-1).tolist()), int(current_start) >= 0,
            kwargs.get("frame_seqlen"), sink_tokens, local_end - local_start,
            tuple((c["k"].data_ptr(), c["v"].data_ptr(), c["_wk"].data_ptr(), c["_wv"].data_ptr())
                  for c in kv_caches),
        )

        def body(inp):
            x, e, e_blocks = pre_fn(inp["x"], inp["tf"], inp.get("af"))
            for i, block in enumerate(model.blocks):
                x = block(x, kv_cache=kv_caches[i], current_start=current_start, e=e_blocks[i],
                          **kwargs)
            x = model.head(x, e, dtype=dtype)
            return model.unpatchify(x, grid_sizes)

        ent = self.entries.get(key)
        if ent is None:
            # First sighting: eager warm-up through the graph code path.
            ent = _Entry(_GraphCtx(xr.device, lq))
            self.entries[key] = ent
            while len(self.entries) > _MAX_GRAPHS:
                self.entries.popitem(last=False)
            ent.ctx.update(write_start)
            self._set_ctx(kv_caches, ent.ctx)
            try:
                out = body(inputs)
            finally:
                self._set_ctx(kv_caches, None)
        else:
            self.entries.move_to_end(key)
            if ent.graph is None:
                # Second sighting: capture.
                ent.static_in = {k: (None if v is None else v.clone(memory_format=torch.contiguous_format))
                                 for k, v in inputs.items()}
                ent.ctx.update(write_start)
                self._set_ctx(kv_caches, ent.ctx)
                graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(graph):
                        ent.static_out = body(ent.static_in)
                except Exception as exc:  # capture unsupported -> permanent eager fallback
                    print(f"[causal_graph_runner] graph capture failed ({exc!r}); using eager.")
                    self.disabled = True
                    self.entries.clear()
                    return None
                finally:
                    self._set_ctx(kv_caches, None)
                ent.graph = graph
                ent.af_src = (af, None if af is None else af._version)
            else:
                for k, v in inputs.items():
                    if v is None:
                        continue
                    if k == "af":
                        # The action projection changes once per chunk; skip the copy while the
                        # source tensor (object and in-place version) is unchanged.
                        if ent.af_src is not None and ent.af_src[0] is v and ent.af_src[1] == v._version:
                            continue
                        ent.af_src = (v, v._version)
                    ent.static_in[k].copy_(v)
                ent.ctx.update(write_start)
            ent.graph.replay()
            out = ent.static_out.clone()
        # KV bookkeeping, exactly as the eager attention would leave it.
        for c in kv_caches:
            c["global_end_py"] = current_end
            c["local_end_py"] = local_end
        return out


def get_runner(model):
    r = getattr(model, "_causal_graph_runner", None)
    if r is None:
        r = CausalGraphRunner()
        # Not an nn.Module attribute: plain object.
        object.__setattr__(model, "_causal_graph_runner", r)
    return r

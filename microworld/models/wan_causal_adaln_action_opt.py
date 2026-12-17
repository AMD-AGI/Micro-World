# Copyright(C) [2026] Advanced Micro Devices, Inc. All rights reserved.
"""WAN_OPT=1 forward of CausalWanActionAdaLNModel: KV-cache inference with per-frame timesteps
t [B, F] (t2v / ti2v, no TeaCache). Every other call takes the original forward.

Per-frame AdaLN. The timestep and the action features are constant over each latent frame's
H*W tokens, so instead of per-token [B, L, 6, C] tensors:
  * the time MLP runs on one row per frame (_frame_time_embed),
  * the 30 per-block action projections share the input SiLU(action_feat) and run as one GEMM
    over the concatenated weights, once per chunk (_chunk_action_proj, replayed from a small
    CUDA/HIP graph),
  * the full block modulation E_i = modulation_i + (e0 + action_i) is built once per forward as
    [num_layers, B, F, 6, C] fp32 with the same fp32 add order (_per_frame_block_modulation),
    and the block kernels broadcast it to the tokens (CausalWanAttentionBlock._forward_frames).
The batched action GEMM is a different kernel than the per-block one, so results differ from
the original path at bf16-rounding level, not bitwise.

Graph replay. In the KV-cache steady state the whole forward, this preamble included, is
replayed from a CUDA/HIP graph (causal_graph_runner).
"""
from collections import OrderedDict

import torch
import torch.cuda.amp as amp
import torch.nn as nn

from . import fused_ops
from .causal_graph_runner import get_runner
from .wan_causal_transformer3d import patchify_via_linear
from .wan_transformer3d import sinusoidal_embedding_1d

_SEQ_LENS_CACHE = {}


def _cached_seq_lens(b, length, device):
    """torch.tensor([length] * b) on device, cached: building it is a blocking H2D copy."""
    key = (b, length, str(device))
    t = _SEQ_LENS_CACHE.get(key)
    if t is None:
        t = torch.tensor([length] * b, dtype=torch.long, device=device)
        _SEQ_LENS_CACHE[key] = t
    return t


class ActionAdaLNOptMixin:
    _TIME_PAD_ROWS = 96
    _ACT_GRAPHS_MAX = 2

    def _use_fast_forward(self, x, t, seq_len, kv_caches, clean_x, y, clip_fea):
        if not (kv_caches is not None and clean_x is None and y is None and clip_fea is None
                and self.teacache is None and self.model_type != 'i2v'
                and x.dim() == 5 and t.dim() == 2):
            return False
        pt, ph, pw = self.patch_size
        nf = x.shape[2] // pt
        return t.shape[1] >= nf and seq_len == nf * (x.shape[3] // ph) * (x.shape[4] // pw)

    def _forward_fast(self, x, t, context, mouse_actions, keyboard_actions, action_context_scale,
                      kv_caches, current_start, frame_offset):
        dtype = x.dtype
        pt, ph, pw = self.patch_size
        nf, hp, wp = x.shape[2] // pt, x.shape[3] // ph, x.shape[4] // pw
        hw = hp * wp
        runner = get_runner(self)
        # The chunk's window-history RoPE is GPU-heavy and host-light: issue it before the
        # host-heavy preamble below so the two overlap.
        runner.early_prep(self, nf * hw, [nf, hp, wp], kv_caches, current_start, self.freqs)

        grid_sizes = torch.tensor([nf, hp, wp], dtype=torch.long)
        tf = t[:, :nf]
        af = None
        if mouse_actions is not None and keyboard_actions is not None:
            af = self._chunk_action_proj(
                mouse_actions, keyboard_actions, grid_sizes, frame_offset, action_context_scale)
        kwargs = dict(
            seq_lens=_cached_seq_lens(x.size(0), nf * hw, x.device), grid_sizes=grid_sizes,
            freqs=self.freqs, context=fused_ops.embed_context(self, context), context_lens=None,
            dtype=dtype, frame_seqlen=hw)

        def preamble(x_raw, tf, af):
            x, _ = patchify_via_linear(
                x_raw, self.patch_size, self.patch_embedding.weight, self.patch_embedding.bias)
            e_t, e0 = self._frame_time_embed(tf, hw)
            return x, e_t, self._per_frame_block_modulation(e0, af)

        # The time-MLP mode is decided by one eager forward (host sync) before any capture.
        if getattr(self, "_frame_time_mode", None) is not None:
            out = runner.run(self, preamble, {"x": x, "tf": tf, "af": af}, kwargs, kv_caches,
                             current_start, grid_sizes, dtype, self._preamble_key(hw))
            if out is not None:
                return out

        x, e_t, e_blocks = preamble(x, tf, af)
        for i, block in enumerate(self.blocks):
            x = block(x, e=e_blocks[i], kv_cache=kv_caches[i], current_start=current_start, **kwargs)
        x = self.head(x, e_t, dtype=dtype)
        return self.unpatchify(x, grid_sizes)

    def _preamble_key(self, hw):
        """Pointers of everything the graph-captured preamble reads besides its inputs. Also
        builds the cached fp32 time weights / stacked modulation eagerly, before any capture."""
        bias = self.patch_embedding.bias
        return (
            self.patch_embedding.weight.data_ptr(), None if bias is None else bias.data_ptr(),
            tuple((w.data_ptr(), None if b is None else b.data_ptr())
                  for w, b in self._time_mlp_weights()),
            self._modulation_all().data_ptr(), hw, self._TIME_PAD_ROWS, self.dim,
        )

    # ------------------------------------------------------------------------- time MLP

    def _time_mlp_weights(self):
        """fp32 copies of the time MLP weights (what autocast(float32) would cast them to on every
        call), cached and invalidated on weight identity / in-place version change."""
        lins = (self.time_embedding[0], self.time_embedding[2], self.time_projection[1])
        fp = tuple((l.weight, l.weight._version, l.bias, None if l.bias is None else l.bias._version)
                   for l in lins)
        ent = getattr(self, "_time_w32", None)
        if ent is not None and len(ent[0]) == len(fp) and all(
                a[0] is b[0] and a[1] == b[1] and a[2] is b[2] and a[3] == b[3]
                for a, b in zip(ent[0], fp)):
            return ent[1]
        ws = tuple((l.weight.float(), None if l.bias is None else l.bias.float()) for l in lins)
        object.__setattr__(self, "_time_w32", (fp, ws))
        return ws

    def _time_mlp(self, ft):
        """sinusoidal -> time_embedding -> time_projection on the flat timestep vector ft
        (fp32, identical to the autocast(float32) module path)."""
        if not (isinstance(self.time_embedding[1], nn.SiLU)
                and isinstance(self.time_projection[0], nn.SiLU) and len(self.time_embedding) == 3):
            with amp.autocast(dtype=torch.float32):
                e_t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, ft).float())
                e0 = self.time_projection(e_t)
            return e_t, e0
        (w1, b1), (w2, b2), (w3, b3) = self._time_mlp_weights()
        lin, silu = torch.nn.functional.linear, torch.nn.functional.silu
        with amp.autocast(enabled=False):
            h = sinusoidal_embedding_1d(self.freq_dim, ft).float()
            e_t = lin(silu(lin(h, w1, b1)), w2, b2)
            e0 = lin(silu(e_t), w3, b3)
        return e_t, e0

    def _frame_time_embed(self, tf, hw):
        """tf: [bt, F] timesteps. Returns (e_t [bt, F, C], e0 [bt, F, 6, C]) fp32, equal to
        row 0 of each frame of the per-token time MLP.

        The F rows run inside a GEMM padded to _TIME_PAD_ROWS rows, whose kernel reproduces the
        per-token (M = bt*F*hw) GEMM rows bit-for-bit; this is verified once at runtime and the
        per-token rows are used otherwise ("token" mode)."""
        bt, nf = tf.shape
        n = bt * nf
        ft = tf.reshape(-1)
        pad = max(self._TIME_PAD_ROWS, n)
        mode = getattr(self, "_frame_time_mode", None)
        if mode is None:
            ft_tok = tf.unsqueeze(-1).expand(-1, -1, hw).reshape(-1)
            ref_t, ref_0 = self._time_mlp(ft_tok)
            ref_t, ref_0 = ref_t[::hw], ref_0[::hw]
            got_t, got_0 = self._time_mlp(torch.nn.functional.pad(ft, (0, pad - n)))
            ok = torch.equal(got_t[:n], ref_t) and torch.equal(got_0[:n], ref_0)
            mode = "pad" if ok else "token"
            object.__setattr__(self, "_frame_time_mode", mode)
            if not ok:
                print("[wan_causal_adaln_action] padded per-frame time MLP not bit-exact; "
                      "using per-token rows.")
        if mode == "pad":
            e_t, e0 = self._time_mlp(torch.nn.functional.pad(ft, (0, pad - n)))
            e_t, e0 = e_t[:n], e0[:n]
        else:
            ft_tok = tf.unsqueeze(-1).expand(-1, -1, hw).reshape(-1)
            e_t, e0 = self._time_mlp(ft_tok)
            e_t, e0 = e_t[::hw], e0[::hw]
        return e_t.reshape(bt, nf, self.dim), e0.reshape(bt, nf, 6, self.dim)

    # ----------------------------------------------------------------------- modulation

    def _modulation_all(self):
        mods = [blk.modulation for blk in self.blocks]
        fp = tuple((m.data_ptr(), m._version) for m in mods)
        ent = getattr(self, "_mod_all_cache", None)
        if ent is not None and ent[0] == fp:
            return ent[1]
        mod_all = torch.stack(mods, dim=0)  # [nl, 1, 6, C]
        object.__setattr__(self, "_mod_all_cache", (fp, mod_all))
        return mod_all

    def _per_frame_block_modulation(self, e0, af):
        """e0: [B, F, 6, C] fp32, af: batched action projection [B, F, nl*6*C] or None.
        Returns [nl, B, F, 6, C] fp32 E_i = modulation_i + (e0 + action_i), the per-token add order."""
        B, NF, six, C = e0.shape
        e = e0.unsqueeze(0)
        if af is not None:
            e = e + af.view(B, NF, len(self.blocks), six, C).permute(2, 0, 1, 3, 4)
        return (self._modulation_all().unsqueeze(1) + e).contiguous()

    # -------------------------------------------------------------------------- actions

    def _chunk_action_proj(self, mouse_actions, keyboard_actions, grid_sizes, frame_offset, scale):
        """SiLU(action_feat * scale) @ W_all^T + b_all ([B, F, nl*6*C]) for all per-block action
        projections. Its inputs are identical for every forward of a chunk (same actions,
        frame_offset and grid), so it is computed once per chunk and reused; any change of the
        action tensors (identity / data / in-place version), frame_offset, grid, scale or
        weights recomputes it."""
        linears = [blk.action_adaLN_modulation[1] for blk in self.blocks]
        w_all, b_all = fused_ops.get_fused_linear_weight(("adaln_action_all", id(self)), linears)
        g = tuple(grid_sizes.reshape(-1).tolist())
        key = (mouse_actions, mouse_actions.data_ptr(), mouse_actions._version,
               tuple(mouse_actions.shape), keyboard_actions, keyboard_actions.data_ptr(),
               keyboard_actions._version, tuple(keyboard_actions.shape), int(frame_offset), g,
               float(scale), w_all.data_ptr(), torch.is_grad_enabled(),
               tuple((q.data_ptr(), q._version) for q in self.action_preprocess.parameters()))
        ent = getattr(self, "_af_chunk_cache", None)
        if ent is not None and len(ent[0]) == len(key) and all(
                (a is b) if torch.is_tensor(a) else (a == b) for a, b in zip(ent[0], key)):
            return ent[1]
        af = self._action_proj_graphed(mouse_actions, keyboard_actions, int(g[0]), int(frame_offset),
                                       float(scale), w_all, b_all)
        if af is None:
            action_feat = self.action_preprocess(
                mouse_actions, keyboard_actions, grid_sizes=grid_sizes, frame_offset=frame_offset)
            af = torch.nn.functional.linear(
                torch.nn.functional.silu(action_feat * scale), w_all, b_all)
        object.__setattr__(self, "_af_chunk_cache", (key, af))
        return af

    def _action_proj_graphed(self, mouse_actions, keyboard_actions, nf, fo, scale, w_all, b_all):
        """The once-per-chunk action branch (ActionModule windows + MLPs, scale, SiLU, batched
        projection) replayed from a CUDA/HIP graph: ~20 small launches whose host cost sits on the
        critical path at every chunk start. The per-chunk window offset enters through a
        persistent device index buffer, so the graph is position independent. Same kernels and
        shapes as ActionModule.forward (the windows are gathered with an index instead of a
        strided view; both are exact copies), so the result is bit-identical. Valid when every
        frame's action window lies inside the action sequence; returns None otherwise."""
        am = self.action_preprocess
        if (not mouse_actions.is_cuda or torch.is_grad_enabled()
                or getattr(self, "_act_graph_disabled", False) or get_runner(self).disabled):
            return None
        r, ws = am.ratio, am.window_size
        T = int(r * ws)
        B, rn, _ = mouse_actions.shape
        s0 = r * (fo - ws) + 1
        span = r * (nf - 1) + T
        if (fo < ws or s0 < 1 or s0 + span > rn or keyboard_actions.shape[:2] != (B, rn)
                or not isinstance(am.max_position_index, (int, type(None)))):
            return None
        dev = mouse_actions.device
        kdim = am.keyboard_embedding[-1].out_features
        pkey = (rn, kdim, am.max_position_index, str(dev))
        cache = getattr(self, "_kb_pos_cache", None)
        if cache is None:
            cache = {}
            object.__setattr__(self, "_kb_pos_cache", cache)
        pe = cache.get(pkey)
        if pe is None:
            positions = torch.arange(rn, device=dev)
            if am.max_position_index is not None:
                positions = positions.clamp(max=am.max_position_index)
            pe = sinusoidal_embedding_1d(kdim, positions)
            cache[pkey] = pe
        key = (
            tuple((t.data_ptr(), tuple(t.shape), t.stride(), t.dtype)
                  for t in (mouse_actions, keyboard_actions)),
            nf, T, r, scale, w_all.data_ptr(), None if b_all is None else b_all.data_ptr(),
            tuple(q.data_ptr() for q in am.parameters()), pe.data_ptr(), str(dev),
        )
        graphs = getattr(self, "_act_graphs", None)
        if graphs is None:
            graphs = OrderedDict()
            object.__setattr__(self, "_act_graphs", graphs)

        def body(idx):
            gm = mouse_actions[:, idx].reshape(B, nf, -1)
            gm = am.mouse_mlp(gm)
            ke = am.keyboard_embedding(keyboard_actions)
            ke += pe.unsqueeze(0).expand(B, -1, -1)
            gk = ke[:, idx].reshape(B, nf, -1)
            gk = am.keyboard_mlp(gk)
            feat = am.action_mlp(torch.concat([gm, gk], dim=-1))
            feat = feat * scale
            return torch.nn.functional.linear(torch.nn.functional.silu(feat), w_all, b_all)

        ent = graphs.get(key)
        if ent is None:
            base = (torch.arange(nf, device=dev, dtype=torch.long)[:, None] * r
                    + torch.arange(T, device=dev, dtype=torch.long)[None, :])
            ent = {"base": base, "idx": torch.empty_like(base), "graph": None, "out": None}
            graphs[key] = ent
            while len(graphs) > self._ACT_GRAPHS_MAX:
                graphs.popitem(last=False)
            torch.add(ent["base"], s0, out=ent["idx"])
            return body(ent["idx"])  # eager warm-up
        graphs.move_to_end(key)
        torch.add(ent["base"], s0, out=ent["idx"])
        if ent["graph"] is None:
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    out = body(ent["idx"])
            except Exception as exc:
                print(f"[wan_causal_adaln_action] action graph capture failed ({exc!r}); eager.")
                object.__setattr__(self, "_act_graph_disabled", True)
                graphs.clear()
                return None
            ent["graph"], ent["out"] = graph, out
        ent["graph"].replay()
        # Fresh tensor per chunk: downstream caches key on tensor identity / version.
        return ent["out"].clone()

"""SPMD seed engine for GLM-5.3-Flash on Trainium2 (one process per logical core; see ../DESIGN.md).

Every rank of a replica constructs one `Engine` and calls the same steps in the same order (the scheduler is
replicated). Rows of a step are grouped by attention-DP group: group g owns ranks [g*tp, (g+1)*tp). The residual
streams are sequence-parallel inside the group: rank t of a group holds rows [t*R/tp, (t+1)*R/tp) of the group's R
rows. One compiled region per layer:

  attention: hc_pre(own rows) -> norm -> all_gather(tp) -> KDA / DSA (TP over heads) -> reduce_scatter(tp) -> hc_post
  FFN:       hc_pre -> norm -> all_gather(world) -> experts / dense shard (EP over the world) -> reduce_scatter(world)
             -> hc_post

plus an embed region (vocab-parallel embedding, reduce_scatter(tp)) and two head regions (final mix + norm +
vocab-parallel lm_head + local argmax; then all_gather + combine + all_gather(world) of the ids, kept separate as in
the Qwen engine, where a combined head region intermittently picked the runner-up token).

Round 13: every cross-rank partial is fp32, produced at the source by the ops (MoE / shared expert / dense FFN partials
of `moe.ffn_partial`, the KDA and DSA o_proj partials): both reduce_scatters sum fp32 and `hc_post` takes the fp32 sum
(one bf16 rounding at its output). The embed region's reduce_scatter stays bf16 (one nonzero shard per token: exact).
The region bodies are unchanged; a step's handle keeps a reference to its last layer's streams (`StepHandle.streams`).

Round 17: the block norms are folded into the mHC kernels and the attention block's hc_post into the FFN block's
hc_pre (ops/mhc.py "block-boundary API"); every layer region body (KDA decode / prefill, DSA, FFN) is now

  hc_pre_norm -> all_gather(tp) -> attention -> reduce_scatter(tp) -> hc_post_pre_norm -> all_gather(world) -> FFN
  -> reduce_scatter(world) -> hc_post

At decode sizes (<= 16 rows per rank) hc_pre_norm and hc_post_pre_norm are single NKI kernels (no torch rms_norm, the
attention block's new streams never round-trip HBM between its hc_post and the FFN's hc_pre); at prefill sizes they are
exactly the torch sequence of before (hc_pre, rms_norm, hc_post), so prefill is unchanged. The KDA decode block is one
fused NKI kernel (ops/kda.py, round 17); the pool writes stay index_put.

Plan 27: at prefill the FFN block's mHC ends run in the attention regions and the FFN region is AG(world) -> partial
-> RS(world) only (PREFILL_MHC_IN_ATTN below); the same ops in the same order.

Plan 7: at decode the layers run as multi-layer block regions (DECODE_BLOCKS below, ./decode_blocks.py): K K K, then
D K K K per DSA layer, the trailing D K; each layer's body unchanged and in the same order (15 launches per step, was 48).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import torch

from .. import runtime as rt
from ..ops import common as C
from ..ops import common as C_  # (r_mtp_fill: its context-bucket argument is named C)
from ..ops import mhc
from .config import EngineConfig

_GROUPS: dict = {}

# Plan 3 (prefill composition): at prefill sizes every layer runs as TWO regions, its attention block (`_attn_kda_prefill`
# / `_attn_dsa`, ending at the TP reduce-scatter) and its FFN block (`_ffn`, from the attention block's fp32 sum y and
# mHC coefficients to the layer's new streams). The region bodies are unchanged; only the region boundary moves. One
# device profile of a prefill_4096x8192 forward (rank 0, the engine's own inputs, scripts/prefill_attr_probe.py) timed
# the one-region KDA+MoE layer 4.1 ms (layers 4 and 22) slower than its attention region plus its FFN region run back
# to back; the boundary costs one 8 MB fp32 y round trip through HBM and one launch. Decode keeps one region per layer.
# PREFILL_SPLIT = False restores the one-region prefill layer (the parent revision's regions; probes / tests only).
PREFILL_SPLIT = True

# Plan 17 (prefill routing on the owner rank): in the prefill FFN region (`r_ffn`, prefill split only) each rank runs
# the fp32 router (`moe.router`, unchanged) on its own hn rows (512 at prefill_4096) before the world all-gather and
# gathers the routing (wts fp32 | ids as exact fp32, [rows, 16]) with a second all-gather in the same region;
# `moe.ffn_fp8_prefill` takes the gathered routing instead of recomputing the router over all 16384 gathered rows on
# every one of the 32 ranks. A row's routing is the same fp32 sigmoid top-8 of that row alone (isolation holds).
# Decode and the one-region layers keep the replicated router. False restores it in prefill (probes / tests only).
PREFILL_OWNER_ROUTING = True

# Plan 27 (prefill mHC out of the MoE FFN region): with the prefill split, the FFN block's mHC ends (hc_post_pre_norm at
# its start, hc_post_cf at its end) move into the neighbouring attention regions, so the FFN region is AG(world) ->
# (owner routing) -> FFN partial -> RS(world) only (`r_ffn_core`, input hn bf16, output the fp32 world sum y):
#   attention region L: [hc_post_cf(y[L-1], s[L-1], cf2[L-1])] -> hc_pre_norm -> AG(tp) -> KDA / DSA -> RS(tp)
#                       -> hc_post_pre_norm -> (s2, hn, cf2)          (`r_attn_*_mhc`; layer 0 has no leading hc_post)
#   FFN region L:       AG(world, hn) -> partial -> RS(world) -> y fp32
#   trailing region:    hc_post_cf(y[last], s2[last], cf2[last]) -> the last layer's streams (`r_hc_post`)
# The same torch ops in the same order as `r_attn_*` + `r_ffn`; y stays fp32 across the region boundary. False
# restores plan 3's regions (the parent revision's prefill graphs; probes / tests only). Decode is unchanged.
PREFILL_MHC_IN_ATTN = True

# i15 plan 2 (padded rows leave the MoE): every FFN region gets the validity of the rows its router sees, and a padded
# row's routing weights become 0 (`moe.keep_routing`), so no routed expert computes it (the FP8 prefill kernel's
# 128-row tiles and the decode kernel's 16-row items hold only rows with nonzero affinity). Padded rows are the tail of
# a prefill chunk beyond its n_valid (token 0), an idle group's whole chunk, and a decode bucket's empty rows (token 0,
# slot 0, n_valid 0); their outputs are discarded and never reach a valid row (KDA: identity recurrence; DSA: writes go
# to scratch slot 0), but unmasked they all route alike: device probe j5 (service-like tail chunks, random-token
# prompts) put every padded row of a step on one expert per layer (~22-29 experts in all), and the slowest EP rank's
# prefill MoE took 56-94 ms longer per tail step (composed 4096x8192 tail step 53-98 ms longer); decode 2.1 ms per
# 16-row step with 10 valid rows. Valid rows are unchanged bit for bit (x 1.0).
#   prefill (split + owner routing): keep_own [T / tp, 1] fp32, this rank's own rows of its group's chunk, applied to
#     the owner router's weights before the routing gather; other prefill paths: keep_all [dp * T, 1] (gathered order)
#   decode: keep_all [dp * B, 1] fp32 in gathered order (group-major: row g * B + j), built on the host from the batch
#     (every rank knows every group's rows: no collective)
# False passes no validity (the parent revision's graphs; probes / tests only).
PAD_ROWS_MASKED = True

# Plan 7 (decode multi-layer regions, ./decode_blocks.py): at decode the layers run as one region per layer-pattern
# period instead of one per layer: the leading KDA(dense) layers, then one block per DSA layer and the KDA layers after
# it (D K K K; the trailing D K), each layer's body unchanged and in the same order. False restores one region per
# decode layer (the parent revision's decode regions). Prefill is unchanged.
DECODE_BLOCKS = True

# Queue throttle: NRT caps queued executions at 63 per core, so a step waits on the output of the launch _LAG back
# (never the newest one: that would drain the device queue mid-step).
_LAG = 12


def _tree_bytes(x) -> int:
    """Bytes of every tensor in a (nested) dict / list / tuple / Fp8W tree (tensor metadata only, no device access)."""
    if isinstance(x, torch.Tensor):  # a view (plan 14: the decode slots of the prefill stacks) holds no own bytes
        return 0 if x._base is not None else x.numel() * x.element_size()
    if isinstance(x, dict):
        return sum(_tree_bytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):  # Fp8W is a NamedTuple: both fields count
        return sum(_tree_bytes(v) for v in x)
    return 0


def make_groups(world: int, tp: int, rank: int):
    """World + contiguous TP groups. Every rank creates every cell and registers the partition with the lite
    runtime's mesh registry (as vllm-neuron's NeuronGroupCoordinator; method from the Qwen engine)."""
    import torch.distributed as dist

    W = dist.get_world_size()
    if W > world:  # C1 plan 1: this engine is one `world`-rank half of a larger launch (its replica = a sub-world)
        return _make_sub_groups(world, tp, dist.get_rank(), W)
    if tp == world:
        return dist.group.WORLD, dist.group.WORLD
    from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

    mesh = [list(range(g * tp, (g + 1) * tp)) for g in range(world // tp)]
    mine = None
    for cell in mesh:
        pg = dist.new_group(cell, backend="gloo")
        if rank in cell:
            register_mesh(pg.group_name, mesh)
            mine = pg
    return mine, dist.group.WORLD


def _make_sub_groups(world: int, tp: int, grank: int, W: int):
    """C1 plan 1: the launch's W ranks hold W / world engines' replicas of `world` contiguous ranks each; every rank
    creates every replica group and every TP cell (in the same order) and registers both partitions. -> (my TP cell,
    my replica group)."""
    import torch.distributed as dist
    from libtorch_neuronx_lite.parallel.replica_mesh import register_mesh

    reps = [list(range(r * world, (r + 1) * world)) for r in range(W // world)]
    cells = [list(range(c * tp, (c + 1) * tp)) for c in range(W // tp)]
    mine_rep = mine_tp = None
    for cell in reps:
        pg = dist.new_group(cell, backend="gloo")
        if grank in cell:
            register_mesh(pg.group_name, reps)
            mine_rep = pg
    for cell in cells:
        pg = dist.new_group(cell, backend="gloo")
        if grank in cell:
            register_mesh(pg.group_name, cells)
            mine_tp = pg
    return mine_tp, mine_rep


def _ag(x, scope):
    import torch.distributed._functional_collectives as fc

    return fc.all_gather_tensor(x.contiguous(), 0, _GROUPS[scope])


def _rs(x, scope):
    import torch.distributed._functional_collectives as fc

    return fc.reduce_scatter_tensor(x.contiguous(), "sum", 0, _GROUPS[scope])


# ------------------------------------------------------------------------------------------- region bodies
#
# Round 17: an attention body returns (its fp32 reduce-scatter sum y [rows, 4096], its mHC coefficients cf); `_ffn`
# applies the attention block's hc_post fused with its own hc_pre + norm (`mhc.hc_post_pre_norm`), runs the FFN and
# returns the layer's new streams (`mhc.hc_post_cf`).


def _attn_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps):
    from ..ops import kda

    hn, cf = mhc.hc_pre_norm(streams, w["hc"]["attn"], w["hc"]["in_norm"], eps, mix_dtype=mix)
    h = _ag(hn, "tp")
    keep = (start > 0).to(torch.float32)  # a request's first chunk starts from zero state
    conv = conv_pool[slot][0] * keep.to(conv_pool.dtype)  # slot: int32 [1] (a 0-d index forces .item())
    ssm = ssm_pool[slot][0] * keep
    part, conv2, ssm2 = kda.kda_prefill(h, w["attn"], conv, ssm, n_valid)
    conv_pool[slot] = conv2.unsqueeze(0)
    ssm_pool[slot] = ssm2.unsqueeze(0)
    return _rs(part, "tp"), cf


def _attn_kda_decode(streams, w, conv_pool, ssm_pool, slots, mix, eps):
    from ..ops import kda

    hn, cf = mhc.hc_pre_norm(streams, w["hc"]["attn"], w["hc"]["in_norm"], eps, mix_dtype=mix)
    h = _ag(hn, "tp")
    # round 17: one fused kernel from h to the fp32 o_proj partial (it reads each row's conv / ssm slot itself)
    if kda.DECODE_IN_PLACE:
        # plan 20: the kernel also stores the new conv / ssm state into the pools at the slots, IN PLACE and hidden
        # from torch. CONTRACT: nothing below this call in this region reads conv_pool / ssm_pool
        # (kda.kda_decode_in_place; tests/test_kda_decode_in_place.py checks it)
        part = kda.kda_decode_in_place(h, w["attn"], conv_pool, ssm_pool, slots)
    else:
        part, conv2, ssm2 = kda.kda_decode(h, w["attn"], conv_pool, ssm_pool, slots)
        conv_pool[slots] = conv2
        ssm_pool[slots] = ssm2
    return _rs(part, "tp"), cf


def _tp_gather(t):
    """Plan 17: the DSA prefill front's pool-mask all-gather over the TP group (rank order along dim 0)."""
    return _ag(t, "tp")


def _attn_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows=None):
    from ..ops import dsa

    hn, cf = mhc.hc_pre_norm(streams, w["hc"]["attn"], w["hc"]["in_norm"], eps, mix_dtype=mix)
    h = _ag(hn, "tp")
    # plan 17: at prefill (own_rows given) each TP rank runs the indexer front on its own rows; the mask is gathered
    part = dsa.dsa_forward(h.view(B, T, -1), w["attn"], lat, ik, ig, slots, start, n_valid, Cb, pk=pk,
                           own_rows=own_rows, mask_gather=None if own_rows is None else _tp_gather)
    return _rs(part.reshape(B * T, -1), "tp"), cf


def _owner_routed(impl, M: int, w) -> bool:
    """Plan 17: True when the FFN partial of M gathered rows is the FP8 prefill path (`moe.ffn_fp8_prefill`: impl
    fp8_prefill, or auto above the decode and dense_local sizes, as `moe.ffn_auto` dispatches) of a MoE layer."""
    from ..ops import moe

    if "gate" not in w:
        return False
    if impl == "fp8_prefill":
        return True
    EL = w["w_gu"].shape[0]
    return impl == "auto" and M > moe.ACTIVE_MAX_M and M > moe.AUTO_DENSE_MAX_M.get(EL, 4608 // EL)


def _ffn(streams, y, cf, w, mix, eps, impl, own_route=False, keep_own=None, keep_all=None):
    """The attention block's residual update (its fp32 sum y, coefficients cf) fused with the FFN block's hc_pre +
    post_attention norm, the FFN, and the FFN block's hc_post: the layer's new streams.
    own_route (plan 17, prefill FFN region): the router runs on this rank's own rows and the routing is gathered with
    them (PREFILL_OWNER_ROUTING). keep_own / keep_all: the rows' validity (i15 plan 2, `_ffn_core`)."""
    s, hn, cf2 = mhc.hc_post_pre_norm(y, streams, cf, w["hc"]["ffn"], w["hc"]["post_norm"], eps, mix_dtype=mix)
    return mhc.hc_post_cf(_ffn_core(hn, w, impl, own_route, keep_own, keep_all), s, cf2)


def _ffn_core(hn, w, impl, own_route=False, keep_own=None, keep_all=None):
    """The FFN block without its mHC ends: AG(world) of this rank's normed rows hn -> FFN partial (plan 17's owner
    routing when own_route) -> RS(world): the fp32 world sum y of this rank's rows.
    i15 plan 2 (PAD_ROWS_MASKED): keep_own [rows of hn, 1] / keep_all [gathered rows, 1] fp32, 1 = a real token,
    0 = a padded row (None: every row valid); a padded row's routing weights become 0 (`moe.keep_routing`) and no
    routed expert computes it. Owner routing applies keep_own before the routing gather; the replicated router takes
    keep_all (gathered from keep_own here when only that is given: not a production combination)."""
    from ..ops import moe

    rows = _ag(hn, "world")
    if own_route and _owner_routed(impl, rows.shape[0], w["ffn"]):
        wts, ids = moe.router(hn, w["ffn"])  # [n, 8] fp32 / int32 of this rank's own rows (the same fp32 router)
        wts = moe.keep_routing(wts, keep_own)
        r = _ag(torch.cat([wts, ids.to(torch.float32)], 1), "world")  # ids < 288: exact in fp32
        kw = {} if keep_all is None else {"keep": keep_all}  # owner routing: keep_own is already in the weights
        part = moe.ffn_fp8_prefill(rows, w["ffn"], routing=(r[:, : moe.TOP_K], r[:, moe.TOP_K :]), **kw)
    else:
        if keep_all is None and keep_own is not None and "gate" in w["ffn"]:
            keep_all = _ag(keep_own, "world")
        fn = moe.IMPLS["ffn_partial"][impl] if impl != "auto" else moe.ffn_auto
        part = fn(rows, w["ffn"]) if keep_all is None else fn(rows, w["ffn"], keep=keep_all)
    return _rs(part, "world")


def r_attn_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps):
    """Prefill split (plan 3): the KDA attention block alone -> (y fp32 [rows, 4096], cf = (post, comb))."""
    return _attn_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps)


def r_attn_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows=None):
    """Prefill split (plan 3): the DSA attention block alone -> (y, cf)."""
    return _attn_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows)


def r_ffn(streams, y, cf, w, mix, eps, impl, own_route=False, keep_own=None):
    """Prefill split (plan 3): the FFN block (the attention block's hc_post fused with the FFN's hc_pre + norm, the FFN
    over the world, its hc_post) -> the layer's new streams. own_route: plan 17's owner-rank routing. keep_own: this
    rank's rows' validity (i15 plan 2)."""
    return _ffn(streams, y, cf, w, mix, eps, impl, own_route, keep_own)


def _ffn_pre(streams, y, cf, w, mix, eps):
    """The FFN block's leading mHC (the attention block's hc_post fused with the FFN's hc_pre + norm) -> (s2, hn, cf2)."""
    return mhc.hc_post_pre_norm(y, streams, cf, w["hc"]["ffn"], w["hc"]["post_norm"], eps, mix_dtype=mix)


def r_attn_kda_prefill_mhc(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps):
    """Plan 27, first layer: the KDA attention block + the FFN block's leading mHC -> (s2, hn, cf2)."""
    y, cf = _attn_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps)
    return _ffn_pre(streams, y, cf, w, mix, eps)


def r_attn_kda_prefill_mhc2(y_prev, s_prev, cf_prev, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps):
    """Plan 27: the previous layer's FFN hc_post, then `r_attn_kda_prefill_mhc` on its streams -> (s2, hn, cf2)."""
    streams = mhc.hc_post_cf(y_prev, s_prev, cf_prev)
    y, cf = _attn_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps)
    return _ffn_pre(streams, y, cf, w, mix, eps)


def r_attn_dsa_mhc2(y_prev, s_prev, cf_prev, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps,
                    own_rows=None):
    """Plan 27: the previous layer's FFN hc_post, the DSA attention block, the FFN's leading mHC -> (s2, hn, cf2)."""
    streams = mhc.hc_post_cf(y_prev, s_prev, cf_prev)
    y, cf = _attn_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows)
    return _ffn_pre(streams, y, cf, w, mix, eps)


def r_attn_dsa_mhc(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows=None):
    """Plan 27, first layer (DSA form, unused by GLM-5.3-Flash whose layer 0 is KDA): attention + leading mHC."""
    y, cf = _attn_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows)
    return _ffn_pre(streams, y, cf, w, mix, eps)


def r_ffn_core(hn, w, impl, own_route=False, keep_own=None):
    """Plan 27: the prefill FFN region without mHC: AG(world) -> partial -> RS(world) -> y fp32 [rows, 4096].
    keep_own: this rank's rows' validity (i15 plan 2)."""
    return _ffn_core(hn, w, impl, own_route, keep_own)


def r_hc_post(y, streams, cf):
    """Plan 27: the last layer's FFN hc_post (its own small region before the head) -> the final streams."""
    return mhc.hc_post_cf(y, streams, cf)


def r_layer_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps, impl, keep_all=None):
    y, cf = _attn_kda_prefill(streams, w, conv_pool, ssm_pool, slot, start, n_valid, mix, eps)
    return _ffn(streams, y, cf, w, mix, eps, impl, keep_all=keep_all)


def r_layer_kda_decode(streams, w, conv_pool, ssm_pool, slots, mix, eps, impl, keep_all=None):
    y, cf = _attn_kda_decode(streams, w, conv_pool, ssm_pool, slots, mix, eps)
    return _ffn(streams, y, cf, w, mix, eps, impl, keep_all=keep_all)


def r_layer_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, impl, keep_all=None,
                own_rows=None):
    y, cf = _attn_dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, B, T, Cb, mix, eps, own_rows)
    return _ffn(streams, y, cf, w, mix, eps, impl, keep_all=keep_all)


def r_embed(ids, w_head, hc: int):
    x = _rs(mhc.embed_partial(ids, w_head), "tp")  # sum of vocab shards, own row slice
    return x.unsqueeze(1).expand(-1, hc, -1).contiguous()


def r_head(streams, w_head, rows):
    """streams [R/tp, 4, D] -> local (max value, id) for the selected group rows `rows` [n]."""
    h = _ag(mhc.final_hidden(streams, w_head), "tp")[rows]
    return mhc.local_argmax(mhc.lm_head_logits(h, w_head), w_head)


def r_combine(vals, ids):
    """[n] local pairs -> greedy ids of every group's rows [dp * n] (on every rank)."""
    v = _ag(vals.unsqueeze(0), "tp")
    i = _ag(ids.unsqueeze(0), "tp")
    return _ag(mhc.combine_argmax(v, i), "world")


def r_mtp_fill(streams, mids, w_head, wm, lat, ik, ig, pk, hb, slots, start, n_mtp, n_all, trk, C: int, eps):
    """Plan 3 of glm-8k1k-c1-mtp (l64.MTP_PREFILL, the C1 MTP profile): the MTP layer (layers.45) over a prefill chunk,
    as far as its state reaches the decode: row t of the chunk (position start + t; token mids[t] = the prompt token at
    start + t + 1; hidden h_t = the MTP hidden `l64._hvar` of the chunk's final streams) gives
        x = eh_proj(cat(enorm(embed(token)), hnorm(h_t))),  the DSA caches of input_layernorm(x)
    (latent / indexer key / compress gate at the row's position, pooled keys over [:C]) for the first n_mtp rows: the
    caches the MTP layer's decode steps read (its attention output, MoE and head over the prompt rows feed nothing the
    decode reads; the last prefilled row's MTP step runs at decode, `l64.r_mtp_first`, from the hidden this region
    leaves in hb[slot]). Each rank projects its own sequence-parallel rows (embed: the vocab-parallel partial
    reduce-scattered over the TP group as `r_embed`; eh_proj: the whole [4096, 8192] weight), then the TP group
    gathers the projected cache rows [T, 768] and every rank of the group writes them (the caches are replicated in
    the group, as the main DSA layers'). hb[slot] = h of the chunk's last row (n_all - 1) on the one rank of the group
    that owns it, zeros on the others (trk [1]: this rank's TP rank). -> a tiny output to wait on."""
    from ..ops import dsa
    from . import l64 as L64M

    T, own = mids.shape[0], streams.shape[0]
    i32 = torch.int32
    h = L64M._hvar(streams, w_head)  # [own, D] bf16
    e = _rs(mhc.embed_partial(mids, w_head), "tp")  # [own, D]: one nonzero shard per token (exact)
    xin = torch.cat([C_.rms_norm(e, wm["enorm"], eps), C_.rms_norm(h, wm["hnorm"], eps)], -1)
    x = torch.nn.functional.linear(xin, wm["eh"])
    latent, k_i, g_i = dsa.project_kv(C_.rms_norm(x, wm["in_norm"], eps), wm["attn"])
    kv = _ag(torch.cat([latent, k_i, g_i], -1), "tp")  # [T, 768] in row order (rank t holds rows [t own, (t+1) own))
    KL, ID = latent.shape[-1], k_i.shape[-1]
    dsa.cache_write(lat, slots, start, n_mtp, kv[:, :KL].reshape(1, T, KL))
    dsa.cache_write(ik, slots, start, n_mtp, kv[:, KL:KL + ID].reshape(1, T, ID))
    dsa.cache_write(ig, slots, start, n_mtp, kv[:, KL + ID:].reshape(1, T, ID))
    pkc = dsa.pool_keys(dsa.read_ctx(ik, slots, C), dsa.read_ctx(ig, slots, C), wm["attn"]["idx_ape"])
    ws = torch.where(n_mtp > 0, slots, torch.zeros_like(slots))  # (as `dsa_forward`'s prefill pk store)
    jj = torch.arange(C // dsa.KPOOL, device=mids.device, dtype=i32)[None, :]
    dsa.pk_write(pk, ws, jj, pkc)
    last = n_all - 1
    lo = trk * own
    mine = (last >= lo) & (last < lo + own) & (n_all > 0)  # [1]
    hr = h.index_select(0, (last - lo).clamp(0, own - 1).long())  # [1, D]
    hb[slots.long()] = torch.where(mine.view(1, 1), hr, torch.zeros((), dtype=hr.dtype, device=hr.device))
    return hb[slots.long()][0:1, 0:1].float()


def r_head_logits(streams, w_head, rows):
    """Full fp32 logits of the selected rows on every rank of the group: [n, V] (sampling path)."""
    h = _ag(mhc.final_hidden(streams, w_head), "tp")[rows]
    lg = mhc.lm_head_logits(h, w_head)
    return _ag(lg.t().contiguous(), "tp").t()  # [n, tp * V/tp]


# ------------------------------------------------------------------------------------------- cross-half wavefront
#
# Plan 6 of glm-8k1k-c1-mtp (PREFILL_XHALF, the "l64" C1 profile): a two-chunk prompt prefills chunk 1 on half 0 and
# chunk 2 on half 1 (the same DP group and slot) as a layer wavefront. After half 0's attention region of layer L wrote
# the chunk's state, one transfer region (every rank of the 64-rank launch) copies that layer's state of the slot from
# half 0's group to half 1's group: the KDA conv taps + recurrent state (TP8: TP rank t of half 1 takes TP rank t's
# heads) or the DSA latent / indexer key / compress gate rows [0, P) (replicated in the group; chunk 2 recomputes the
# pooled keys over [:C] from them, as the sequential second chunk does). Each transfer is one all_reduce(sum) over the
# launch world in which every element has exactly one source and every other rank contributes -0.0 (v + -0.0 == v
# bitwise for every v, +-0 included): a copy. Half 1 then runs layer L of chunk 2 exactly as half 0 would sequentially.


def _launch_allsum(t):
    """all_reduce(sum) over the launch's world (both prefill halves)."""
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc

    return fc.all_reduce(t.contiguous(), "sum", dist.group.WORLD)


def _negzero(t):
    return torch.full((), -0.0, dtype=t.dtype, device=t.device)


def r_xfer_kda(conv_pool, ssm_pool, slot, src8, dst, tpi):
    """One KDA layer's state of `slot` from the source group (half 0) to the same TP rank of the destination group
    (half 1). src8 [8] fp32: 1.0 at this rank's TP rank on a source rank, else 0; dst [1]: 1.0 on a destination rank;
    tpi [1] int64: this rank's TP rank. Non-destination ranks write their own values back (no change)."""
    c = conv_pool[slot]  # [1, 3, 3 Hl d] bf16
    s = ssm_pool[slot]  # [1, Hl, d, d] fp32
    fc_ = _launch_allsum(torch.where(src8.view(8, 1, 1) > 0, c, _negzero(c)))  # [8, ...]
    fs = _launch_allsum(torch.where(src8.view(8, 1, 1, 1) > 0, s, _negzero(s)))
    conv_pool[slot] = torch.where(dst.view(1, 1, 1) > 0, fc_.index_select(0, tpi), c)
    ssm_pool[slot] = torch.where(dst.view(1, 1, 1, 1) > 0, fs.index_select(0, tpi), s)
    return fs[0:1, 0, 0, 0:1]  # a tiny output to wait on (the region's pool writes complete with it)


def r_xfer_dsa(lat, ik, ig, slot, zero, n_p, src, dst, P: int):
    """One DSA layer's caches of `slot` at positions [0, P) (lat / ik / ig; replicated in the group) from the source
    group's TP rank 0 (src [1] 1.0 there) to every rank of the destination group (dst [1]). zero [1] / n_p [1] int32:
    0 and P (`dsa.cache_write`'s start / n_valid: rows [0, P) of the slot). Non-destination ranks write back their
    own rows."""
    from ..ops import dsa

    out = None
    for p in (lat, ik, ig):
        v = dsa.read_ctx(p, slot, P)  # [1, P, d]
        f = _launch_allsum(torch.where(src.view(1, 1, 1) > 0, v, _negzero(v)))
        dsa.cache_write(p, slot, zero, n_p, torch.where(dst.view(1, 1, 1) > 0, f, v))
        o = f[0, 0:1, 0:1].float()
        out = o if out is None else out + o
    return out  # a tiny output to wait on (the region's cache writes complete with it)


def _keep(meta: dict, key: str, w: dict):
    """i15 plan 2: the step's validity column `key` for a MoE layer's FFN region, None for a dense FFN layer (its
    regions keep the parent graphs: no unused input)."""
    return meta.get(key) if "gate" in w["ffn"] else None


# ------------------------------------------------------------------------------------------- engine


@dataclass
class PrefillItem:
    slot: int
    start: int  # absolute position of the chunk's first token
    ids: list[int]  # chunk tokens (<= T)
    nxt: int = -1  # plan 3 of c1-mtp (MTP prompt prefill): the prompt token after the chunk (-1: none / unknown)
    # plan 6 of c1-mtp (PREFILL_XHALF): this half-1 item is the next chunk of the request whose previous chunk is the
    # half-0 item of the same DP group in the same step (the cross-half wavefront); same slot
    follow: bool = False


@dataclass
class DecodeRow:
    slot: int
    pos: int  # absolute position of the token being fed
    token: int


class StepHandle:
    """A launched step: its greedy-id output (still on device) and every device tensor its launches read, kept
    referenced until `collect` has read the ids back (NOTES.md, "Slot-reset race"). Round 13: `streams` is the last
    layer's output, this rank's residual streams of its rows ([T / tp, 4, 4096] prefill, [B / tp, 4, 4096] decode,
    bf16, on device): a reference only (no copy, no sync); the startup determinism self-test reads it."""

    __slots__ = ("kind", "out", "n", "keep", "shape", "groups", "streams", "need_ids")

    def __init__(self, kind, out, n, keep, shape, groups, streams=None):
        self.kind, self.out, self.n, self.keep, self.shape, self.groups = kind, out, n, keep, shape, groups
        self.streams = streams
        # plan 1 prefill split: False when no group's prefill id is used (the scheduler's Plan.need_ids; set by the
        # worker): `collect` then skips the cross-half id exchange and returns None for every group
        self.need_ids = True


class Engine:
    halves, half = 1, 0  # plan 1 prefill split: the launch's prefill halves and this rank's (set in __init__ for "l64")

    def __init__(self, ecfg: EngineConfig, rank: int, world: int, device=None, log=print, model_dir=None):
        from ..ops import dsa, kda, moe
        from ...reference.config import TextConfig
        from ...reference.weights import Checkpoint

        assert world == ecfg.world, (world, ecfg.world)
        self.ecfg, self.rank, self.world, self.log = ecfg, rank, world, log
        self.cfg = TextConfig.from_model_dir(model_dir) if model_dir else TextConfig.from_model_dir()
        self.dev = device or rt.device(0)
        tpg, wg = make_groups(world, ecfg.tp, rank)
        _GROUPS["tp"], _GROUPS["world"] = tpg, wg
        self.tp, self.dp = ecfg.tp, ecfg.dp
        self.group, self.tp_rank = rank // ecfg.tp, rank % ecfg.tp
        self.layers = list(range(self.cfg.num_hidden_layers)) if ecfg.layers is None else list(ecfg.layers)
        ck = Checkpoint(self.cfg.model_dir)
        t0 = time.time()
        self.w = {}
        for L in self.layers:
            w = {"hc": mhc.shard_hc(ck, L)}
            w["attn"] = (dsa.shard_dsa if self.cfg.is_dsa(L) else kda.shard_kda)(ck, L, self.tp_rank, self.tp)
            w["ffn"] = moe.shard_ffn(ck, L, rank, world, views=False)  # plan 14: + the prefill copy slot
            self.w[L] = C.to_device(w, self.dev)
            moe.decode_views(self.w[L]["ffn"])  # the 9 decode slots: views of the device's 10-slot stacks (no copy)
        self.w_head = C.to_device(mhc.shard_head(ck, self.tp_rank, self.tp, self.cfg.vocab_size), self.dev)
        self.weight_bytes = _tree_bytes(self.w) + _tree_bytes(self.w_head)  # every device weight (both Fp8W fields)
        self.log(f"weights loaded in {time.time() - t0:.0f} s ({self.weight_bytes / 1e9:.2f} GB on device)")
        self._alloc_pools()
        self.pool_bytes = sum(_tree_bytes(p) for p in (self.conv, self.ssm, self.lat, self.ik, self.ig, self.pk))
        self.l64 = None  # C1 plan 1: the 64-rank latency decode (decode_layout "l64"; engine/l64.py)
        self.halves, self.half = ecfg.halves, 0  # plan 1 prefill split: this rank's prefill half (EngineConfig.halves)
        if ecfg.decode_layout == "l64":
            import torch.distributed as dist

            from . import l64 as L64M
            from .l64 import L64Decode

            self.grank = dist.get_rank()
            assert dist.get_world_size() == world * ecfg.halves, (dist.get_world_size(), world, ecfg.halves)
            self.half = self.grank // world
            self.l64 = L64Decode(self.grank, dist.get_world_size(), slots=self._l64_slots(), cmax=ecfg.cmax,
                                 layers=self.layers, log=log, buckets=tuple(ecfg.context_buckets),
                                 hc={L: self.w[L]["hc"] for L in self.layers},
                                 mtp=L64M.MTP and ecfg.l64_rows == 1)
            self.spec = None  # plan 13 (GLM_MTP=1, C1): the speculative loop of the latency layout
            self._spec_new: set = set()  # latency slots handed off since their last speculative step
            if self.l64.mtp:
                from .mtp import SpecDriver

                from ...service.settings import mtp_accept, mtp_al  # task glm-8k1k-c1-mtp's protocol (env)

                self.spec = SpecDriver(self.l64, accept=mtp_accept(), al=mtp_al(L64M.MTP_K))
            self.weight_bytes += sum(v for k, v in self.l64.bytes.items() if k != "pools")
            self.pool_bytes += self.l64.bytes["pools"]
            self.mtp_pre = None  # plan 3 of glm-8k1k-c1-mtp: the MTP prompt prefill on this layout (`r_mtp_fill`)
            if self.l64.mtp and L64M.MTP_PREFILL:
                from ...reference.weights import Checkpoint as _Ck

                wm = C.to_device(L64M.shard_mtp_prefill(_Ck(self.cfg.model_dir), self.cfg, self.tp_rank, self.tp),
                                 self.dev)
                c = dsa.new_cache(ecfg.slots, ecfg.cmax, self.dev, pooled=True)
                hb = torch.zeros(ecfg.slots, self.cfg.hidden_size, dtype=torch.bfloat16, device=self.dev)
                self.mtp_pre = dict(w=wm, pools=(c["lat"], c["ik"], c["ig"], c["pk"]), hb=hb,
                                    trk=self._i32([self.tp_rank]))
                self.weight_bytes += _tree_bytes(wm)
                self.pool_bytes += _tree_bytes(self.mtp_pre["pools"]) + _tree_bytes(hb)
            self._l64_dirty: set = set()  # (group, slot) prefilled since its last handoff to the latency layout
            self._l64_src: dict = {}  # plan 6: (group, slot) -> the scheduler group whose half holds its state
            log(f"L64 decode attached: device bytes {self.l64.bytes}; engine total {self.weight_bytes / 1e9:.2f} GB "
                f"weights + {self.pool_bytes / 1e9:.2f} GB pools")
        elif ecfg.decode_layout != "dp":
            raise ValueError(f"decode_layout {ecfg.decode_layout!r}: 'dp' or 'l64'")
        self._fn = {}
        self._stage = {}  # decode inputs that change only with the batch composition: key -> (values, device tensor)

    # ------------------------------------------------------------------ pools
    def _alloc_pools(self):
        from ..ops import dsa

        c, e, S = self.cfg, self.ecfg, self.ecfg.slots
        Hl = c.kda_heads // self.tp
        self.conv, self.ssm, self.lat, self.ik, self.ig, self.pk = {}, {}, {}, {}, {}, {}
        for L in self.layers:
            if c.is_dsa(L):
                z = lambda d: torch.zeros(S, e.cmax, d, dtype=torch.bfloat16, device=self.dev)  # noqa: E731
                self.lat[L], self.ik[L], self.ig[L] = z(c.kv_lora_rank), z(c.idx_head_dim), z(c.idx_head_dim)
                self.pk[L] = dsa.new_pk(S, e.cmax, self.dev)  # pooled indexer keys [S, Cmax/4, 128] fp32 (round 3)
            else:
                self.conv[L] = torch.zeros(S, c.kda_conv - 1, 3 * Hl * c.kda_head_dim, dtype=torch.bfloat16, device=self.dev)
                self.ssm[L] = torch.zeros(S, Hl, c.kda_head_dim, c.kda_head_dim, dtype=torch.float32, device=self.dev)

    def _compiled(self, name, fn):
        f = self._fn.get(name)
        if f is None:
            f = self._fn[name] = rt.compile(fn)
        return f

    def _i32(self, x):
        return torch.tensor(x, dtype=torch.int32).to(self.dev)

    def _staged(self, key, values: tuple):
        """Device int32 tensor of `values`, uploaded again only when they change. A replaced tensor stays alive in
        the handles of the steps that read it."""
        cur = self._stage.get(key)
        if cur is None or cur[0] != values:
            cur = self._stage[key] = (values, self._i32(list(values)))
        return cur[1]

    def _valid_rows(self, key, sig, build):
        """i15 plan 2: a device fp32 [rows, 1] validity column (1 = a real token, 0 = a padded row), built by `build()`
        on the host and uploaded again only when its signature `sig` changes (as `_staged`)."""
        cur = self._stage.get(key)
        if cur is None or cur[0] != sig:
            cur = self._stage[key] = (sig, build().to(torch.float32).view(-1, 1).to(self.dev))
        return cur[1]

    def _prefill_keep(self, T: int, ns: list[int]) -> dict:
        """i15 plan 2: the prefill step's validity columns for its FFN regions (none when PAD_ROWS_MASKED is off):
        keep_own, this rank's own rows of its group's chunk (rows [tp_rank * T / tp, (tp_rank + 1) * T / tp)), for the
        split prefill FFN regions; keep_all, every group's chunk in gathered order, for the one-region layers."""
        if not PAD_ROWS_MASKED:
            return {}
        if PREFILL_SPLIT:
            n, r = ns[self.group], T // self.tp
            lo = self.tp_rank * r
            return {"keep_own": self._valid_rows("keep_own", (T, n), lambda: torch.arange(lo, lo + r) < n)}
        return {"keep_all": self._valid_rows("keep_all_prefill", (T, tuple(ns)),
                                             lambda: torch.cat([torch.arange(T) < n for n in ns]))}

    def _decode_keep(self, B: int, counts: list[int]) -> dict:
        """i15 plan 2: the decode step's validity column in gathered order (group g's rows at g * B + j, j < its row
        count); none when PAD_ROWS_MASKED is off."""
        if not PAD_ROWS_MASKED:
            return {}
        return {"keep_all": self._valid_rows("keep_all_decode", (B, tuple(counts)),
                                             lambda: torch.cat([torch.arange(B) < c for c in counts]))}

    def _own_rows(self, T: int):
        """Plan 17: this TP rank's rows of a prefill chunk of T rows (`dsa.split_rows`, int32 [T / tp] on device,
        uploaded once per T) for the DSA prefill front split; None when the split does not apply."""
        from ..ops import dsa

        if not (dsa.PREFILL_FRONT_SPLIT and dsa.split_ok(T, self.tp)):
            return None
        return self._staged(f"own_rows{T}", tuple(dsa.split_rows(T, self.tp, self.tp_rank)))

    @staticmethod
    def _throttle(pend: deque, out) -> None:
        """Bound the device queue without draining it: wait on the output of the launch _LAG back, never the newest."""
        pend.append(out)
        if len(pend) > _LAG:
            rt.wait(pend.popleft())

    # ------------------------------------------------------------------ forward
    def _layers(self, streams, mode, meta, pend: deque):
        e, eps = self.ecfg, self.cfg.rms_norm_eps
        split = mode == "prefill" and PREFILL_SPLIT
        if split and PREFILL_MHC_IN_ATTN:
            return self._layers_mhc_in_attn(streams, meta, pend)
        if mode == "decode" and DECODE_BLOCKS:
            return self._layers_decode_blocks(streams, meta, pend)
        for L in self.layers:
            w = self.w[L]
            if split:  # plan 3: attention region, then FFN region (same bodies as the one-region layer)
                if self.cfg.is_dsa(L):
                    y, cf = self._compiled("dsa_attn", r_attn_dsa)(
                        streams, w, self.lat[L], self.ik[L], self.ig[L], self.pk[L], meta["slots"], meta["start"],
                        meta["n_valid"], meta["B"], meta["T"], meta["C"], e.mix_dtype, eps, meta.get("own_rows"))
                else:
                    y, cf = self._compiled("kda_prefill_attn", r_attn_kda_prefill)(
                        streams, w, self.conv[L], self.ssm[L], meta["slot0"], meta["start0"], meta["n0"], e.mix_dtype,
                        eps)
                self._throttle(pend, y)
                streams = self._compiled("ffn", r_ffn)(streams, y, cf, w, e.mix_dtype, eps, e.ffn_impl,
                                                       PREFILL_OWNER_ROUTING, _keep(meta, "keep_own", w))
            elif self.cfg.is_dsa(L):
                f = self._compiled("dsa", r_layer_dsa)
                streams = f(streams, w, self.lat[L], self.ik[L], self.ig[L], self.pk[L], meta["slots"], meta["start"],
                            meta["n_valid"], meta["B"], meta["T"], meta["C"], e.mix_dtype, eps, e.ffn_impl,
                            _keep(meta, "keep_all", w), meta.get("own_rows"))  # plan 17: None at decode (unchanged)
            elif mode == "prefill":
                f = self._compiled("kda_prefill", r_layer_kda_prefill)
                streams = f(streams, w, self.conv[L], self.ssm[L], meta["slot0"], meta["start0"], meta["n0"],
                            e.mix_dtype, eps, e.ffn_impl, _keep(meta, "keep_all", w))
            else:
                f = self._compiled("kda_decode", r_layer_kda_decode)
                streams = f(streams, w, self.conv[L], self.ssm[L], meta["slots"], e.mix_dtype, eps, e.ffn_impl,
                            _keep(meta, "keep_all", w))
            self._throttle(pend, streams)
        return streams

    def _layers_decode_blocks(self, streams, meta, pend: deque):
        """Plan 7's decode regions: one launch per block of `decode_blocks.segments` (the per-layer decode bodies in
        sequence inside one region); one compiled function per block pattern, so equal blocks share a NEFF."""
        from .decode_blocks import r_block_decode, segments

        e, eps = self.ecfg, self.cfg.rms_norm_eps
        for pat, Ls in segments(self.layers, self.cfg.is_dsa):
            ws = [self.w[L] for L in Ls]
            pools = [(self.lat[L], self.ik[L], self.ig[L], self.pk[L]) if k == "D" else (self.conv[L], self.ssm[L])
                     for k, L in zip(pat, Ls)]
            if "D" in pat:
                dsa = (meta["start"], meta["n_valid"], meta["B"], meta["T"], meta["C"])
            else:  # no DSA layer: no context-bucket input (one NEFF per row bucket)
                dsa = (None, None, meta["B"], meta["T"], 0)
            keeps = [_keep(meta, "keep_all", w) for w in ws]  # i15 plan 2: each MoE layer's decode validity
            f = self._compiled(f"dblk_{pat}", r_block_decode)
            streams = f(pat, streams, ws, pools, meta["slots"], *dsa, e.mix_dtype, eps, e.ffn_impl, keeps)
            self._throttle(pend, streams)
        return streams

    def _layers_mhc_in_attn(self, streams, meta, pend: deque):
        """Plan 27's prefill regions: per layer the attention region with the FFN block's mHC ends (the previous
        layer's hc_post at its head, this layer's hc_post_pre_norm at its tail), then the mHC-free FFN region; one
        trailing hc_post region. Same ops in the same order as plan 3's split.
        Plan 6 (c1-mtp, meta["xhalf"]): the cross-half wavefront's per-layer transfer of the paired slot's state,
        after the attention region on the source half (0), before it on the destination half (1)."""
        e, eps = self.ecfg, self.cfg.rms_norm_eps
        xh = meta.get("xhalf")
        prev = None  # (y fp32, s2, cf2) of the previous layer's FFN block
        for L in self.layers:
            w = self.w[L]
            if xh is not None and not xh["lead"]:
                self._xfer_layer(L, xh, pend)
            if self.cfg.is_dsa(L):
                dsa_args = (w, self.lat[L], self.ik[L], self.ig[L], self.pk[L], meta["slots"], meta["start"],
                            meta["n_valid"], meta["B"], meta["T"], meta["C"], e.mix_dtype, eps, meta.get("own_rows"))
                if prev is None:
                    s2, hn, cf2 = self._compiled("dsa_attn_mhc", r_attn_dsa_mhc)(streams, *dsa_args)
                else:
                    s2, hn, cf2 = self._compiled("dsa_attn_mhc2", r_attn_dsa_mhc2)(*prev, *dsa_args)
            else:
                kda_args = (w, self.conv[L], self.ssm[L], meta["slot0"], meta["start0"], meta["n0"], e.mix_dtype, eps)
                if prev is None:
                    s2, hn, cf2 = self._compiled("kda_prefill_attn_mhc", r_attn_kda_prefill_mhc)(streams, *kda_args)
                else:
                    s2, hn, cf2 = self._compiled("kda_prefill_attn_mhc2", r_attn_kda_prefill_mhc2)(*prev, *kda_args)
            self._throttle(pend, hn)
            if xh is not None and xh["lead"]:
                self._xfer_layer(L, xh, pend)
            y = self._compiled("ffn_core", r_ffn_core)(hn, w, e.ffn_impl, PREFILL_OWNER_ROUTING,
                                                       _keep(meta, "keep_own", w))
            self._throttle(pend, y)
            prev = (y, s2, cf2)
        streams = self._compiled("hc_post", r_hc_post)(*prev)
        self._throttle(pend, streams)
        return streams

    def _xhalf_flags(self, pg: int) -> dict:
        """Plan 6: this rank's transfer flags for a pair on DP group pg (source = half 0's group pg, destination =
        half 1's group pg), uploaded once per pg."""
        key = ("xhalf", pg)
        cur = self._stage.get(key)
        if cur is None:
            ing = self.group == pg
            src8 = torch.zeros(8)
            if ing and self.half == 0:
                src8[self.tp_rank] = 1.0
            f = dict(src8=src8, src=torch.tensor([1.0 if ing and self.half == 0 and self.tp_rank == 0 else 0.0]),
                     dst=torch.tensor([1.0 if ing and self.half == 1 else 0.0]),
                     tpi=torch.tensor([self.tp_rank], dtype=torch.int64))
            cur = self._stage[key] = (None, {k: v.to(self.dev) for k, v in f.items()})
        return cur[1]

    def _xfer_layer(self, L: int, xh: dict, pend: deque) -> None:
        """Plan 6: launch layer L's transfer region of the cross-half wavefront (every rank of the launch)."""
        f = xh["flags"]
        if self.cfg.is_dsa(L):
            out = self._compiled("xfer_dsa", r_xfer_dsa)(self.lat[L], self.ik[L], self.ig[L], xh["slot"], xh["zero"],
                                                         xh["n_p"], f["src"], f["dst"], xh["P"])
        else:
            out = self._compiled("xfer_kda", r_xfer_kda)(self.conv[L], self.ssm[L], xh["slot"], f["src8"], f["dst"],
                                                         f["tpi"])
        xh["outs"].append(out)
        self._throttle(pend, out)

    def _xfer_mtp(self, xh: dict, pend: deque) -> None:
        """Plan 6 (with MTP_PREFILL): the MTP layer's caches of the paired slot at [0, P) (chunk 1's `r_mtp_fill`
        rows) from half 0 to half 1, after half 0's fill and before half 1's (which recomputes the pooled keys)."""
        f = xh["flags"]
        lat, ik, ig, _ = self.mtp_pre["pools"]
        out = self._compiled("xfer_dsa", r_xfer_dsa)(lat, ik, ig, xh["slot"], xh["zero"], xh["n_p"], f["src"],
                                                     f["dst"], xh["P"])
        xh["outs"].append(out)
        self._throttle(pend, out)

    def _launch_head(self, streams, rows, pend: deque):
        vals, ids = self._compiled("head", r_head)(streams, self.w_head, rows)
        self._throttle(pend, vals)
        return self._compiled("combine", r_combine)(vals, ids)  # [world * n]: every rank's copy of its group's ids

    def collect(self, h: StepHandle) -> list:
        """Read a launched step's ids back. Prefill: per group the greedy token after its chunk (None = idle group);
        decode: per group the greedy next token of each of its rows."""
        if h.kind == "decode" and isinstance(h.keep, tuple) and h.keep and h.keep[0] == "l64spec":  # plan 13
            toks = list(h.keep[1])  # one speculative iteration's committed ids (host values, equal on every rank)
            h.keep = None
            return [[toks] if n else [] for n in h.groups]
        if h.kind == "decode" and isinstance(h.keep, tuple) and h.keep and h.keep[0] == "l64":
            toks = h.out.cpu().tolist()  # every rank holds the same ids (the latency head's combine), rows in group order
            h.keep = None
            out, o = [], 0
            for n in h.groups:
                out.append(toks[o:o + n])
                o += n
            return out
        if h.kind == "prefill" and self.halves > 1:
            return self._collect_prefill_split(h)
        per_group = h.out.cpu().view(self.world, h.n)[:: self.tp].tolist()  # [dp][n]
        h.keep = None
        if h.kind == "prefill":
            return [per_group[g][0] if h.groups[g] else None for g in range(self.dp)]
        return [per_group[g][: h.groups[g]] for g in range(self.dp)]

    def prefill_launch(self, items: list[PrefillItem | None]) -> StepHandle:
        """Enqueue one chunk per DP group (None = idle group); `collect` returns per group the greedy next token
        after the chunk's last token (meaningful when the chunk ends the prompt).

        Plan 1 prefill split (ecfg.halves > 1, the "l64" profiles): `items` holds one entry per scheduler group v of
        the launch (ecfg.pgroups = dp x halves; v = group v // halves of half v % halves) and every rank of the launch
        passes the same list. Each half prefills only its own groups' chunks (items[half::halves]); the step's shape
        (T, C) is the whole list's, as the scheduler plans it. A half with no chunk launches nothing (its collectives
        are the half's own TP / world groups); `collect` gathers both halves' ids over the launch's gloo world."""
        H = self.halves
        assert len(items) == self.dp * H, (len(items), self.dp, H)
        e = self.ecfg
        T, Cb = e.prefill_shape([(it.start, len(it.ids)) for it in items if it])
        shape = ("prefill", T, Cb)  # the step's shape (the scheduler's); a paired step runs each half at its own
        pair = self._xhalf_pair(items)  # plan 6: (DP group, chunk-1 length, slot) of a cross-half pair, or None
        if self.l64 is not None:  # the latency layout must re-take these slots' state before decoding them
            src = self.__dict__.setdefault("_l64_src", {})  # plan 6
            for v, it in enumerate(items):
                if it is None:
                    continue
                if getattr(it, "follow", False):  # plan 6: the request (group v - 1) now holds its state on half 1
                    src[(v - 1, it.slot)] = v
                else:
                    self._l64_dirty.add((v, it.slot))
                    src.pop((v, it.slot), None)
        groups = [it is not None for it in items]
        if H > 1:
            items = items[self.half::H]  # this half's groups, in group order
            if not any(it is not None for it in items):
                return StepHandle("prefill", None, 1, None, shape, groups, None)
            if pair is not None:  # plan 6: each half at its own chunk's shape (the sequential steps' graphs)
                T, Cb = e.prefill_shape([(it.start, len(it.ids)) for it in items if it])
        mine = items[self.group]
        if mine is None:
            mine_ids, slot, start, n = [0] * T, 0, 0, 0
        else:
            mine_ids, slot, start, n = list(mine.ids) + [0] * (T - len(mine.ids)), mine.slot, mine.start, len(mine.ids)
        ids = self._i32(mine_ids)
        meta = {"slots": self._i32([slot]), "start": self._i32([start]), "n_valid": self._i32([n]), "B": 1, "T": T,
                "C": Cb, "slot0": self._i32([slot]), "start0": self._i32(start), "n0": self._i32(n)}
        meta.update(self._prefill_keep(T, [len(it.ids) if it else 0 for it in items]))
        meta["own_rows"] = self._own_rows(T)
        xh = None
        if pair is not None:
            pg, P, pslot = pair
            xh = meta["xhalf"] = dict(lead=self.half == 0, flags=self._xhalf_flags(pg), slot=self._i32([pslot]),
                                      zero=self._i32([0]), n_p=self._i32([P]), P=P, outs=[])
        rows = self._i32([max(n - 1, 0)])
        pend: deque = deque()
        streams = self._compiled("embed", r_embed)(ids, self.w_head, self.cfg.hc_mult)
        self._throttle(pend, streams)
        streams = self._layers(streams, "prefill", meta, pend)
        if getattr(self, "mtp_pre", None) is not None:  # plan 3 (c1-mtp): the MTP layer's caches over the chunk
            if xh is not None and not xh["lead"]:
                self._xfer_mtp(xh, pend)
            self._mtp_fill(streams, mine, T, Cb, meta, pend)
            if xh is not None and xh["lead"]:
                self._xfer_mtp(xh, pend)
        out = self._launch_head(streams, rows, pend)
        return StepHandle("prefill", out, 1, (ids, meta, rows, pend), shape, groups, streams)

    def _xhalf_pair(self, items) -> tuple | None:
        """Plan 6: (DP group pg, P = the chunk-1 length, slot) when `items` holds a cross-half wavefront pair (a
        follow item at scheduler group 2 pg + 1 continuing the half-0 item at 2 pg), else None. At most one pair per
        step; chunk 1 starts at 0 and fills the step's chunk rows; the "l64" layout's prefill split (halves 2) with
        the prefill-split regions (the transfers sit between a layer's attention and FFN regions)."""
        fol = [v for v, it in enumerate(items) if it is not None and getattr(it, "follow", False)]
        if not fol:
            return None
        if self.halves != 2 or len(fol) != 1 or fol[0] % 2 != 1 or not (PREFILL_SPLIT and PREFILL_MHC_IN_ATTN):
            raise ValueError(f"plan 6: one follow item on a half-1 group per step, got groups {fol} (halves "
                             f"{self.halves})")
        v = fol[0]
        a, b = items[v - 1], items[v]
        if a is None or a.slot != b.slot or a.start != 0 or b.start != len(a.ids) or \
                len(a.ids) != self.ecfg.prefill_shape([(0, len(a.ids))])[0]:
            raise ValueError(f"plan 6: follow item at group {v} does not continue group {v - 1}'s full first chunk")
        return v // 2, len(a.ids), a.slot

    def _mtp_fill(self, streams, mine, T: int, Cb: int, meta: dict, pend: deque) -> None:
        """Plan 3 (c1-mtp, MTP_PREFILL): launch `r_mtp_fill` for this rank's group's chunk `mine` (None = idle group):
        row t's MTP token is the chunk's token t + 1; the chunk's last row takes the item's `nxt` (the prompt token
        after the chunk; -1 = unknown: that row is left to the decode's `mtp_first`, n_mtp = n - 1)."""
        mp = self.mtp_pre
        if mine is None:
            mids, n, n_mtp = [0] * T, 0, 0
        else:
            n = len(mine.ids)
            nxt = int(getattr(mine, "nxt", -1))
            mids = list(mine.ids[1:]) + [max(nxt, 0)] + [0] * (T - n)
            n_mtp = n if nxt >= 0 else n - 1
        mids_t, nm_t = self._i32(mids), self._i32([n_mtp])
        out = self._compiled("mtp_fill", r_mtp_fill)(
            streams, mids_t, self.w_head, mp["w"], *mp["pools"], mp["hb"], meta["slots"], meta["start"], nm_t,
            meta["n_valid"], mp["trk"], Cb, self.cfg.rms_norm_eps)
        meta["mtp_fill"] = (mids_t, nm_t, out)  # (the step's handle keeps meta: inputs alive until collect)
        self._throttle(pend, out)

    def _collect_prefill_split(self, h: StepHandle) -> list:
        """Plan 1 prefill split: per scheduler group v the greedy token after its chunk (None = idle). Every rank of a
        half that launched reads its step's ids (the wait that keeps the step's inputs alive until it ran); rank 0 of
        each half contributes its groups' ids (+1, 0 = none) to a CPU all_reduce over the launch's gloo world, so every
        rank of both halves gets every group's id (the scheduler is replicated over the launch)."""
        import torch.distributed as dist

        vals = torch.zeros(len(h.groups), dtype=torch.int64)
        if not h.need_ids:  # no one-token prompt ends in this step: the ids are unused (wait for the step only)
            if h.out is not None:
                h.out.cpu()
            h.keep = None
            return [None] * len(h.groups)
        if h.out is not None:
            per_group = h.out.cpu().view(self.world, h.n)[:: self.tp].tolist()  # [dp][1] of this half
            if self.rank == 0:
                for g in range(self.dp):
                    v = g * self.halves + self.half
                    if h.groups[v]:
                        vals[v] = per_group[g][0] + 1
        h.keep = None
        dist.all_reduce(vals)
        return [int(vals[v]) - 1 if h.groups[v] else None for v in range(len(h.groups))]

    def _l64_slots(self) -> int:
        """The latency layout's pool slots: C1 (1 row, one request at a time, group 0) uses the engine's slot numbers;
        a multi-row profile one latency slot per (group, slot) of the prefill layout + scratch slot 0."""
        e = self.ecfg
        return e.slots if e.l64_rows == 1 else 1 + e.dp * (e.slots - 1)

    def l64_slot(self, g: int, slot: int) -> int:
        """The latency-layout slot of scheduler group g's slot (plan 1 prefill split: g < pgroups; a wave of at most
        l64_rows <= dp requests uses groups 0..l64_rows-1, so the latency pools keep 1 + dp x (slots - 1) slots):
        scratch 0 stays 0."""
        if self.ecfg.l64_rows == 1 or slot == 0:
            return slot
        return 1 + g * (self.ecfg.slots - 1) + (slot - 1)

    def l64_decode_launch(self, batches, fed=None, pend: deque | None = None, src_rows=None,
                          prev=None) -> StepHandle:
        """C1 plan 1 (C2 / C4 plan 1: up to `ecfg.l64_rows` rows): one decode step of the 64-rank latency layout for
        the rows of `batches` (per DP group lists), flattened in group order and padded to the profile's row bucket.
        A row whose (group, slot) was prefilled since its last handoff first takes the request's state from the
        prefill layout into its latency slot (plan 1 prefill split: group g = group g // halves of the source half
        g % halves, ranks [half * world, (half + 1) * world)). fed: (C1) the previous step's
        on-device id; prev + src_rows (multi-row pipelined launch): the tokens gathered on device from `prev`'s ids,
        src_rows[g][i] = the index of group g's row i in prev's group-g batch; else the rows' host tokens. Every rank
        of the launch calls it with the same batches."""
        rows = [(g, r) for g, b in enumerate(batches) for r in b]
        R = self.ecfg.l64_rows
        if not 1 <= len(rows) <= R:
            raise ValueError(f"the latency decode layout runs 1..{R} rows per step, got {len(rows)}")
        B, Cb = self.ecfg.decode_shape(max(len(b) for b in batches), max(r.pos for _, r in rows))
        pend = deque() if pend is None else pend
        for g, row in rows:
            if (g, row.slot) in self._l64_dirty:
                self._l64_dirty.discard((g, row.slot))
                pools = {L: (self.lat[L], self.ik[L], self.ig[L], self.pk[L]) if self.cfg.is_dsa(L)
                         else (self.conv[L], self.ssm[L]) for L in self.layers}
                # plan 6: a paired prefill left the request's state on half 1 (the follow item's group)
                sv = getattr(self, "_l64_src", {}).get((g, row.slot), g)
                half, pg = sv % self.halves, sv // self.halves  # the prefill half and its DP group holding the state
                self.l64.handoff(pools, half * self.world, pg, row.slot, self.l64_slot(g, row.slot), pend)
                if getattr(self, "mtp_pre", None) is not None:  # plan 3: the MTP caches + h_{L-2}
                    self.l64.handoff_mtp(self.mtp_pre["pools"], self.mtp_pre["hb"], half * self.world, pg, row.slot,
                                         self.l64_slot(g, row.slot), pend)
                if getattr(self, "spec", None) is not None:
                    self._spec_new.add(self.l64_slot(g, row.slot))
        if getattr(self, "spec", None) is not None:  # plan 13: one speculative iteration (verify + drafts) of the request
            return self._l64_spec_launch(batches, rows, B, Cb, pend)
        lrows = [(self.l64_slot(g, r.slot), r.pos) for g, r in rows]
        keep: list = []
        fb = None
        if R == 1:
            ids = fed if fed is not None else self._i32([rows[0][1].token])
        elif prev is not None:
            off, o = [], 0  # each group's first row in prev's flattened rows
            for n in prev.groups:
                off.append(o)
                o += n
            idx = tuple(off[g] + j for g in range(len(batches)) for j in src_rows[g]) + (R,) * (R - len(rows))
            fb = (prev.out, self._staged("l64_fb_idx", idx))
            ids = None
        else:
            ids = self._i32([r.token for _, r in rows] + [0] * (R - len(rows)))
        out_ids, margin, ids = self.l64.launch_rows(ids, lrows, pend, keep=keep, fb=fb)
        return StepHandle("decode", out_ids, R, ("l64", ids, pend, margin, keep, fb), ("decode", B, Cb),
                          [len(b) for b in batches], self.l64.last_streams)

    def _l64_spec_launch(self, batches, rows, B, Cb, pend) -> StepHandle:
        """Plan 13 (GLM_MTP=1, C1): one speculative iteration of the row's request (engine/mtp.py `SpecDriver.step`:
        a 4-row verify, real greedy acceptance, the MTP drafts for the next one), run to completion (two host reads).
        A request starts its speculative state at its first decode step after the handoff (KDA slot 0, MTP caches
        zeroed); scratch slot 0 (warm-up, self-tests) restarts every step. -> a handle whose `collect` returns the
        committed ids as ONE list for the row (the scheduler emits them in order)."""
        assert len(rows) == 1, len(rows)
        g, row = rows[0]
        ls = self.l64_slot(g, row.slot)
        p = row.pos + 1
        st = self.spec.state.get(ls)
        if ls in self._spec_new or ls == 0:
            self._spec_new.discard(ls)
            # plan 3 (MTP_PREFILL): a handed-off slot keeps the MTP caches / hidden of its prompt and drafts from them;
            # scratch slot 0 (warm-up, self-tests) restarts zeroed every step and runs the same launches (mtp_first)
            pre = getattr(self, "mtp_pre", None) is not None
            self.spec.start(ls, p, pend, reset_mtp=not pre or ls == 0, hidden=pre)
        elif st is None or st.p != p:
            raise RuntimeError(f"plan 13: latency slot {ls} at committed length {p}, speculative state {st}")
        keep: list = []
        toks = self.spec.step(ls, p, int(row.token), pend, keep=keep)
        return StepHandle("decode", None, 1, ("l64spec", toks), ("decode", B, Cb), [len(b) for b in batches],
                          self.l64.last_streams)

    def decode_launch(self, batches: list[list[DecodeRow]]) -> StepHandle:
        """Enqueue one decode step: per DP group a list of rows (one token each)."""
        if self.l64 is not None:
            return self.l64_decode_launch(batches)
        assert len(batches) == self.dp
        e = self.ecfg
        B, Cb = e.decode_shape(max(len(b) for b in batches), max((r.pos for b in batches for r in b), default=0))
        rows = batches[self.group]
        pad = B - len(rows)
        meta = {"slots": self._staged("slots", tuple(r.slot for r in rows) + (0,) * pad),
                "start": self._i32([r.pos for r in rows] + [0] * pad),
                "n_valid": self._staged("n_valid", (1,) * len(rows) + (0,) * pad), "B": B, "T": 1, "C": Cb}
        meta.update(self._decode_keep(B, [len(b) for b in batches]))
        ids = self._i32([r.token for r in rows] + [0] * pad)
        head_rows = self._staged("rows", tuple(range(B)))
        pend: deque = deque()
        streams = self._compiled("embed", r_embed)(ids, self.w_head, self.cfg.hc_mult)
        self._throttle(pend, streams)
        streams = self._layers(streams, "decode", meta, pend)
        out = self._launch_head(streams, head_rows, pend)
        return StepHandle("decode", out, B, (ids, meta, head_rows, pend), ("decode", B, Cb),
                          [len(b) for b in batches], streams)

    def prefill_step(self, items: list[PrefillItem | None]) -> list[int | None]:
        """One chunk per DP group (None = idle group), launched and read back (see `prefill_launch`)."""
        return self.collect(self.prefill_launch(items))

    def decode_step(self, batches: list[list[DecodeRow]]) -> list[list[int]]:
        """Per DP group a list of rows (one token each). Returns per group the greedy next tokens."""
        return self.collect(self.decode_launch(batches))

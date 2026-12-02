"""gpu-mtp plan 4 stage 3: MTP k = 1 speculative decode on the C 128 engine (EngineConfig.mtp_k = 1).

One ITERATION per launch: for every live request (one PAIR of verify rows; pair i of a DP group = request slot i + 1, a
fixed mapping: waves admit into slots 1..n and only a later wave reuses a slot), whose committed length is c (y = the
token at c - 1) and whose draft d1 is known on device:

  prep     (`r_spec_prep`)  the iteration's rows from the previous iteration's device outputs (or the host's, for the
           first iteration of a wave) gathered by src_idx, masked by the host's live flags (a dead pair: token 0,
           position 0, KDA slots 0, n_valid 0, i.e. scratch slot 0 everywhere), then the embed region
  verify   the 45 layers over B = 2 P rows per group: row 2 i = (y, c - 1), row 2 i + 1 = (d1, c), both in the request's
           DSA slot (all rows' cache writes precede the reads; the selection sees complete pools only, so row 2 i never
           reads position c), the KDA layers in pair mode (`kda.kda_decode_in_place_pair`: row 2 i + 1 continues from
           row 2 i's state, row b's post-row state into kout[b]); the head -> greedy ids g0, g1 (every rank, combined)
  accept   (`r_spec_mtp`, on device, the same launches in both modes) a = use_in ? a_in : [d1 == g0] per pair (real
           greedy acceptance); the step commits toks[:a + 1] with toks = (d1, g1) if a else (g0, g0)
  draft    the MTP layer (checkpoint layers.45, no mHC: x = eh_proj(cat(enorm(emb(tok)), hnorm(h))), y = x +
           DSA(input_layernorm(x)) on its own caches, z = y + MoE(post_attention_layernorm(y)), draft = argmax
           lm_head(shared_head.norm(z))) over the same rows: row 2 i + r at position c - 1 + r with token toks[r] and
           the verify's final normed hidden h (GLM_MTP_H=normed of glm-8k1k-c1-mtp); next draft = row 2 i + a's output
  next     (`r_spec_next`) the next iteration's rows: ids (g_a, d1'), positions + a + 1, KDA slots (kin = kout[2 i + a],
           kout = the request's two other KDA slots), and info = (a, toks) per pair, all-gathered over the world (the
           replicated scheduler reads every group's) one iteration late.

Accept modes (CANDIDATE_CONTRACT "MTP"): "real" (use_in 0) and "synthetic" (use_in 1, a_in = the host's error
diffusion target). Only a's source differs: the same regions, shapes, inputs and state handling run in both modes,
and the host pipelines both identically (the next iteration is launched before this one's info is read).

KDA slots: request slot s owns KDA_RING = 2 KDA slots s, s + (S - 1) (`EngineConfig.kslot`); its prefill writes slot
s (j 0). An iteration reading kall[j] stores row 0's post-row state (the rejected-draft snapshot) into kall[1 - j] and
row 1's (both tokens) back into kall[j] in place (stage 3d; the pair kernel reads its input once, before any store, as
the served in-place kernel does). A rejected draft needs no rollback: the post-row-0 snapshot is the next state. DSA caches (main and MTP):
a rejected position is rewritten by the next iteration (its row 2 i is that position). The MTP caches are zeroed at a
every prefill chunk (`r_mtp_fill`, stage 3c: the MTP prompt prefill) for its positions, and every position an MTP row
reads was written for the request itself (prefill fill, then the iterations' rows), so its drafts depend on the request
alone; drafts change only the acceptance, never a committed token (real mode: every committed token is the verify's
greedy id at its position).

Stage 3c, the prompt-tail pair: with MTP the scheduler prefills prompt[:L - 2] (L >= 3) and a request's first
iteration verifies the pair (prompt[L - 2] at L - 2, prompt[L - 1] at L - 1) with its acceptance fixed to 1 in both
modes (use 1, a_in 1: the "draft" is the prompt's own token); it commits only g1 (the first generated token) and its
MTP row 1 (h_{L - 1}, token g1) gives the first real draft.
"""

from __future__ import annotations

from collections import deque

import torch

from ..ops import common as C
from ..ops import mhc
from . import engine as E

MTP_LAYER = 45
D = 4096


def shard_mtp(ck, rank: int, tp_rank: int, tp: int, world: int) -> dict:
    """This rank's MTP layer (checkpoint layers.45, DeepSeek-V3 style, no mHC): the whole eh_proj [4096, 8192] bf16
    (each rank projects its own sequence-parallel rows), the five norms, the DSA attention on TP shard tp_rank (as the
    main DSA layers) and the MoE over the world (`moe.shard_ffn` with layer 44's placement tables, moe_placement
    MTP_TABLE_LAYER). The head and the embedding are the main model's (`Engine.w_head`)."""
    from ..ops import dsa, moe

    p = f"layers.{MTP_LAYER}."
    eh = ck.raw(p + "eh_proj.weight").to(torch.bfloat16).contiguous()
    assert tuple(eh.shape) == (D, 2 * D), tuple(eh.shape)

    def norm(name):
        return ck.raw(p + name + ".weight").to(torch.bfloat16).contiguous()

    return {"eh": eh, "enorm": norm("enorm"), "hnorm": norm("hnorm"), "in_norm": norm("input_layernorm"),
            "post_norm": norm("post_attention_layernorm"), "head_norm": norm("shared_head.norm"),
            "attn": dsa.shard_dsa(ck, MTP_LAYER, tp_rank, tp),
            "ffn": moe.shard_ffn(ck, MTP_LAYER, rank, world, views=False, moe=True)}


# ------------------------------------------------------------------------------------------- pure helpers (CPU-tested)


def accept_toks(vids, g, a_in, use_in):
    """Device acceptance of P pairs: vids / g [2 P] int32 (the verify's ids (y, d1) and greedy ids (g0, g1) per pair),
    a_in [P] int32, use_in [P] (or [1]) int32 -> (a [P] int32, toks [2 P] int32: (d1, g1) where a = 1, (g0, g0) where a = 0)."""
    P = vids.shape[0] // 2
    v = vids.view(P, 2)
    gg = g.view(P, 2)
    m = (v[:, 1] == gg[:, 0]).to(torch.int32)
    a = torch.where(use_in > 0, a_in, m)
    on = a > 0
    t0 = torch.where(on, v[:, 1], gg[:, 0])
    t1 = torch.where(on, gg[:, 1], gg[:, 0])
    return a, torch.stack([t0, t1], 1).reshape(2 * P)


def next_state(a, toks, g, d, st, kout, kall):
    """The next iteration's device rows of P pairs after acceptance a [P]: ids (g_a, d_a) (g / d [2 P]: the verify's and
    the MTP layer's greedy ids), positions st + a + 1, kin = kout[2 i + a] (both rows), kout = the KDA slots of
    kall [P, R] at (j + 1, j + 2) mod R after kin = kall[j] (R = KDA_RING = 2: (the other slot, kin itself: the
    accepted state in place)); info [3 P] = (a, toks[2 i], toks[2 i + 1]) per pair."""
    P = a.shape[0]
    R = kall.shape[1]
    i32 = torch.int32
    ar = torch.arange(P, dtype=i32, device=a.device)
    sel = (2 * ar + a).long()
    ga = g.index_select(0, sel)
    da = d.index_select(0, sel)
    vids_n = torch.stack([ga, da], 1).reshape(2 * P)
    inc = (a + 1).to(st.dtype)
    st_n = st + torch.stack([inc, inc], 1).reshape(2 * P)
    kin = kout.index_select(0, sel)  # [P]
    ar_r = torch.arange(R, dtype=i32, device=a.device).view(1, R)
    # kin's index in kall (dead pairs: every slot 0 -> the sum of all indices, clamped; their slots are 0 whatever j)
    j = torch.clamp(((kall == kin.view(P, 1)).to(i32) * ar_r).sum(1), 0, R - 1)
    j1 = torch.where(j == R - 1, torch.zeros_like(j), j + 1)
    j2 = torch.where(j1 == R - 1, torch.zeros_like(j1), j1 + 1)
    o1 = kall.gather(1, j1.long().view(P, 1))
    o2 = kall.gather(1, j2.long().view(P, 1))
    kin_n = torch.stack([kin, kin], 1).reshape(2 * P)
    kout_n = torch.cat([o1, o2], 1).reshape(2 * P)
    tv = toks.view(P, 2)
    info = torch.stack([a, tv[:, 0], tv[:, 1]], 1).reshape(3 * P).to(i32)
    return vids_n, st_n, kin_n, kout_n, info


def host_kslots(kall: tuple, kj: int, a: int) -> tuple[int, tuple[int, int]]:
    """Host mirror of `next_state`'s KDA rotation for one pair: the current slot index kj (into kall, R = len(kall)),
    the outputs of the iteration are kall[(kj + 1) % R], kall[(kj + 2) % R] (R 2: the other slot, then kj itself);
    -> (the next kj = (kj + 1 + a) % R, the next iteration's kout)."""
    R = len(kall)
    o = ((kj + 1) % R, (kj + 2) % R)
    nj = o[a]
    return nj, (kall[(nj + 1) % R], kall[(nj + 2) % R])


# ------------------------------------------------------------------------------------------- regions


def r_spec_prep(vids, st, kin, kout, src_idx, live, w_head, hc: int, cmax: int):
    """The iteration's rows: the source rows (the previous iteration's device outputs, or the host's) gathered by
    src_idx [B], dead rows (live 0) zeroed, positions >= cmax masked (n_valid 0, clamped) -> (streams (the embed
    region's), vids, st (unclamped), stc (clamped), nv, kin, kout), every one [B] int32 but streams."""
    i = src_idx.long()
    on = live > 0
    z = torch.zeros_like(live)
    vids = torch.where(on, vids.index_select(0, i), z)
    st = torch.where(on, st.index_select(0, i), z)
    kin = torch.where(on, kin.index_select(0, i), z)
    kout = torch.where(on, kout.index_select(0, i), z)
    nv = (on & (st < cmax)).to(torch.int32)
    stc = torch.clamp(st, 0, cmax - 1)
    return E.r_embed(vids, w_head, hc), vids, st, stc, nv, kin, kout


def r_spec_mtp(vids, g_all, gidx, stc, nv, slots, a_in, use_in, streams, w_head, wm, lat, ik, ig, pk, B: int, Cb: int,
               eps: float, impl: str, keep_all=None):
    """Acceptance + the MTP layer over the verify's B rows of this rank's group -> (local max values, local ids (this
    vocab shard's argmax of the MTP head), a [P], toks [B])."""
    from ..ops import dsa

    g = g_all.index_select(0, gidx.long())
    a, toks = accept_toks(vids, g, a_in, use_in)
    bf = torch.bfloat16
    e = E._rs(mhc.embed_partial(toks, w_head), "tp")  # this rank's rows (one nonzero shard per token: exact)
    h = mhc.final_hidden(streams, w_head)  # the verify's final normed hidden of this rank's rows
    xin = torch.cat([C.rms_norm(e, wm["enorm"], eps), C.rms_norm(h, wm["hnorm"], eps)], -1)
    x = torch.nn.functional.linear(xin, wm["eh"])
    hg = E._ag(C.rms_norm(x, wm["in_norm"], eps), "tp")
    part = dsa.dsa_forward(hg.view(B, 1, D), wm["attn"], lat, ik, ig, slots, stc, nv, Cb, pk=pk)
    y = (x.float() + E._rs(part.reshape(B, D), "tp")).to(bf)
    f = E._ffn_core(C.rms_norm(y, wm["post_norm"], eps), wm, impl, keep_all=keep_all)
    z = (y.float() + f).to(bf)
    hz = E._ag(C.rms_norm(z, wm["head_norm"], eps), "tp")
    vals, ids = mhc.local_argmax(mhc.lm_head_logits(hz, w_head), w_head)
    return vals, ids, a, toks


def r_spec_next(vals, ids, a, toks, g_all, gidx, st, kout, kall):
    """The MTP head's combine, then the next iteration's rows and the pairs' info all-gathered over the world ->
    (vids, st, kin, kout [B], info_all [world * 3 P])."""
    gi = gidx.long()
    d = E.r_combine(vals, ids).index_select(0, gi)
    g = g_all.index_select(0, gi)
    vids_n, st_n, kin_n, kout_n, info = next_state(a, toks, g, d, st, kout, kall)
    return vids_n, st_n, kin_n, kout_n, E._ag(info, "world")


def r_mtp_fill(streams, ids_next, w_head, wm, lat, ik, ig, pk, slots, start, n_valid, Cb: int, eps: float):
    """Stage 3c (the MTP prompt prefill): after a prefill chunk's 45 layers, the MTP layer's cached projections of
    every chunk row t (position start + t): x = eh_proj(cat(enorm(emb(ids_next[t])), hnorm(h_t))) with ids_next[t] the
    token at position start + t + 1 (the chunk's next ids; the last row: `PrefillItem.nxt`) and h_t the main model's
    final normed hidden (this rank's own rows), then input_layernorm(x) -> the DSA latent (kv_a + norm), indexer key
    (wk + k_norm) and compression gate written at the row's position, and the pooled keys over [:Cb] stored (as the
    main DSA layers' prefill). The MTP attention output / MoE / head over the prompt feed nothing the decode reads.
    The same ops as the decode MTP pass (`r_spec_mtp`) up to the cache writes. -> a tiny output to wait on."""
    from ..ops import dsa

    w = wm["attn"]
    T = ids_next.shape[0]
    h = mhc.final_hidden(streams, w_head)
    e = E._rs(mhc.embed_partial(ids_next, w_head), "tp")
    xin = torch.cat([C.rms_norm(e, wm["enorm"], eps), C.rms_norm(h, wm["hnorm"], eps)], -1)
    x = torch.nn.functional.linear(xin, wm["eh"])
    hg = E._ag(C.rms_norm(x, wm["in_norm"], eps), "tp")  # [T, D]
    latent = dsa._rms(dsa.lin(hg, w["kv_a"]), w["kv_a_norm"])
    kg = torch.nn.functional.linear(hg, w["idx_kg"])
    k_i = dsa._layer_norm(kg[:, :dsa.IDX_DIM], w["idx_kn_w"], w["idx_kn_b"])
    g_i = kg[:, dsa.IDX_DIM:]
    dsa.cache_write(lat, slots, start, n_valid, latent.view(1, T, -1))
    dsa.cache_write(ik, slots, start, n_valid, k_i.view(1, T, dsa.IDX_DIM))
    dsa.cache_write(ig, slots, start, n_valid, g_i.view(1, T, dsa.IDX_DIM))
    ws = torch.where(n_valid > 0, slots, torch.zeros_like(slots))
    pkc = dsa.pool_keys(dsa.read_ctx(ik, slots, Cb), dsa.read_ctx(ig, slots, Cb), w["idx_ape"])
    jj = torch.arange(Cb // dsa.KPOOL, device=pkc.device, dtype=torch.int32)[None, :]
    dsa.pk_write(pk, ws, jj, pkc)
    return pkc[0:1, 0, 0:1].float()


def mtp_fill(eng, streams, mine, T: int, Cb: int, meta: dict, pend) -> None:
    """Launch `r_mtp_fill` for a prefill step (every rank; `mine` = this group's PrefillItem or None)."""
    if mine is None:
        nxt = [0] * T
    else:
        ids = list(mine.ids)
        nxt = ids[1:] + [int(getattr(mine, "nxt", 0) or 0)] + [0] * (T - len(ids))
    out = eng._compiled("mtp_fill", r_mtp_fill)(streams, eng._i32(nxt), eng.w_head, eng.wm, *eng.mpools,
                                                meta["slots"], meta["start"], meta["n_valid"], Cb,
                                                eng.cfg.rms_norm_eps)
    eng._throttle(pend, out)


# ------------------------------------------------------------------------------------------- engine side


class SpecHandle:
    """A launched iteration: its next-state device rows (vids, st, kin, kout), the world-gathered info, the inputs kept
    alive until it is read (NOTES "Slot-reset race"), its throttle deque (carried into the next iteration)."""

    __slots__ = ("kind", "state", "info", "B", "P", "shape", "keep", "pend", "streams", "g_all", "read")

    def __init__(self, state, info, B, shape, keep, pend, streams, g_all):
        self.kind, self.state, self.info, self.B, self.P = "spec", state, info, B, B // 2
        self.shape, self.keep, self.pend, self.streams, self.g_all = shape, keep, pend, streams, g_all
        self.read = False


def load(eng, ck) -> None:
    """Engine construction (mtp_k 1): the MTP layer's weights (its DSA caches: `alloc_pools`, with the main pools)."""
    from ..ops import moe

    eng.wm = C.to_device(shard_mtp(ck, eng.rank, eng.tp_rank, eng.tp, eng.world), eng.dev)
    moe.decode_views(eng.wm["ffn"])


def alloc_pools(eng) -> tuple:
    """The MTP layer's DSA caches (one slot per request slot): (latent, indexer key, gate, pooled keys)."""
    from ..ops import dsa

    c, e = eng.cfg, eng.ecfg
    z = lambda d: torch.zeros(e.slots, e.cmax, d, dtype=torch.bfloat16, device=eng.dev)  # noqa: E731
    return (z(c.kv_lora_rank), z(c.idx_head_dim), z(c.idx_head_dim), dsa.new_pk(e.slots, e.cmax, eng.dev))


def spec_launch(eng, plan, prev: SpecHandle | None = None) -> SpecHandle:
    """Enqueue one iteration of a scheduler spec plan (`ReplicaScheduler.plan_spec*`; plan.spec: B, Cb, per group the
    pairs' live flags, DSA slots, KDA slot triples and synthetic targets; fresh: the host rows per group). prev: the
    in-flight iteration whose device outputs feed this one (None: plan.spec["fresh"] rows)."""
    e = eng.ecfg
    sp = plan.spec
    B, Cb = plan.shape[1], plan.shape[2]
    P = B // 2
    g = eng.group
    live = sp["live"][g]  # [P] 0/1
    slots = sp["slots"][g]  # [P] request slots (0 = dead)
    kall = sp["kall"][g]  # [P] (KDA_RING KDA slots)
    live_rows = tuple(v for x in live for v in (x, x))
    keep: list = []
    if prev is None:
        rows = sp["fresh"][g]  # [P] (c - 1, y, d1, kj) per pair (dead: zeros)
        vids = eng._i32([v for (c1, y, d1, kj) in rows for v in (y, d1)])
        st = eng._i32([v for (c1, y, d1, kj) in rows for v in (c1, c1 + 1)])
        kin = eng._i32([kall[i][rows[i][3]] for i in range(P) for _ in (0, 1)])
        kout = eng._i32([kall[i][(rows[i][3] + r) % len(kall[i])] for i in range(P) for r in (1, 2)])
        src = (vids, st, kin, kout)
        src_idx = eng._staged(("spec_src", B), tuple(range(B)))
        pend: deque = deque()
    else:
        assert not prev.read and prev.B >= B, (prev.read, prev.B, B)
        src = prev.state
        src_idx = eng._staged(("spec_src", B), tuple(range(B)))
        pend = prev.pend
    live_t = eng._staged(("spec_live", B), live_rows)
    streams, vids, st, stc, nv, kin, kout = eng._compiled("spec_prep", r_spec_prep)(
        *src, src_idx, live_t, eng.w_head, eng.cfg.hc_mult, e.cmax)
    eng._throttle(pend, streams)
    meta = {"slots": eng._staged(("spec_slots", B), tuple(s for s in slots for _ in (0, 1))), "start": stc,
            "n_valid": nv, "B": B, "T": 1, "C": Cb, "kslots": (kin, kout)}
    if E.PAD_ROWS_MASKED:
        meta["keep_all"] = eng._valid_rows(("spec_keep", B), tuple(sp["live"]), lambda: torch.tensor(
            [x for grp in sp["live"] for x in grp for _ in (0, 1)], dtype=torch.float32))
    streams = eng._layers(streams, "decode", meta, pend)
    head_rows = eng._staged("rows", tuple(range(B)))
    g_all = eng._launch_head(streams, head_rows, pend)
    gidx = eng._staged(("spec_gidx", B), tuple(g * eng.tp * B + j for j in range(B)))
    a_in = eng._i32(list(sp["a_in"][g]))  # uploaded every iteration in both modes (zeros in the real mode)
    use_in = eng._staged(("spec_use", B), tuple(sp["use"][g]))  # [P] per pair: 1 = a from a_in
    vals, ids, a, toks = eng._compiled("spec_mtp", r_spec_mtp)(
        vids, g_all, gidx, stc, nv, meta["slots"], a_in, use_in, streams, eng.w_head, eng.wm, *eng.mpools, B, Cb,
        eng.cfg.rms_norm_eps, e.ffn_impl, meta.get("keep_all"))
    eng._throttle(pend, vals)
    kall_t = eng._staged(("spec_kall", B), tuple(tuple(t) for t in kall))  # [P, KDA_RING]
    nxt = eng._compiled("spec_next", r_spec_next)(vals, ids, a, toks, g_all, gidx, st, kout, kall_t)
    eng._throttle(pend, nxt[0])
    keep += [src, src_idx, live_t, meta, head_rows, gidx, a_in, use_in, kall_t, vids, stc, nv, kin, kout, a, toks]
    return SpecHandle(nxt[:4], nxt[4], B, ("spec", B, Cb), keep, pend, streams, g_all)


def spec_read(eng, h: SpecHandle) -> list[list[tuple[int, int, int]]]:
    """Read a launched iteration's info: per DP group, per pair, (a, tok0, tok1)."""
    info = h.info.cpu().view(eng.world, 3 * h.P)[:: eng.tp].tolist()
    h.read = True
    h.keep = None
    return [[tuple(int(v) for v in grp[3 * i:3 * i + 3]) for i in range(h.P)] for grp in info]

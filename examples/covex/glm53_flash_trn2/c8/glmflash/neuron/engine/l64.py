"""C1 plan 1 stage 2: the 64-rank LATENCY decode step (design: glm-8k1k-i15 plan 28), decode only. Served by profile C1
at 1 row (stage 3) and, C2 / C4 plan 1, by profiles C2 / C4 at a fixed bucket of 2 / 4 rows (`launch_rows`: padding
rows on scratch slot 0 with n_valid 0; R <= 16 rows supported by the kernels).

Row isolation (C2 / C4 plan 1): no op reduces across rows. The router, the mHC kernels, KDA and DSA are row-wise; the
MoE items are (row, expert) pairs whose other rows' routing weight is 0 (their contribution is an exact +0.0) and row r's
8 items + the shared slice sit at the same item positions / LNC programs (8 r + k is even iff k is) for every r and R;
the cross-rank sums are AG + a local fixed-order sum per element. The self-test `l64_rows` checks every row bitwise
against the same row decoded alone.

One replica over all 64 ranks, the residual streams REPLICATED on every rank (every rank holds the 4 mHC streams of
every row), so the mHC kernels, the router and the DSA front run redundantly on every rank and need no collective:

  embed   vocab-parallel over 64 shards: partial rows -> AG(world) -> sum (one nonzero shard per token: exact)
  layer   hc_pre_norm -> attention over 2 heads per rank (TP32: rank r holds the heads of TP32 rank r % 32; ranks 32..63
          compute the same partial again and are left out of the sum) -> AG(world) of the fp32 partial [R, 4096] and a
          local fp32 sum over ranks 0..31 in rank order -> hc_post_pre_norm -> FFN partial -> AG(world) + local fp32 sum
          over all 64 ranks -> hc_post_cf
          KDA: the fused decode kernel at Hl 2 (in place, stage A; ops/kda_hl2.py). DSA: `dsa.dsa_forward` on the TP32
          shard (the indexer front and the latent caches replicated: every rank writes the same caches).
          MoE: at 1 row the router fused into the packed slice kernel (ROUTE "fused": bf16 matmul logits with fp32
          PSUM, as the engine's decode routing kernel); otherwise router (fp32 logits from the bf16 gate, sigmoid
          top-8) -> 8R (row, expert) items + the shared expert's slice -> the packed k-64 slice kernel (rank r holds features [32 r, 32 r + 32) of every expert and of the
          shared expert; ops/moe_slice_nki.py). Dense FFN (layers 0-2): rank r's 192 features [192 r, 192 r + 192) of
          the 12288 as 6 packed 32-feature slices, routing weight 1.
  head    final mix + norm, vocab-parallel lm_head over 64 shards, local (max, id) -> AG(world) -> combine (max value,
          lowest id); every rank gets the same greedy ids (and the global top-1 / top-2 logit margin).
Exactly two AG + fixed-order sums per layer (90 per step) + embed + head. Every rank computes bitwise the same sums
(same NEFF, same gathered inputs): no reduction order depends on rank, bucket or batch mates.
C4 plan 2 (GLM_L64_SUM=ar, the default; R > 1 rows): each of the 90 layer sums is instead ONE fp32 all_reduce(world)
of the partial laid out column-block-major [128, R, 32] (`_rsum`; the attention sites zero ranks 32..63 first): the collective's order per
element depends on its column only, so rows stay bitwise independent of position / mates / R and every rank gets the
same sum (j7); the self-test `l64_ar` checks it at startup. R 1, the embed and the head keep AG + local sums.

Regions: embed, the decode blocks of `decode_blocks.segments` (K K K, D K K K x 10, D K: 15 launches; one NEFF per
pattern and context bucket), head: 17 launches per step.
"""

from __future__ import annotations

import os
import time
from collections import deque

import torch

from .. import runtime as rt
from ..ops import common as C
from ..ops import mhc

WORLD = 64
TP = 32  # attention heads: 2 per rank
D = 4096
_W = {}
_LAG = 8  # j5: 12 (the engine's) overflowed the NRT execution queue (63) in the device-chained loop
DSA_ISO = True  # C2 / C4 plan 1: rows > 1 attend with ops/dsa_decode_iso (False: the production kernel, j13)
SUM = os.environ.get("GLM_L64_SUM", "ar")  # C4 plan 2: the cross-rank sums at R > 1 rows: "ar" (default) = one fp32
#   all_reduce(world) of the partial in the column-block-major layout [128, R, 32] (`_rsum`); "ar_col" the same on the
#   column-major [4096, R]; "ag" = AG(world) + a local fixed-order sum (`_gsum`, before plan 2). R 1 always AG + local
#   sums (unchanged NEFFs). j7 (64 ranks): both AR layouts rank-equal, deterministic, rows bitwise independent of
#   position / mates / R (row-major [R, 4096] is not). Composed rows step (j8 / j9, ctx ~8700, chained) R 2 / 4 / 8:
#   ag 16.99 / 22.32 / 31.88 ms, ar 16.00 / 19.51 / 25.45, ar_col 19.87 / 23.19 / 28.67 (its [4096, R] transposes of
#   R-element rows cost more than the collective saves), ar_row 14.79 / 18.58 / 25.33.
#   "ar_row": DIAGNOSTIC ONLY (the layout-copy-free floor): row-position dependent (j7), so the startup self-test l64_ar
#   fails it: never served.
assert SUM in ("ag", "ar", "ar_col", "ar_row"), SUM
ROUTE = "fused"  # MoE routing at R 1: "fused" = the router inside the packed slice kernel (`moe_route_slice64_tkg`);
#                 "torch" = the torch router (fp32 logits from the bf16 gate) + item glue + the packed kernel


def _ag(t):
    """AG(world) along dim 0. Test hook (_W["fake"], CPU dry runs): every rank's copy is this rank's tensor."""
    if _W.get("fake"):
        return t.unsqueeze(0).expand(WORLD, *t.shape).reshape(WORLD * t.shape[0], *t.shape[1:])
    import torch.distributed._functional_collectives as fc

    return fc.all_gather_tensor(t.contiguous(), 0, _W["world"])


def _gsum(part, n: int = WORLD):
    """AG(world) of this rank's fp32 partial [R, D], then the sum over ranks 0..n-1 (local, every rank the same)."""
    R = part.shape[0]
    return _ag(part).view(WORLD, R, -1)[:n].sum(0)


def _ar_layout(part):
    """[R, D] -> the all_reduce buffer: "ar" [128, R, 32] (element (r, d) at (d // 32, r, d % 32)), "ar_col" [D, R] (at
    (d, r)). Every split of the buffer into <= 128 (ar_col: <= 4096) equal power-of-2 chunks holds whole column blocks
    (columns) of every row, so the collective's per-element reduction order depends on the column only (never on the
    row's position, its batch mates or R)."""
    R = part.shape[0]
    if SUM == "ar_col":
        return part.t().contiguous()
    if SUM == "ar_row":
        return part.contiguous()
    return part.reshape(R, D // 32, 32).permute(1, 0, 2).contiguous()


def _ar_unlayout(x, R: int):
    if SUM == "ar_col":
        return x.t().contiguous()
    if SUM == "ar_row":
        return x
    return x.permute(1, 0, 2).reshape(R, D)


def _rsum(part, n: int, tpm):
    """C4 plan 2 (R > 1, SUM "ar*"): the sum of the fp32 partial [R, D] over ranks 0..n-1 as ONE fp32 all_reduce(world)
    of the column-block-major buffer (`_ar_layout`); n < WORLD (attention, TP32: ranks 32..63 recompute ranks 0..31's
    partial): those ranks contribute an exact 0 (tpm [1] fp32: 1.0 on ranks < TP, else 0.0). Every rank receives the
    same sum (job 1: rank-equal, rows bitwise independent of position, mates and R). Test hook (_W["fake"]): as `_gsum`'s
    (every rank's copy is this rank's partial) -> n x part."""
    R = part.shape[0]
    if _W.get("fake"):
        return _ar_unlayout(_ar_layout(part), R) * n
    import torch.distributed._functional_collectives as fc

    x = _ar_layout(part)
    if n < WORLD:
        x = torch.where(tpm > 0, x, torch.zeros((), dtype=x.dtype, device=x.device))
    return _ar_unlayout(fc.all_reduce(x, "sum", _W["world"]), R)


def _xsum(part, n: int = WORLD, tpm=None):
    """A layer's cross-rank sum: AG + local sum (tpm None: R 1, or SUM "ag") or the all_reduce form (`_rsum`)."""
    return _gsum(part, n) if tpm is None else _rsum(part, n, tpm)


def _ffn_partial(hn, w):
    from ..ops import moe_slice as MS

    if "gate" in w and ROUTE == "fused" and hn.shape[0] == 1:  # MoE, 1 row: router + slices in one kernel
        return MS.route_slice64_partial(hn, w["gkp"], w["bias"], w["tab"])
    if "gate" in w:  # MoE: router (exact fp32 logits) -> items -> packed slice kernel
        E = w["gate"].shape[0]
        wts, ids = MS.route(hn, w["gate"], w["bias"], "bf16cast")
        it, af = MS.pair_items(wts, ids, E, E + 1)
    else:  # dense: this rank's 6 feature slices, weight 1
        NI = w["tab"].shape[0]
        it = torch.arange(NI, device=hn.device)
        af = torch.ones(NI, hn.shape[0], dtype=torch.float32, device=hn.device)
    return MS.sum_parts64(MS._SLICE64_K[MS.PROGS](*MS.kernel64_args(hn, w["tab"], it, af)))


def _ffn(streams, y, cf, w, mix, eps, tpm=None):
    s2, hn, cf2 = mhc.hc_post_pre_norm(y, streams, cf, w["hc"]["ffn"], w["hc"]["post_norm"], eps, mix_dtype=mix)
    return mhc.hc_post_cf(_xsum(_ffn_partial(hn, w["ffn"]), WORLD, tpm), s2, cf2)


def _kda(streams, w, conv, ssm, slots, mix, eps, tpm=None):
    from ..ops import kda
    from ..ops.kda_hl2 import ip_kernel

    h, cf = mhc.hc_pre_norm(streams, w["hc"]["attn"], w["hc"]["in_norm"], eps, mix_dtype=mix)
    parts, _yq, _yx = ip_kernel()[kda.DECODE_PROGS](*kda.decode_fused_args(h, w["attn"], conv, ssm, slots))
    return _xsum(kda.sum_parts(parts), TP, tpm), cf  # CONTRACT (in place): nothing below reads conv / ssm


def _dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, Cb, mix, eps, tpm=None):
    from ..ops import dsa

    h, cf = mhc.hc_pre_norm(streams, w["hc"]["attn"], w["hc"]["in_norm"], eps, mix_dtype=mix)
    B = h.shape[0]
    kern = None
    if B > 1 and DSA_ISO:  # C2 / C4 plan 1: the row-position-independent attention kernel (ops/dsa_decode_iso.py)
        from ..ops.dsa_decode_iso import kernel

        kern = kernel()
    part = dsa.dsa_forward(h.view(B, 1, -1), w["attn"], lat, ik, ig, slots, start, n_valid, Cb, pk=pk,
                           decode_kernel=kern)
    return _xsum(part.reshape(B, -1), TP, tpm), cf


def r_block(pattern, streams, ws, pools, slots, start, n_valid, Cb, mix, eps, tpm=None):
    """One decode block. tpm (C4 plan 2: R > 1 and SUM "ar*"): this rank's [1] fp32 TP mask -> the all_reduce sums;
    None -> AG + local sums (R 1: the same graph as before plan 2)."""
    for kind, w, p in zip(pattern, ws, pools):
        if kind == "D":
            y, cf = _dsa(streams, w, *p, slots, start, n_valid, Cb, mix, eps, tpm)
        else:
            y, cf = _kda(streams, w, *p, slots, mix, eps, tpm)
        streams = _ffn(streams, y, cf, w, mix, eps, tpm)
    return streams


def r_embed(ids, w_head, hc: int):
    x = _gsum(mhc.embed_partial(ids, w_head).float()).to(torch.bfloat16)  # one nonzero shard per token: exact
    return x.unsqueeze(1).expand(-1, hc, -1).contiguous()


def r_head(streams, w_head):
    """-> (greedy ids [R] int32, global top-1 minus top-2 logit [R] fp32)."""
    lg = mhc.lm_head_logits(mhc.final_hidden(streams, w_head), w_head)
    v, i = mhc.local_argmax(lg, w_head)
    t2 = torch.topk(lg, 2, dim=-1).values  # [R, 2]
    R = v.shape[0]
    vals = _ag(torch.cat([v.view(1, R), t2.t()], 0)).view(WORLD, 3, R)
    ids = _ag(i.view(1, R))
    out = mhc.combine_argmax(vals[:, 0], ids)
    top = torch.topk(vals[:, 1:].permute(2, 0, 1).reshape(R, -1), 2, dim=-1).values
    return out, top[:, 0] - top[:, 1]


# ------------------------------------------------------------------------------------------- handoff
def _allsum(t):
    """all_reduce(sum) over the launch's world: every element has at most one nonzero contribution (exact)."""
    if _W.get("fake"):
        return t
    import torch.distributed._functional_collectives as fc

    return fc.all_reduce(t.contiguous(), "sum", _W["world"])


def r_handoff_kda(conv_p, ssm_p, slot_p, own8, conv_l, ssm_l, slot_l, h_t, h_heads, h_conv):
    """The request's KDA state of one layer from the prefill layout (TP8: the owner rank t of the request's group holds
    heads 8t..8t+7 in its pools at slot_p) into this rank's latency-layout pools at slot_l (its 2 heads). own8 [8]:
    1.0 at this rank's TP rank within the request's group of the source half, else 0 (one source per element)."""
    c = conv_p[slot_p]  # [1, 3, 3072] bf16
    s = ssm_p[slot_p]  # [1, 8, 128, 128] fp32
    zc = torch.zeros((), dtype=c.dtype, device=c.device)
    zs = torch.zeros((), dtype=s.dtype, device=s.device)
    fc = _allsum(torch.where(own8.view(8, 1, 1) > 0, c, zc))  # [8, 3, 3072]
    fs = _allsum(torch.where(own8.view(8, 1, 1, 1) > 0, s, zs))  # [8, 8, 128, 128]
    conv_l[slot_l] = fc.index_select(0, h_t).index_select(2, h_conv)
    ssm_l[slot_l] = fs.reshape(64, 128, 128).index_select(0, h_heads).unsqueeze(0)
    return conv_l[slot_l][0:1, 0, 0:1]  # a tiny output to wait on


def r_handoff_dsa(lat_p, ik_p, ig_p, pk_p, slot_p, src, lat_l, ik_l, ig_l, pk_l, slot_l):
    """The request's DSA caches of one layer (replicated in the source group) from one source rank (src [1] 1.0 there,
    else 0) to every rank's latency-layout caches at slot_l."""
    outs = []
    for p_, l_ in ((lat_p, lat_l), (ik_p, ik_l), (ig_p, ig_l), (pk_p, pk_l)):
        v = p_[slot_p]
        z = torch.zeros((), dtype=v.dtype, device=v.device)
        l_[slot_l] = _allsum(torch.where(src.view(1, 1, 1) > 0, v, z))
        outs.append(l_[slot_l][0:1, 0, 0:1].float())
    return outs[0]


# ------------------------------------------------------------------------------------------- weights
def _slice64(ck, prefix: str, i0: int):
    """The packed k-64 row of features [i0, i0 + 32) of the MLP at `prefix` (gate/up rows, down columns read as
    slices: no full-tensor dequantization)."""
    from ..ops import moe_slice as MS
    from ..ops.common import Fp8W, to_trn_e4m3

    def part(name, rows):
        full = ck.full_name(prefix + name + ".weight")
        h = ck._handle(ck.index[full])
        sl = h.get_slice(full)
        w = sl[i0:i0 + 32] if rows else sl[:, i0:i0 + 32]
        s = ck.raw(prefix + name + ".weight_scale_inv").float()
        ib = i0 // 128
        s = s[ib:ib + 1] if rows else s[:, ib:ib + 1]
        return to_trn_e4m3(Fp8W(w.contiguous(), s.contiguous()))

    return MS.slice64_layout(part("gate_proj", True), part("up_proj", True), part("down_proj", False), 0)


def shard_ffn64(ck, cfg, L: int, rank: int) -> dict:
    """Rank `rank`'s FFN of layer L for the latency layout: MoE -> {tab [E + 2, 128 * ROWB] uint8 (row e: expert e's
    slice `rank`; row E: the shared expert's slice; row E + 1: a zero-affinity pad row = the shared row), gate bf16,
    bias fp32}; dense -> {tab [6, ...]} (features [192 rank, 192 rank + 192))."""
    from ..ops import moe_slice as MS

    p = f"layers.{L}.mlp."
    if not cfg.is_moe(L):
        n = cfg.intermediate_size // WORLD
        return {"tab": MS.stack64([_slice64(ck, p, rank * n + 32 * q) for q in range(n // 32)])}
    i0 = rank * 32
    rows = [_slice64(ck, p + f"experts.{e}.", i0) for e in range(cfg.num_experts)]
    sh = _slice64(ck, p + "shared_experts.", i0)
    gate = ck.raw(p + "gate.weight").to(torch.bfloat16).contiguous()
    return {"tab": MS.stack64(rows + [sh, sh]), "gate": gate, "gkp": MS.gate_kp(gate),
            "bias": ck.raw(p + "gate.e_score_correction_bias").float().contiguous()}


def _tree_bytes(x) -> int:
    if isinstance(x, torch.Tensor):  # every tensor counts (this engine stores no shared views)
        return x.numel() * x.element_size()
    if isinstance(x, dict):
        return sum(_tree_bytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(_tree_bytes(v) for v in x)
    return 0


class L64Decode:
    """One rank of the 64-rank latency replica (decode only): owned by the rank's `Engine` (decode_layout "l64"),
    or built alone by the stage-2 probe. Every rank calls the same methods in the same order."""

    def __init__(self, rank: int, world: int, slots: int = 8, cmax: int = 9216, layers=None, log=print,
                 buckets=(2048, 4096, 8704, 9216), hc: dict | None = None):
        import torch.distributed as dist

        from ...reference.config import TextConfig
        from ...reference.weights import Checkpoint
        from ..ops import dsa, kda
        from ..ops.kda_hl2 import ip_kernel

        assert world == WORLD or _W.get("fake"), world
        self.rank, self.log, self.S, self.cmax, self.buckets = rank, log, slots, cmax, buckets
        _W["world"] = dist.group.WORLD if dist.is_initialized() else None
        self.cfg = cfg = TextConfig.from_model_dir()
        self.dev = rt.device(0)
        self.layers = list(range(cfg.num_hidden_layers)) if layers is None else list(layers)
        ip_kernel()  # build the nki.jit kernel outside any traced region
        if DSA_ISO:
            from ..ops.dsa_decode_iso import kernel as dsa_iso_kernel

            dsa_iso_kernel()
        ck = Checkpoint(cfg.model_dir)
        a = rank % TP
        t0 = time.time()
        self.w, self.bytes = {}, {"attn": 0, "ffn": 0, "mhc": 0, "head": 0, "pools": 0}
        for L in self.layers:
            att = (dsa.shard_dsa if cfg.is_dsa(L) else kda.shard_kda)(ck, L, a, TP)
            if not cfg.is_dsa(L):  # decode reads only the fused kernel's layouts: drop the prefill / torch originals
                for k in ("w_in", "o_proj", "f_b", "g_b", "conv"):
                    att.pop(k, None)
            w = {"hc": hc[L] if hc is not None else C.to_device(mhc.shard_hc(ck, L), self.dev),  # shared mHC
                 "attn": C.to_device(att, self.dev),
                 "ffn": C.to_device(shard_ffn64(ck, cfg, L, rank), self.dev)}
            for k in ("attn", "ffn"):
                self.bytes[k] += _tree_bytes(w[k])
            self.bytes["mhc"] += 0 if hc is not None else _tree_bytes(w["hc"])
            self.w[L] = w
        self.w_head = C.to_device(mhc.shard_head(ck, rank, WORLD, cfg.vocab_size), self.dev)
        self.bytes["head"] = _tree_bytes(self.w_head)
        self.load_s = time.time() - t0
        self.pools = {}
        for L in self.layers:
            if cfg.is_dsa(L):
                c = dsa.new_cache(slots, cmax, self.dev, pooled=True)
                self.pools[L] = (c["lat"], c["ik"], c["ig"], c["pk"])
            else:
                Hl = cfg.kda_heads // TP
                self.pools[L] = (torch.zeros(slots, cfg.kda_conv - 1, 3 * Hl * cfg.kda_head_dim, dtype=torch.bfloat16,
                                             device=self.dev),
                                 torch.zeros(slots, Hl, cfg.kda_head_dim, cfg.kda_head_dim, dtype=torch.float32,
                                             device=self.dev))
        self.bytes["pools"] = sum(_tree_bytes(p) for p in self.pools.values())
        from .decode_blocks import segments

        self.segs = segments(self.layers, cfg.is_dsa)
        self._fn = {}
        self._slots = {}  # slot -> its device int32 [1]
        # handoff (prefill -> this layout): this rank's TP32 head pair inside the TP8 owner's 8 heads
        a = rank % TP
        t, j = a // 4, a % 4
        self.h_t = torch.tensor([t], dtype=torch.int64).to(self.dev)
        self.h_heads = torch.tensor([8 * t + 2 * j, 8 * t + 2 * j + 1], dtype=torch.int64).to(self.dev)
        C8 = 1024
        self.h_conv = torch.tensor([s_ * C8 + 256 * j + i for s_ in range(3) for i in range(256)],
                                   dtype=torch.int64).to(self.dev)
        self._flags = {}
        self._stage = {}
        self.nv = torch.tensor([1], dtype=torch.int32).to(self.dev)
        self.tpm = torch.tensor([1.0 if rank < TP else 0.0], dtype=torch.float32).to(self.dev)  # C4 plan 2 (_rsum)
        log(f"L64 rank {rank}: weights in {self.load_s:.0f} s, device bytes {self.bytes}")

    def _f(self, name, fn):
        if name not in self._fn:
            self._fn[name] = rt.compile(fn)
        return self._fn[name]


    def bucket(self, pos: int) -> int:
        return next(b for b in self.buckets if pos + 1 <= b)

    def slot(self, s: int):
        if s not in self._slots:
            assert 0 <= s < self.S, (s, self.S)
            self._slots[s] = torch.tensor([s], dtype=torch.int32).to(self.dev)
        return self._slots[s]

    def handoff(self, eng_pools: dict, grank0: int, group: int, slot_p: int, slot_l: int, pend: deque):
        """Copy one request's state from the prefill layout to this layout (every rank of the launch calls it): the
        source half is ranks [grank0, grank0 + 32); its group `group` holds the request at slot `slot_p`.
        eng_pools: layer -> the prefill engine's pools ((conv, ssm) / (lat, ik, ig, pk))."""
        key = (grank0, group)
        if key not in self._flags:
            r = self.rank - grank0 - 8 * group  # my TP rank in the source group (0..7) or out of range
            own8 = torch.zeros(8)
            if 0 <= r < 8:
                own8[r] = 1.0
            src = torch.tensor([1.0 if r == 0 else 0.0])
            self._flags[key] = (own8.to(self.dev), src.to(self.dev))
        own8, src = self._flags[key]
        sp, sl = self.slot(slot_p), self.slot(slot_l)
        out = None
        for L in self.layers:
            if self.cfg.is_dsa(L):
                out = self._f("handoff_dsa", r_handoff_dsa)(*eng_pools[L], sp, src, *self.pools[L], sl)
            else:
                out = self._f("handoff_kda", r_handoff_kda)(*eng_pools[L], sp, own8, *self.pools[L], sl, self.h_t,
                                                            self.h_heads, self.h_conv)
            pend.append(out)
            while len(pend) > _LAG:
                rt.wait(pend.popleft())
        return out

    def _staged(self, key, values: tuple):
        """Device int32 tensor of `values`, uploaded again only when they change (as `Engine._staged`)."""
        cur = self._stage.get(key)
        if cur is None or cur[0] != values:
            cur = self._stage[key] = (values, torch.tensor(list(values), dtype=torch.int32).to(self.dev))
        return cur[1]

    def launch(self, ids, pos: int, pend: deque, slot: int = 1):
        """One decode step for one row at absolute position pos with token ids [1] int32 (device) on request slot
        `slot` (pools of a fresh slot are zero; j6: an eager zero_ of a pool the kernels wrote fails, "Can't call
        ReserveSpace on shared storage", so a new request takes a new slot) -> (ids, margin)."""
        return self.launch_rows(ids, [(slot, pos)], pend)[:2]

    def launch_rows(self, ids, rows, pend: deque, keep: list | None = None, fb=None):
        """One decode step of B = len(ids) rows (C2 / C4 plan 1: the profile's fixed row bucket): rows[i] = (slot,
        pos) of real row i (len(rows) <= B; the rest are padding rows on scratch slot 0 at position 0 with n_valid 0,
        as the engine pads). ids [B] int32 (device). Every op of the step is row-wise (the MoE items are (row, expert)
        pairs; the cross-rank sums are AG + a local fixed-order sum per element), so a row's outputs do not depend on
        its batch mates. keep: a list that receives the step's input tensors (the caller holds them until collect).
        fb = (prev_out, idx): the pipelined form (ids None): the tokens are gathered on device from the previous
        step's ids inside the embed region (`r_embed_fb`). -> (ids [B], margins [B], fed ids [B])."""
        B = int(ids.shape[0] if fb is None else fb[1].shape[0])
        n = len(rows)
        assert 1 <= n <= B, (n, B)
        eps, mix = self.cfg.rms_norm_eps, "bf16"
        Cb = self.bucket(max(p for _, p in rows))
        if B == 1:
            slots = self.slot(rows[0][0])
            nv = self.nv
            start = torch.tensor([rows[0][1]], dtype=torch.int32).to(self.dev)
        else:
            for s, _ in rows:
                assert 0 <= s < self.S, (s, self.S)
            slots = self._staged("slots", tuple(s for s, _ in rows) + (0,) * (B - n))
            nv = self._staged("n_valid", (1,) * n + (0,) * (B - n))
            start = torch.tensor([p for _, p in rows] + [0] * (B - n), dtype=torch.int32).to(self.dev)
        if keep is not None:
            keep += [slots, nv, start]
        if fb is None:
            streams = self._f("embed", r_embed)(ids, self.w_head, self.cfg.hc_mult)
        else:
            streams, ids = self._f("embed_fb", r_embed_fb)(fb[0], fb[1], self.w_head, self.cfg.hc_mult)
        pend.append(streams)
        ar = (self.tpm,) if B > 1 and SUM != "ag" else ()  # C4 plan 2: all_reduce sums at R > 1
        for pat, Ls in self.segs:
            ws = [self.w[L] for L in Ls]
            pools = [self.pools[L] for L in Ls]
            streams = self._f(f"blk_{pat}", r_block)(pat, streams, ws, pools, slots, start, nv,
                                                     Cb if "D" in pat else 0, mix, eps, *ar)
            pend.append(streams)
            if len(pend) > _LAG:
                rt.wait(pend.popleft())
        out = self._f("head", r_head)(streams, self.w_head)
        self.last_streams = streams
        pend.append(out[0])
        while len(pend) > _LAG:
            rt.wait(pend.popleft())
        return out[0], out[1], ids


def r_embed_fb(prev_out, idx, w_head, hc: int):
    """C2 / C4 plan 1: the embed of a step whose tokens are the previous step's on-device ids [B'] (pipelined decode):
    fed[i] = prev_out[idx[i]], idx[i] = B' for a padding row (token 0, as the host pads) -> (streams as r_embed,
    fed [B])."""
    src = torch.cat([prev_out, torch.zeros(1, dtype=prev_out.dtype, device=prev_out.device)])
    fed = src[idx.long()]
    return r_embed(fed, w_head, hc), fed


L64Engine = L64Decode  # the stage-2 probe's name

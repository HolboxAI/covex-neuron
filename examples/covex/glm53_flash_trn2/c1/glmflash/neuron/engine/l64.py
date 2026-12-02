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
same sum (j7); the self-test `l64_ar` checks it at startup. The embed and the head keep AG + local sums.
C1 plan 3 (GLM_L64_MHC_GATHER=1, mode "ar", the default; R 1 rows): each of the 90 layer sums runs inside the next
mHC boundary NKI kernel (an in-kernel all_reduce within groups of n contiguous ranks) while that kernel runs the
previous boundary's deferred Sinkhorn (`_gather`, `mhc_l64_nki.gpost_pre_norm_z`); the self-test `l64_mhc` gather arm
checks the kernels on all 64 ranks at startup.

Regions: embed, the decode blocks of `decode_blocks.segments` (K K K, D K K K x 10, D K: 12 launches; one NEFF per
pattern and context bucket), head: 14 launches per step.
C1 plan 4 (R 1 rows only; C2 / C4 keep the blocks): GLM_L64_REGIONS regroups the blocks into fewer, longer regions
(`regroup`: "block" = the blocks, "pair" = K K K, (D K K K D K K K) x 5, D K; "half" = layers 0-22 / 23-44; "step" = all
45 layers) and GLM_L64_FUSE_EH=1 runs the embed inside the first region and the head inside the last ("step" + FUSE_EH:
ONE launch per step, `r_step`). Same kernels in the same order: inside a region the mHC fold continues across the old
block seams, so each seam's block-end hc_post + the next block's entry hc_pre_norm become one boundary kernel (with
MHC_GATHER: `gpost` + `pre_norm_z` -> `gpost_pre_norm_z`, the kernel every in-block layer boundary already runs).
Plan 13 (C1 MTP, GLM_MTP=1): speculative decode with the checkpoint's MTP layer (layers.45, `shard_mtp`, `r_mtp`,
`r_mtp_next`; engine/mtp.py drives it). The verify is a 4-row step of ONE request (rows p-1 .. p+2, `launch_rows` with
`kslots`): its KDA layers run the chain-mode kernel (`kda_hl2.chain_kernel`: row i starts from row i-1's state, the
post-row states are snapshots in the request's 4 other KDA slots, so a rejection needs no rollback); its DSA layers
write every row's caches before any row reads them (one `cache_write` / `pk_write` per region; per-row causal masks
from the row positions), so a rejected position is simply overwritten by the next verify.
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
# C1 plan 1 (mHC sub-step; ops/mhc_l64_nki.py): the decode mHC kernels and the layer-boundary fold.
#   MHC "fused20": `mhc.hc_pre_norm` / `hc_post_pre_norm` / `hc_post_cf` (round 19's kernels, the engine's decode
#   path); "l64" / "l64p": `mhc_l64_nki` (fused20's math bit for bit with the chunked fnT load; "l64p": its Sinkhorn
#   tile in PSUM, a bench arm). MHC_FOLD: inside a decode block the FFN block's hc_post is folded into the next
#   layer's hc_pre_norm (one boundary kernel with the next layer's attention weights: 2 mHC launches per layer
#   instead of 3; bitwise the unfolded sequence). GLM_L64_MHC / GLM_L64_MHC_FOLD override them (bench A/B).
#   Defaults from j12 / j14: the l64 kernel variants gained nothing over fused20 (1 core, N 1 / 2 / 4); the fold saves
#   2.9% / 4.2% / 0% of the per-layer mHC (N 1 / 2 / 4) and the composed C1 step 14.88 -> 14.68 ms (ids equal).
MHC = os.environ.get("GLM_L64_MHC", "fused20")
MHC_FOLD = os.environ.get("GLM_L64_MHC_FOLD", "1") == "1"
# C1 plan 2: MHC_SPLIT moves each boundary kernel's 20-iteration Sinkhorn (the comb) into its own kernel
# (`mhc_l64_nki.comb20`), issued right after the site's attention / FFN kernel and before its AG(world) + sum: nothing
# reads the comb before the next boundary kernel, so the Sinkhorn can run while the all-gather is in flight. Bitwise
# the fused kernels' coefficients (fused20's instructions, the Sinkhorn on the same fp32 logits). Needs MHC "fused20".
# Off: j17 (64 ranks) chained step 14.68 -> 16.52 ms, ids equal; the NTFF shows every compute engine idle during each
# AG and comb20 scheduled after it (mhc_nki.md "C1 plan 2"), so the split only loses the in-kernel overlap.
MHC_SPLIT = os.environ.get("GLM_L64_MHC_SPLIT", "0") == "1"
# C1 plan 3: MHC_GATHER moves each site's AG(world) + fixed-order fp32 sum out of the graph into the mHC boundary kernel
# that consumes it (`mhc_l64_nki.gpost_pre_norm_z` / `gpost`: nki.collectives.all_gather on the DMA queues), and that
# kernel runs the previous boundary's deferred Sinkhorn (the z kernels store the raw comb logits) while the gather is in
# flight. The attention / FFN sites hand their raw fp32 partial to the next boundary kernel (`_site_sum`); the block
# entry is hc_pre_norm20z. Numerics: the same kernels' math, except the fp32 sum of the 32 / 64 partials runs in the
# kernel's (the collective's) fixed order (equal on every rank) instead of torch's. Applies with MHC "fused20",
# MHC_FOLD, not MHC_SPLIT, and at R 1 rows only (C1; `_gather`): R > 1 keeps C4 plan 2's sums (`_xsum`), and the CPU
# fake world (_W["fake"]) has no collective.
# GLM_L64_MHC_GATHER_MODE: "ar" (in-kernel all_reduce of the HBM partial within groups of n contiguous ranks, then a
# DMA of the sum to SBUF), "hbm" (HBM gather + DMA of the n ranks' rows + tree sum) or "sbuf" (SBUF -> SBUF gather +
# tree sum). j25 (64 ranks, C1 chained step, ctx ~8700): fold 14.665 ms, hbm 13.982, ar 12.337 (service loop 16.40 ->
# 13.91), both deterministic and rank-equal, oracle prefixes 24/8/24 (fold 5/8/24); sbuf crashed (nrta 1006, a DGE
# out-of-bound access) and its 2-row self-test gather is rejected by the runtime ("Two-dimensional input is only
# supported by mesh algorithm"): a bench arm only. Default on with "ar" (C1 plan 3 integration).
# C1 plan 7: GLM_L64_MHC_VEC (read by `mhc_l64_nki.VEC`; "0" / "s" / "1") builds these gather kernels with their post-AR
# chain (collapse + block norm) on VectorE instead of GpSimd (mhc_l64_nki "C1 plan 7"). Default "s" (j35: chained step
# 10.959 -> 10.622 ms, ids bitwise equal). C1 plan 8: GLM_L64_MHC_RSF (`mhc_l64_nki.RSF`; "0" / "1" / "b" / "c" /
# "bc") builds them with the rs-folded mix projection at N 1 (+ add-ons; mhc_l64_nki "C1 plan 8"). Default "1" (j39:
# chained step 10.622 -> 10.443 ms, oracle prefixes unchanged, coefficients closer to fp32). C1 plan 9:
# GLM_L64_MHC_NORM (`mhc_l64_nki.NORM`; "0" / "g" / "gt" / "g8" / "gt8") builds them with the Gram-form block norm
# at N 1 (mhc_l64_nki "C1 plan 9"). Default "gt8" (j41: chained step 10.457 -> 10.241 ms, oracle prefixes 24/8/24).
MHC_GATHER = os.environ.get("GLM_L64_MHC_GATHER", "1") == "1"
GATHER_MODE = os.environ.get("GLM_L64_MHC_GATHER_MODE", "ar")
# C1 plan 4: the decode regions at R 1 (`regroup`, `L64Decode.launch_rows`); R > 1 always "block" without FUSE_EH.
# j29 (64 ranks, c1p2_l64_probe, ctx ~8700; host loaded by an unrelated CPU job, load ~340 / 192 cores): chained step
# block 32.21 ms / pair + FUSE_EH 20.75 / step + FUSE_EH 13.98 (one launch, device 12.96 ms); greedy ids bitwise equal
# in all arms (oracle prefixes 24/8/24), deterministic, rank-equal; first-call compile of the step region 252 s (ctx
# 2048) / 84 s (8704). Default: the whole step in one launch.
REGIONS = os.environ.get("GLM_L64_REGIONS", "step")
FUSE_EH = os.environ.get("GLM_L64_FUSE_EH", "1") == "1"
assert REGIONS in ("block", "pair", "half", "step"), REGIONS
# C1 plan 10: GLM_L64_MOE_LAT (read by `moe_slice.MOE_LAT`; "0" / "1" / a mode of moe_slice.LAT_MODES) runs the fused
# R-1 MoE kernel's latency-ordered variant (moe_slice_nki "C1 plan 10": item extraction by broadcast, the shared item
# under the router logits; "C1 plan 11": the routed items' chain batched; "C1 plan 12": stationary-gate router logits,
# ids before the routing weights), bitwise today's output. Default "shabgo" (j46: "shab" -0.32 ms vs "0"; j50: "shabgo"
# -0.19 ms vs "shab", 64 ranks bitwise).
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


def _mtag() -> str:
    """Plan 2 (c1-mtp): the MTP regions' name suffix: "m" (MOE_ROWS1) + "s" (MTP_GSUM)."""
    return ("m" if _W.get("m1") else "") + ("s" if _W.get("ms") else "") + ("r" if _W.get("mr") else "")


def _vtag() -> str:
    """Plan 2 (c1-mtp): the verify regions' name prefix: "v" + "g" (VGATHER) + "m" (MOE_ROWS1), so every variant is
    its own compiled region (the flags are read while tracing)."""
    return ("v" + ("g" if _W.get("vg") else "") + ("m" if _W.get("m1") else "") + ("r" if _W.get("mr") else "")
            + ("p" if _W.get("sp") else ""))


def _ffn_partial(hn, w):
    from ..ops import moe_slice as MS

    if "gate" in w and ROUTE == "fused" and hn.shape[0] == 1:  # MoE, 1 row: router + slices in one kernel
        return MS.route_slice64_partial(hn, w["gkp"], w["bias"], w["tab"])
    if "gate" in w and _W.get("mr") and "gkp" in w and MS.rows_ok(hn.shape[0]):  # plan 4 (c1-mtp,
        #   MOE_ROWS): R > 1 rows in ONE fused router + slice kernel, each row bitwise the 1-row fused kernel's
        return MS.route_rows_partial(hn, w["gkp"], w["bias"], w["tab"])
    if "gate" in w and ROUTE == "fused" and _W.get("m1"):  # plan 2 (c1-mtp, MOE_ROWS1): R > 1 rows as R one-row
        #   fused router + slice kernels (each row exactly the R 1 path's MoE; no row reads another)
        return torch.cat([MS.route_slice64_partial(hn[r:r + 1], w["gkp"], w["bias"], w["tab"])
                          for r in range(hn.shape[0])])
    if "gate" in w:  # MoE: router (exact fp32 logits) -> items -> packed slice kernel
        E = w["gate"].shape[0]
        wts, ids = MS.route(hn, w["gate"], w["bias"], "bf16cast")
        it, af = MS.pair_items(wts, ids, E, E + 1)
    else:  # dense: this rank's 6 feature slices, weight 1
        NI = w["tab"].shape[0]
        it = torch.arange(NI, device=hn.device)
        af = torch.ones(NI, hn.shape[0], dtype=torch.float32, device=hn.device)
    return MS.sum_parts64(MS._SLICE64_K[MS.PROGS](*MS.kernel64_args(hn, w["tab"], it, af)))


def _split() -> bool:
    assert not MHC_SPLIT or MHC == "fused20", (MHC, MHC_SPLIT)
    return MHC_SPLIT


def gather_on() -> bool:
    """MHC_GATHER applies to this configuration (fused20 kernels with the fold, no split, a real collective world);
    the decode then uses it at R 1 rows (`_gather`)."""
    return MHC_GATHER and MHC == "fused20" and MHC_FOLD and not MHC_SPLIT and not _W.get("fake")


def _gather(R: int) -> bool:
    """The in-kernel cross-rank sums for a decode of R rows: C1 (R 1); R > 1 keeps `_xsum` (C4 plan 2) except in an
    MTP engine's verify (plan 2 of glm-8k1k-c1-mtp, VGATHER: `_W["vg"]`, set by an L64Decode with mtp; its only R > 1
    regions are the verify's), whose gather kernels reduce the column-block-major buffer (`mhc_l64_nki.AR_BQ`)."""
    return (R == 1 or bool(_W.get("vg"))) and gather_on()


def _site_sum(part, n: int = WORLD, tpm=None):
    """A site's cross-rank sum (`_xsum`), or with MHC_GATHER (R 1) the raw fp32 partial: the next mHC boundary kernel
    gathers and sums it (ranks 0..n-1)."""
    return part if _gather(part.shape[0]) else _xsum(part, n, tpm)


def _comb(cf):
    """MHC_SPLIT: a z kernel's coefficients (pre | post | comb logits) -> the comb after the Sinkhorn; else cf."""
    if not _split():  # (MHC_GATHER: the Sinkhorn runs inside the next gather kernel)
        return cf
    from ..ops import mhc_l64_nki as ML

    return ML.comb20(cf)


def _hc_pre(streams, w, nw, mix, eps):
    """A block's hc_pre_norm -> (h, cf) (MHC: fused20 = `mhc.hc_pre_norm`, else `mhc_l64_nki`). MHC_SPLIT: cf holds
    the comb logits until `_comb`."""
    if _split() or _gather(streams.shape[0]):  # MHC_GATHER: the block entry's Sinkhorn deferred into the first gather
        #   kernel
        from ..ops import mhc_l64_nki as ML

        assert mix == "bf16" and streams.shape[0] <= mhc.DECODE_MAX_N, (mix, streams.shape)
        return ML.pre_norm_z(streams, w, nw, eps)
    if MHC == "fused20":
        return mhc.hc_pre_norm(streams, w, nw, eps, mix_dtype=mix)
    from ..ops import mhc_l64_nki as ML

    assert mix == "bf16" and streams.shape[0] <= mhc.DECODE_MAX_N, (mix, streams.shape)
    return ML.pre_norm(streams, w, nw, eps, variant=MHC)


def _hc_boundary(y, streams, cf, w, nw, mix, eps, n: int = WORLD):
    """A block's hc_post (coefficients cf) + the next block's hc_pre_norm (weights w, nw) -> (streams2, h, cf2)
    (MHC_SPLIT: cf2 holds the comb logits until `_comb`; MHC_GATHER: y is this rank's partial, summed over ranks
    0..n-1 in the kernel, cf / cf2 hold the comb logits)."""
    if _gather(streams.shape[0]):
        from ..ops import mhc_l64_nki as ML

        assert mix == "bf16", mix
        return ML.gpost_pre_norm_z(y, streams, cf, w, nw, n, eps, mode=GATHER_MODE, spread=_W.get("sp"),
                                   nx=_W.get("nx"))
    if _split():
        from ..ops import mhc_l64_nki as ML

        return ML.post_pre_norm_z(y, streams, cf, w, nw, eps)
    if MHC == "fused20":
        return mhc.hc_post_pre_norm(y, streams, cf, w, nw, eps, mix_dtype=mix)
    from ..ops import mhc_l64_nki as ML

    return ML.post_pre_norm(y, streams, cf, w, nw, eps, variant=MHC)


def _hc_post(y, streams, cf, n: int = WORLD):
    if _gather(streams.shape[0]):  # the block end: y is this rank's partial
        from ..ops import mhc_l64_nki as ML

        return ML.gpost(y, streams, cf, n, mode=GATHER_MODE, spread=_W.get("sp"), nx=_W.get("nx"))
    if MHC == "fused20":
        return mhc.hc_post_cf(y, streams, cf)
    from ..ops import mhc_l64_nki as ML

    return ML.post(y, streams, cf, variant=MHC)


def _ffn(streams, y, cf, w, mix, eps, fold=False, tpm=None):
    """-> (new streams, None), or with fold (None, (FFN y, streams, coef)): the hc_post left to the next layer's
    boundary kernel (MHC_FOLD)."""
    s2, hn, cf2 = _hc_boundary(y, streams, cf, w["hc"]["ffn"], w["hc"]["post_norm"], mix, eps, n=TP)
    part = _ffn_partial(hn, w["ffn"])
    cf2 = _comb(cf2)  # MHC_SPLIT: the Sinkhorn after the FFN kernel, before (under) its AG + sum
    yf = _site_sum(part, WORLD, tpm)  # MHC_GATHER: the partial; the next boundary kernel (or hc_post) sums it
    if fold:
        return None, (yf, s2, cf2)
    return _hc_post(yf, s2, cf2), None


def _kda(streams, w, conv, ssm, slots, mix, eps, tpm=None, hcf=None, kslots=None):
    """kslots (plan 13 verify): (slot_in [1], slots_out [R]) int32: the R rows are consecutive tokens of one request,
    the chain-mode kernel (`kda_hl2.chain_kernel`) reads slot_in and stores row i's post-row state into slots_out[i]."""
    from ..ops import kda
    from ..ops.kda_hl2 import chain_args, chain_kernel, ip_kernel

    h, cf = hcf if hcf is not None else _hc_pre(streams, w["hc"]["attn"], w["hc"]["in_norm"], mix, eps)
    if kslots is not None:
        parts, _yq, _yx = chain_kernel()[kda.DECODE_PROGS](*chain_args(h, w["attn"], conv, ssm, *kslots))
    else:
        parts, _yq, _yx = ip_kernel()[kda.DECODE_PROGS](*kda.decode_fused_args(h, w["attn"], conv, ssm, slots))
    cf = _comb(cf)  # MHC_SPLIT: the Sinkhorn after the attention kernel, before (under) its AG + sum
    return _site_sum(kda.sum_parts(parts), TP, tpm), cf  # CONTRACT (in place): nothing below reads conv / ssm


def _dsa(streams, w, lat, ik, ig, pk, slots, start, n_valid, Cb, mix, eps, tpm=None, hcf=None):
    from ..ops import dsa

    h, cf = hcf if hcf is not None else _hc_pre(streams, w["hc"]["attn"], w["hc"]["in_norm"], mix, eps)
    B = h.shape[0]
    kern = None
    if B > 1 and DSA_ISO:  # C2 / C4 plan 1: the row-position-independent attention kernel (ops/dsa_decode_iso.py)
        from ..ops.dsa_decode_iso import kernel

        kern = kernel()
    part = dsa.dsa_forward(h.view(B, 1, -1), w["attn"], lat, ik, ig, slots, start, n_valid, Cb, pk=pk,
                           decode_kernel=kern)
    cf = _comb(cf)  # MHC_SPLIT (as _kda)
    return _site_sum(part.reshape(B, -1), TP, tpm), cf


def r_block(pattern, streams, ws, pools, slots, start, n_valid, Cb, mix, eps, tpm=None, kslots=None):
    """One decode block. tpm (C4 plan 2: R > 1 and SUM "ar*"): this rank's [1] fp32 TP mask -> the all_reduce sums;
    None -> AG + local sums (R 1: the same graph as before plan 2). kslots (plan 13): the verify's KDA chain slots."""
    pend = None  # MHC_FOLD: the previous layer's (FFN y, streams, coef), its hc_post done by this layer's boundary
    for i, (kind, w, p) in enumerate(zip(pattern, ws, pools)):
        hcf = None
        if pend is not None:
            streams, h, cf = _hc_boundary(*pend, w["hc"]["attn"], w["hc"]["in_norm"], mix, eps)
            hcf = (h, cf)
        if kind == "D":
            y, cf = _dsa(streams, w, *p, slots, start, n_valid, Cb, mix, eps, tpm, hcf=hcf)
        else:
            y, cf = _kda(streams, w, *p, slots, mix, eps, tpm, hcf=hcf, kslots=kslots)
        streams, pend = _ffn(streams, y, cf, w, mix, eps, fold=MHC_FOLD and i + 1 < len(pattern), tpm=tpm)
    return streams


def regroup(segs, mode: str):
    """C1 plan 4: the decode blocks [(pattern, layers)] -> fewer regions, each the concatenation of consecutive blocks
    (patterns and layer tuples joined in order). "block": unchanged; "pair": the first and the last block alone, the
    blocks between in consecutive pairs; "half": two regions split at the block boundary nearest half the layers;
    "step": one region."""
    segs = [(p, tuple(Ls)) for p, Ls in segs]
    if mode == "block" or len(segs) <= 1:
        return segs
    if mode == "step":
        groups = [segs]
    elif mode == "pair":
        mid = segs[1:-1]
        groups = [segs[:1]] + [mid[i:i + 2] for i in range(0, len(mid), 2)] + [segs[-1:]]
    elif mode == "half":
        tot, acc, cut = sum(len(Ls) for _, Ls in segs), 0, 1
        best = None
        for i in range(1, len(segs)):
            acc += len(segs[i - 1][1])
            if best is None or abs(2 * acc - tot) < best:
                best, cut = abs(2 * acc - tot), i
        groups = [segs[:cut], segs[cut:]]
    else:
        raise ValueError(mode)
    return [("".join(p for p, _ in g), tuple(L for _, Ls in g for L in Ls)) for g in groups if g]


def r_embed(ids, w_head, hc: int):
    x = _gsum(mhc.embed_partial(ids, w_head).float()).to(torch.bfloat16)  # one nonzero shard per token: exact
    return x.unsqueeze(1).expand(-1, hc, -1).contiguous()


def r_head(streams, w_head, one: bool = False):
    """-> (greedy ids [R] int32, global top-1 minus top-2 logit [R] fp32)."""
    return _greedy(mhc.final_hidden(streams, w_head), w_head, one)


def _greedy(hn, w_head, one: bool = False):
    """The vocab-parallel lm_head on the normed hidden hn [R, D] -> (greedy ids [R] int32, top-1 minus top-2 [R]).
    one (plan 2 of glm-8k1k-c1-mtp: the MTP and verify heads): the shard ids travel in the same AG as the values (as
    fp32: exact, ids < 2^24): one collective instead of two; the same result."""
    lg = mhc.lm_head_logits(hn, w_head)
    v, i = mhc.local_argmax(lg, w_head)
    t2 = torch.topk(lg, 2, dim=-1).values  # [R, 2]
    R = v.shape[0]
    if one:
        g = _ag(torch.cat([v.view(1, R), t2.t(), i.view(1, R).to(torch.float32)], 0)).view(WORLD, 4, R)
        vals, ids = g[:, :3], g[:, 3].to(torch.int32)
    else:
        vals = _ag(torch.cat([v.view(1, R), t2.t()], 0)).view(WORLD, 3, R)
        ids = _ag(i.view(1, R))
    out = mhc.combine_argmax(vals[:, 0], ids)
    top = torch.topk(vals[:, 1:].permute(2, 0, 1).reshape(R, -1), 2, dim=-1).values
    return out, top[:, 0] - top[:, 1]


def r_step_first(ids, w_head, hc: int, pattern, ws, pools, slots, start, n_valid, Cb, mix, eps):
    """C1 plan 4 (FUSE_EH): the embed + the step's first region in one launch -> streams."""
    return r_block(pattern, r_embed(ids, w_head, hc), ws, pools, slots, start, n_valid, Cb, mix, eps)


def r_step_last(pattern, streams, ws, pools, slots, start, n_valid, Cb, mix, eps, w_head):
    """C1 plan 4 (FUSE_EH): the step's last region + the head in one launch -> (ids, margin, streams)."""
    s = r_block(pattern, streams, ws, pools, slots, start, n_valid, Cb, mix, eps)
    out, mg = r_head(s, w_head)
    return out, mg, s


def r_step(ids, w_head, hc: int, pattern, ws, pools, slots, start, n_valid, Cb, mix, eps):
    """C1 plan 4 ("step" + FUSE_EH): the whole decode step (embed, all layers, head) in one launch -> (ids, margin,
    streams)."""
    s = r_block(pattern, r_embed(ids, w_head, hc), ws, pools, slots, start, n_valid, Cb, mix, eps)
    out, mg = r_head(s, w_head)
    return out, mg, s


def r_vstep(ids, w_head, hc: int, pattern, ws, pools, slots, start, n_valid, Cb, mix, eps, tpm, kslots):
    """Plan 2 of glm-8k1k-c1-mtp (VREGIONS "step"): the whole 4-row verify (embed, all 45 layers with the KDA chain
    slots, head) in one launch -> (ids, margins, streams). The blocks' layers in the same order (`r_block` over the
    concatenated pattern: each old block seam's hc_post + next hc_pre_norm becomes one boundary kernel, C1 plan 4)."""
    s = r_block(pattern, r_embed(ids, w_head, hc), ws, pools, slots, start, n_valid, Cb, mix, eps, tpm, kslots)
    out, mg = r_head(s, w_head, HEAD1)
    return out, mg, s


# ------------------------------------------------------------------------------------------- plan 13: MTP layer
MTP = os.environ.get("GLM_MTP", "1") != "0"  # plan 13: speculative decode with the MTP layer (the 1-row latency
#   decode = profile C1 only; on by default, GLM_MTP=0 switches it off)
MTP_K = int(os.environ.get("GLM_MTP_K", "3"))  # draft tokens per verify (verify rows = MTP_K + 1)
# The main hidden the MTP layer consumes (tests/mtp_cpu_ref.HVARS): "mean" = the mean of the 4 mHC streams before the
# final norm, "normed" = the final norm's output (what the head reads), "s0" = stream 0. MTP_CHAIN: the hidden of draft
# steps 2..k: "raw" = the MTP layer's output z, "norm" = shared_head.norm(z). Picked by real acceptance against the FP32
# reference's greedy continuation (scripts/mtp_cpu_accept.py, 3 prompts x 64 tokens, k 3; spec-loop AL = committed /
# verifies): normed/norm 3.34 (P(d1 ok) 0.94), normed/raw 3.22, mean/norm 2.97, mean/raw 2.88, s0/norm 2.72, s0/raw 2.65.
MTP_H = os.environ.get("GLM_MTP_H", "normed")
MTP_CHAIN = os.environ.get("GLM_MTP_CHAIN", "norm")
assert MTP_H in ("mean", "normed", "s0") and MTP_CHAIN in ("raw", "norm"), (MTP_H, MTP_CHAIN)
KSNAP = MTP_K + 2  # plan 13: KDA slots per request (the input state + one snapshot per verify row)
# Plan 2 of glm-8k1k-c1-mtp (the C1 MTP iteration's launches and collectives; NOTES "C1-MTP plan 2"):
#   VREGIONS "step" (default): the 4-row verify in ONE launch (`r_vstep`: embed + 45 layers + head) instead of the 12
#     blocks + embed + head (14 launches; "block" restores them).
#   DRAFT1 (default on): the draft chain (MTP extend + k - 1 one-row steps) in ONE launch (`r_mtp_draft`) instead of k.
#   HEAD1 (default on): the MTP / verify heads gather the shard ids with the values (one AG instead of two; exact).
#   VGATHER (default on): the verify's 90 cross-rank sums inside the mHC boundary kernels (C1 plan 3's gather kernels at
#     N 4, `_gather`), on the column-block-major all_reduce buffer (`mhc_l64_nki.AR_BQ`; row-position independent).
VREGIONS = os.environ.get("GLM_L64_VREGIONS", "step")
assert VREGIONS in ("block", "step"), VREGIONS
DRAFT1 = os.environ.get("GLM_MTP_DRAFT1", "1") == "1"
HEAD1 = os.environ.get("GLM_MTP_HEAD1", "1") == "1"
VGATHER = os.environ.get("GLM_L64_VGATHER", "1") == "1"
#   DEVACC (default on): the acceptance on device (`r_spec_draft`): real and synthetic modes run the same launches with
#     one iteration in flight; only a's source differs (an input target vs the device match length).
DEVACC = os.environ.get("GLM_MTP_DEVACC", "1") == "1"
#   MOE_ROWS1 (default off; j10: iteration +2.04 ms, verify 15.81 -> 17.77 ms, but its verify-path ids equal the R 1
#     step's on 2 / 2 prompts where the torch router's diverge): an MTP engine's R > 1 MoE (the verify's, the MTP
#     extend's) as R calls of the 1-row fused router + slice kernel (`_W["m1"]`) instead of the torch router + one
#     (row, expert) item kernel.
MOE_ROWS1 = os.environ.get("GLM_L64_MOE_ROWS1", "0") == "1"
# Plan 4 of glm-8k1k-c1-mtp: MOE_ROWS (default on): an MTP engine's R > 1 MoE (the verify's, the MTP extend's) as ONE
#   launch of the fused router + packed slice kernel for R rows (`moe_slice.route_rows_partial`,
#   `moe_slice_nki._make_route_rows`): every row's routing and slice items computed exactly as the 1-row fused kernel
#   computes them (each row bitwise its 1-row result: the startup self-test l64_moe checks it), instead of the torch
#   router + the (row, expert) item glue + the generic packed kernel. Takes precedence over MOE_ROWS1.
MOE_ROWS = os.environ.get("GLM_L64_MOE_ROWS", "1") == "1"
#   MTP_GSUM (default on since j10: draft 2.50 -> 2.12 ms, iteration 18.21 -> 17.92 ms, drafts bitwise equal there):
#     the MTP layer's embed / eh_proj / attention / MoE cross-rank sums as in-kernel all_reduces (`_msum`; `_W["ms"]`)
#     instead of standalone XLA all-gathers + local sums.
MTP_GSUM = os.environ.get("GLM_MTP_GSUM", "1") == "1"
# Plan 3 of glm-8k1k-c1-mtp:
#   MTP_PREFILL (default on): the MTP layer runs over the prompt on the prefill layout (`Engine` region
#     `r_mtp_fill`: row t of a prefilled chunk, token t + 1 and the final hidden h_t, fills the MTP layer's DSA caches
#     for every prefilled position 0 .. L - 2 and leaves h_{L-2} in a per-slot buffer); the handoff moves the caches
#     and h_{L-2} into this layout (`r_handoff_mtp`), and a request's first iteration drafts from the MTP layer at
#     L - 2 with token y = prompt[L - 1] (`r_mtp_first`: the MTP step + k - 1 chained steps), so its first verify
#     uses real drafts. 0: the MTP caches start zeroed and the first verify's drafts are dummies (plan 2).
MTP_PREFILL = os.environ.get("GLM_MTP_PREFILL", "1") == "1"
#   VFOLD (default off until measured): the draft chain (`r_spec_draft`) inside the verify's launch (`r_vspec`: ONE
#     launch per iteration instead of two; the same ops in the same order).
VFOLD = os.environ.get("GLM_MTP_VFOLD", "0") == "1"


def shard_mtp(ck, cfg, rank: int) -> dict:
    """Rank `rank`'s MTP layer (checkpoint layers.{num_hidden_layers}: DeepSeek-V3 style, no mHC): eh_proj rows
    [64 rank, 64 rank + 64) (output features; bf16), the norms, the DSA attention on TP32 shard rank % 32 (as the main
    DSA layers) and the MoE as k-64 packed slices (as `shard_ffn64`). The head and the embedding are the main model's."""
    from ..ops import dsa

    L = cfg.num_hidden_layers
    p = f"layers.{L}."
    n = D // WORLD
    eh = ck.raw(p + "eh_proj.weight").to(torch.bfloat16)  # [4096, 8192]: input = cat(enorm(emb), hnorm(h))
    assert tuple(eh.shape) == (D, 2 * D), tuple(eh.shape)
    norm = lambda name: ck.raw(p + name + ".weight").to(torch.bfloat16).contiguous()  # noqa: E731
    att = dsa.shard_dsa(ck, L, rank % TP, TP)
    return {"eh": eh[rank * n:(rank + 1) * n].contiguous(), "enorm": norm("enorm"), "hnorm": norm("hnorm"),
            "in_norm": norm("input_layernorm"), "post_norm": norm("post_attention_layernorm"),
            "head_norm": norm("shared_head.norm"), "attn": att, "ffn": shard_ffn64(ck, cfg, L, rank, moe=True)}


def shard_mtp_prefill(ck, cfg, tp_rank: int, tp: int) -> dict:
    """Plan 3 (MTP_PREFILL): one prefill-layout rank's share of the MTP layer for the prompt's cache fill
    (`engine.r_mtp_fill`): the whole eh_proj [4096, 8192] bf16 (the rank projects its own sequence-parallel rows), the
    norms and the DSA layer's cached projections (kv_a + norm, the indexer's wk / compress gate + k_norm, the pool
    ape; replicated in `dsa.shard_dsa`, as the main DSA layers load them)."""
    from ..ops import dsa

    L = cfg.num_hidden_layers
    p = f"layers.{L}."
    eh = ck.raw(p + "eh_proj.weight").to(torch.bfloat16).contiguous()
    assert tuple(eh.shape) == (D, 2 * D), tuple(eh.shape)
    norm = lambda name: ck.raw(p + name + ".weight").to(torch.bfloat16).contiguous()  # noqa: E731
    att = dsa.shard_dsa(ck, L, tp_rank, tp)
    att = {k: att[k] for k in ("kv_a", "kv_a_norm", "idx_kg", "idx_kn_w", "idx_kn_b", "idx_ape")}
    return {"eh": eh, "enorm": norm("enorm"), "hnorm": norm("hnorm"), "in_norm": norm("input_layernorm"),
            "attn": att}


def _hvar(streams, w_head):
    """The main hidden handed to the MTP layer (MTP_H) from the final streams [R, 4, D]."""
    if MTP_H == "mean":
        return streams.float().mean(dim=1).to(streams.dtype)
    if MTP_H == "normed":
        return mhc.final_hidden(streams, w_head)
    return streams[:, 0].contiguous()


def _msum(part, n: int):
    """Plan 2 (c1-mtp, MTP_GSUM): the MTP layer's cross-rank sum of the fp32 partial [R, D] over ranks 0..n-1 as the
    in-kernel all_reduce (`mhc_l64_nki.gsum`, groups of n contiguous ranks; R > 1: the column-block-major buffer)."""
    from ..ops import mhc_l64_nki as ML

    return ML.gsum(part, n, mode=GATHER_MODE)


def _mtp_core(ids, h, w_head, wm, pools, slots, start, nv, Cb, eps, tpm=None):
    """One MTP layer step of R rows: row r at position start[r] with token ids[r] (the token after the hidden's
    position) and hidden h[r] -> (draft ids [R] int32, margins [R], z [R, D] bf16).
        x = eh_proj(cat(enorm(emb(ids)), hnorm(h))); y = x + attn(input_layernorm(x)); z = y + moe(post_norm(y))
        draft = argmax lm_head(shared_head.norm(z))"""
    from ..ops import dsa

    R = ids.shape[0]
    bf = torch.bfloat16
    ms = bool(_W.get("ms")) and gather_on()  # plan 2 (c1-mtp, MTP_GSUM): the sums / gathers in-kernel (`_msum`)
    ep = mhc.embed_partial(ids, w_head).float()
    e = (_msum(ep, WORLD) if ms else _gsum(ep)).to(bf)  # one nonzero shard per token: exact
    xin = torch.cat([C.rms_norm(e, wm["enorm"], eps), C.rms_norm(h.to(bf), wm["hnorm"], eps)], -1)
    xp = torch.nn.functional.linear(xin, wm["eh"])  # [R, 64]: this rank's output features
    if ms:  # this rank's 64 features in their columns of a zero [R, D], summed: exact (one nonzero per element)
        x = _msum(torch.nn.functional.pad(xp.float(), (_W["rank"] * 64, D - 64 - _W["rank"] * 64)), WORLD).to(bf)
    else:
        x = _ag(xp).view(WORLD, R, -1).permute(1, 0, 2).reshape(R, D)  # exact (a gather)
    kern = None
    if R > 1 and DSA_ISO:
        from ..ops.dsa_decode_iso import kernel

        kern = kernel()
    lat, ik, ig, pk = pools
    a = dsa.dsa_forward(C.rms_norm(x, wm["in_norm"], eps).view(R, 1, D), wm["attn"], lat, ik, ig, slots, start, nv,
                        Cb, pk=pk, decode_kernel=kern)
    y = (x.float() + (_msum(a.reshape(R, -1), TP) if ms else _xsum(a.reshape(R, -1), TP, tpm))).to(bf)
    f = _ffn_partial(C.rms_norm(y, wm["post_norm"], eps), wm["ffn"])
    z = (y.float() + (_msum(f, WORLD) if ms else _xsum(f, WORLD, tpm))).to(bf)
    out, mg = _greedy(C.rms_norm(z, wm["head_norm"], eps), w_head, HEAD1)
    return out, mg, z


def r_mtp(ids, streams, w_head, wm, pools, slots, start, nv, Cb, eps, tpm=None):
    """Plan 13: the MTP step over R rows whose hiddens are the main model's final streams [R, 4, D] (the verify's or a
    decode step's) -> (draft ids [R], margins [R], z [R, D])."""
    return _mtp_core(ids, _hvar(streams, w_head), w_head, wm, pools, slots, start, nv, Cb, eps, tpm)


def r_mtp_next(prev_ids, prev_z, sel, w_head, wm, pools, slots, start, nv, Cb, eps):
    """Plan 13: the next one-row draft step from row sel [1] (int32) of the previous MTP step's (ids, z): token =
    prev_ids[sel], hidden = z (MTP_CHAIN "raw") or shared_head.norm(z) ("norm") -> (ids [1], margins [1], z [1, D])."""
    i = sel.long()
    z = prev_z.index_select(0, i)
    if MTP_CHAIN == "norm":
        z = C.rms_norm(z, wm["head_norm"], 1e-5)
    return _mtp_core(prev_ids.index_select(0, i), z, w_head, wm, pools, slots, start, nv, Cb, eps)


def r_mtp_ext(vids, g, idx, a_sel, streams, w_head, wm, pools, slots, start, nv, Cb, eps, tpm=None):
    """Plan 13 (device-side ids): the MTP extend over the verify's rows with the row tokens gathered on device:
    ids = cat(vids[1:], g)[idx] (idx: row i < a -> i (the draft d_{i+1}), else k + a (g_a)), from the verify's input
    ids vids [k + 1] and greedy ids g [k + 1] -> (draft ids [R], margins, z, acc = [g_a, d1'] (the next verify's ids so
    far))."""
    src = torch.cat([vids[1:], g])
    out, mg, z = _mtp_core(src.index_select(0, idx.long()), _hvar(streams, w_head), w_head, wm, pools, slots, start, nv,
                           Cb, eps, tpm)
    i = a_sel.long()
    return out, mg, z, torch.cat([g.index_select(0, i), out.index_select(0, i)])


def r_mtp_next_acc(prev_ids, prev_z, sel, acc, w_head, wm, pools, slots, start, nv, Cb, eps):
    """`r_mtp_next` that also appends its draft to acc (the next verify's ids) -> (ids [1], margins, z, acc + [id])."""
    out, mg, z = r_mtp_next(prev_ids, prev_z, sel, w_head, wm, pools, slots, start, nv, Cb, eps)
    return out, mg, z, torch.cat([acc, out])


def r_mtp_draft(vids, g, idx, a_sel, sel0, streams, w_head, wm, pools, slots, start, nv, slots1, start1, nv1, Cb,
                eps, tpm=None):
    """Plan 2 of glm-8k1k-c1-mtp (DRAFT1): the whole draft chain in ONE launch: `r_mtp_ext` over the verify's rows
    (slots / start / nv), then k - 1 = len(start1) one-row `r_mtp_next_acc` steps at start1[i] (slots1 / nv1 [k - 1]),
    the first from row a_sel of the extend, the rest from row sel0 (0) of the previous step -> acc [k + 1] (g_a + the
    k drafts: the next verify's ids). The same ops in the same order as the separate launches (each step's DSA cache
    write precedes its read; the next step reads the previous one's writes)."""
    out, _mg, z, acc = r_mtp_ext(vids, g, idx, a_sel, streams, w_head, wm, pools, slots, start, nv, Cb, eps, tpm)
    sel = a_sel
    for i in range(start1.shape[0]):
        out, _mg, z, acc = r_mtp_next_acc(out, z, sel, acc, w_head, wm, pools, slots1[i:i + 1], start1[i:i + 1],
                                          nv1[i:i + 1], Cb, eps)
        sel = sel0
    return acc


def r_spec_draft(vids, g, start, kout, kall, a_in, use_in, streams, w_head, wm, pools, mslots, mslot1, Cb: int,
                 cmax: int, eps, tpm=None):
    """Plan 2 of glm-8k1k-c1-mtp (device acceptance, DEVACC): after a verify of ids vids [k + 1] at positions start
    [k + 1] (= p - 1 .. p + k - 1) with greedy ids g [k + 1], in ONE launch:
      a      = use_in ? a_in : the leading run of vids[1 + i] == g[i] (real greedy acceptance, on device) [1] int32
      toks   = row i's next token: d_{i+1} for i < a, g_a for i >= a (the committed tokens are toks[:a + 1])
      draft  = the MTP extend over the verify's rows (row i at start[i], token toks[i]) + k - 1 one-row steps at
               start[0] + a + i (i = 1 .. k - 1), the first from row a -> acc = [g_a, d1' .. dk'] (the next vids)
      next   = start + a + 1, its n_valid, the KDA slot after row a (kout[a]) and the request's other k + 1 KDA slots
               (kall [k + 2] minus it, in kall's order)
    -> (acc [k + 1], start_next [k + 1], nv_next [k + 1], kin_next [1], kout_next [k + 1], info [k + 2] = a, toks).
    The two accept modes differ only in a's source (use_in: 1 synthetic (a_in from the host's error diffusion), 0 real);
    the launches, shapes and every other input are the same."""
    i32 = torch.int32
    k = vids.shape[0] - 1
    ar = torch.arange(k + 1, dtype=i32, device=vids.device)
    m = (vids[1:] == g[:k]).to(torch.float32)
    run, tot = torch.ones(1, dtype=torch.float32, device=vids.device), None
    for i in range(k):  # the leading run of matches (k is static; no cumprod)
        run = run * m[i:i + 1]
        tot = run if tot is None else tot + run
    a_real = tot.to(i32)
    a = torch.where(use_in > 0, a_in, a_real)
    idx = torch.where(ar < a, ar, a + k)
    toks = torch.cat([vids[1:], g]).index_select(0, idx.long())
    al = a.long()
    big = torch.full_like(start, cmax - 1)
    nv = (start < cmax).to(i32)
    out, _mg, z = _mtp_core(toks, _hvar(streams, w_head), w_head, wm, pools, mslots, torch.minimum(start, big), nv,
                            Cb, eps, tpm)
    acc = torch.cat([g.index_select(0, al), out.index_select(0, al)])
    sel = al
    for i in range(1, k):
        pos = start[0:1] + a + i
        zz = z.index_select(0, sel)
        if MTP_CHAIN == "norm":
            zz = C.rms_norm(zz, wm["head_norm"], 1e-5)
        out, _mg, z = _mtp_core(out.index_select(0, sel), zz, w_head, wm, pools, mslot1, torch.minimum(pos, big[:1]),
                                (pos < cmax).to(i32), Cb, eps)
        acc = torch.cat([acc, out])
        sel = torch.zeros(1, dtype=torch.long, device=vids.device)
    start_next = start + a + 1
    kin_next = kout.index_select(0, al)
    ar2 = torch.arange(kall.shape[0], dtype=i32, device=vids.device)  # (plan 3: KSNAP may exceed k + 2)
    j = ((kall == kin_next).to(i32) * ar2).sum()
    kout_next = kall.index_select(0, (ar + (ar >= j).to(i32)).long())
    return acc, start_next, (start_next < cmax).to(i32), kin_next, kout_next, torch.cat([a, toks]).to(i32)


def r_mtp_first(y, hb, slot, w_head, wm, pools, mslot1, start0, k: int, Cb: int, cmax: int, eps):
    """Plan 3 (MTP_PREFILL): a request's first drafts, before its first verify: the MTP step at position start0 [1]
    (= L - 2, the last prefilled position) with token y [1] (= prompt[L - 1], the first verify's row-0 token) and the
    hidden hb[slot] (h_{L-2}, handed off from the prefill layout), then k - 1 chained one-row steps at start0 + i
    (as `r_spec_draft`'s chain) -> acc [k + 1] = [y, d1 .. dk] (the first verify's ids)."""
    i32 = torch.int32
    big = torch.full_like(start0, cmax - 1)
    h = hb.index_select(0, slot.long())  # [1, D] bf16
    ids, acc = y, [y]
    for i in range(k):
        pos = start0 + i
        out, _mg, z = _mtp_core(ids, h, w_head, wm, pools, mslot1, torch.minimum(pos, big), (pos < cmax).to(i32), Cb,
                                eps)
        acc.append(out)
        ids = out
        h = C.rms_norm(z, wm["head_norm"], 1e-5) if MTP_CHAIN == "norm" else z
    return torch.cat(acc)


def r_mtp_set_h(hb, slot, streams, w_head):
    """Plan 3 (probes / tests): hb[slot] = the MTP hidden (`_hvar`) of a one-row step's final streams [1, 4, D]."""
    hb[slot.long()] = _hvar(streams, w_head)
    return hb[slot.long()][0:1, 0:1].float()


def r_vspec(ids, w_head, hc: int, pattern, ws, pools, slots, start, n_valid, Cb, mix, eps, tpm, kslots, kall, a_in,
            use_in, wm, mpools, mslots, mslot1, cmax: int):
    """Plan 3 (VFOLD): `r_vstep` (the k + 1-row verify) then `r_spec_draft` (acceptance + the draft chain) in ONE
    launch: the same ops in the same order as the two launches -> (g, margins, streams, acc, start_next, nv_next,
    kin_next, kout_next, info)."""
    g, mg, s = r_vstep(ids, w_head, hc, pattern, ws, pools, slots, start, n_valid, Cb, mix, eps, tpm, kslots)
    return (g, mg, s) + r_spec_draft(ids, g, start, kslots[1], kall, a_in, use_in, s, w_head, wm, mpools, mslots,
                                     mslot1, Cb, cmax, eps, tpm)


def r_mtp_reset(lat, ik, ig, pk, hb, slot):
    """Plan 13: zero one slot of the MTP layer's DSA caches in-graph (a new request; NOTES: an eager zero_ of a pool
    the kernels wrote fails) and (plan 3) its handed-off hidden -> a tiny output to wait on."""
    for t in (lat, ik, ig, pk, hb):
        t[slot.long()] = torch.zeros((1,) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)
    return lat[slot.long()][0:1, 0, 0:1].float()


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


def r_handoff_mtp(lat_p, ik_p, ig_p, pk_p, hb_p, slot_p, src, ingrp, lat_l, ik_l, ig_l, pk_l, hb_l, slot_l):
    """Plan 3 (MTP_PREFILL): the request's MTP-layer caches (as `r_handoff_dsa`: replicated in the source group, one
    source rank) and its hidden h_{L-2} (hb_p[slot_p]: nonzero on the one owner rank of the source group's last
    prefilled row, zeros on the group's other ranks; ingrp [1] 1.0 on the source group's ranks masks the other groups
    and the other half) into this layout's slot_l. Exact: one nonzero contribution per element."""
    out = r_handoff_dsa(lat_p, ik_p, ig_p, pk_p, slot_p, src, lat_l, ik_l, ig_l, pk_l, slot_l)
    v = hb_p[slot_p]  # [1, D] bf16
    hb_l[slot_l] = _allsum(torch.where(ingrp.view(1, 1) > 0, v, torch.zeros((), dtype=v.dtype, device=v.device)))
    return out + hb_l[slot_l][0:1, 0:1].float()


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


def shard_ffn64(ck, cfg, L: int, rank: int, moe: bool | None = None) -> dict:
    """Rank `rank`'s FFN of layer L for the latency layout: MoE -> {tab [E + 2, 128 * ROWB] uint8 (row e: expert e's
    slice `rank`; row E: the shared expert's slice; row E + 1: a zero-affinity pad row = the shared row), gate bf16,
    bias fp32}; dense -> {tab [6, ...]} (features [192 rank, 192 rank + 192))."""
    from ..ops import moe_slice as MS

    p = f"layers.{L}.mlp."
    if not (cfg.is_moe(L) if moe is None else moe):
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
                 buckets=(2048, 4096, 8704, 9216), hc: dict | None = None, mtp: bool | None = None):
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
        if MHC != "fused20":  # the same for the mHC kernels (C1 plan 1 mHC sub-step)
            from ..ops import mhc_l64_nki

            mhc_l64_nki.kernels(MHC)
        if _split() or gather_on():  # C1 plan 2 / plan 3
            from ..ops import mhc_l64_nki

            mhc_l64_nki.split_kernels()
        if gather_on():  # C1 plan 3 (used at R 1): both sums (attention ranks 0..31, FFN 0..63)
            for n in (TP, WORLD):
                mhc_l64_nki.gather_kernels(n, GATHER_MODE, spread=False, nx=False)  # (R 1)
                if mhc_l64_nki.SPREAD or mhc_l64_nki.NX:  # plans 4 / 5 (c1-mtp): the R > 1 boundary kernels
                    mhc_l64_nki.gather_kernels(n, GATHER_MODE, spread=mhc_l64_nki.SPREAD, nx=mhc_l64_nki.NX)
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
        self.mtp = MTP if mtp is None else mtp  # plan 13: the MTP layer + KDA snapshot slots
        _W["vg"] = bool(self.mtp and VGATHER)  # plan 2 of glm-8k1k-c1-mtp: the verify's in-kernel sums (`_gather`)
        _W["m1"] = bool(self.mtp and MOE_ROWS1)  # plan 2: R > 1 MoE as one-row fused kernels (`_ffn_partial`)
        _W["mr"] = bool(self.mtp and MOE_ROWS)  # plan 4: R > 1 MoE as one fused rows kernel (`_ffn_partial`)
        if gather_on():  # plan 4: the R > 1 boundary kernels' spread Sinkhorn (mhc_l64_nki.SPREAD; bitwise either way)
            from ..ops import mhc_l64_nki

            _W["sp"] = bool(mhc_l64_nki.SPREAD)
            _W["nx"] = bool(mhc_l64_nki.NX)  # plan 5: the R > 1 boundary kernels' N > 1 forms (mhc_l64_nki.NX)
        _W["ms"] = bool(self.mtp and MTP_GSUM)  # plan 2: the MTP layer's in-kernel sums (`_msum`)
        _W["rank"] = rank
        self.w_mtp = None
        if self.mtp:
            from ..ops.kda_hl2 import chain_kernel

            chain_kernel()
            self.w_mtp = C.to_device(shard_mtp(ck, cfg, rank), self.dev)
            self.bytes["mtp"] = _tree_bytes(self.w_mtp)
        self.load_s = time.time() - t0
        self.pools = {}
        for L in self.layers:
            if cfg.is_dsa(L):
                c = dsa.new_cache(slots, cmax, self.dev, pooled=True)
                self.pools[L] = (c["lat"], c["ik"], c["ig"], c["pk"])
            else:
                Hl = cfg.kda_heads // TP
                SK = slots * KSNAP if self.mtp else slots  # plan 13: + KSNAP - 1 snapshot slots per request slot
                self.pools[L] = (torch.zeros(SK, cfg.kda_conv - 1, 3 * Hl * cfg.kda_head_dim, dtype=torch.bfloat16,
                                             device=self.dev),
                                 torch.zeros(SK, Hl, cfg.kda_head_dim, cfg.kda_head_dim, dtype=torch.float32,
                                             device=self.dev))
        self.pool_mtp = self.mtp_h = None
        if self.mtp:  # plan 13: the MTP layer's DSA caches, one per request slot
            c = dsa.new_cache(slots, cmax, self.dev, pooled=True)
            self.pool_mtp = (c["lat"], c["ik"], c["ig"], c["pk"])
            # plan 3 (MTP_PREFILL): per request slot the hidden h_{L-2} handed off from the prefill layout
            self.mtp_h = torch.zeros(slots, D, dtype=torch.bfloat16, device=self.dev)
        self.bytes["pools"] = (sum(_tree_bytes(p) for p in self.pools.values()) + _tree_bytes(self.pool_mtp)
                               + _tree_bytes(self.mtp_h))
        from .decode_blocks import segments

        self.segs = segments(self.layers, cfg.is_dsa)
        self.segs1 = regroup(self.segs, REGIONS)  # C1 plan 4: the regions at R 1
        self.compile_s = {}  # C1 plan 4: (region name, Cb) -> seconds of its first call (trace + compile + load)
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


    def _call(self, name, fn, Cb, *a):
        """Call region `name`; the first call per (name, Cb) is timed into `compile_s` (trace + neuronx-cc + load run
        synchronously inside it)."""
        key = (name, Cb)
        cs = getattr(self, "compile_s", None)
        if cs is None or key in cs:
            return self._f(name, fn)(*a)
        t0 = time.time()
        out = self._f(name, fn)(*a)
        cs[key] = round(time.time() - t0, 1)
        return out

    def launch_names(self, B: int = 1) -> list[str]:
        """C1 plan 4: the step's launches in order (probe attribution)."""
        segs = getattr(self, "segs1", self.segs) if B == 1 else self.segs
        if FUSE_EH and B == 1:
            if len(segs) == 1:
                return ["step_" + segs[0][0]]
            return ["first_" + segs[0][0]] + [f"blk_{p}" for p, _ in segs[1:-1]] + ["last_" + segs[-1][0]]
        return ["embed"] + [f"blk_{p}" for p, _ in segs] + ["head"]

    def bucket(self, pos: int) -> int:
        return next(b for b in self.buckets if pos + 1 <= b)

    def kslot(self, s: int, j: int) -> int:
        """Plan 13: KDA slot j (0..KSNAP-1) of request slot s: j 0 = s itself (the handoff's), else S + (KSNAP - 1) s
        + j - 1."""
        assert 0 <= s < self.S and 0 <= j < KSNAP, (s, j)
        return s if j == 0 else self.S + (KSNAP - 1) * s + j - 1

    def slot(self, s: int):
        if s not in self._slots:
            assert 0 <= s < self.S * (KSNAP if getattr(self, "mtp", False) else 1), (s, self.S)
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
            ingrp = torch.tensor([1.0 if 0 <= r < 8 else 0.0])  # plan 3: this rank is in the source group
            self._flags[key] = (own8.to(self.dev), src.to(self.dev), ingrp.to(self.dev))
        own8, src, _ = self._flags[key]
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

    def handoff_mtp(self, pool_p, hb_p, grank0: int, group: int, slot_p: int, slot_l: int, pend: deque):
        """Plan 3 (MTP_PREFILL): copy the request's MTP-layer caches and its hidden h_{L-2} from the prefill layout
        (pool_p = (lat, ik, ig, pk), hb_p [S, D]: the engine's `r_mtp_fill` outputs) into this layout (after
        `handoff`, which builds the source flags)."""
        _, src, ingrp = self._flags[(grank0, group)]
        out = self._f("handoff_mtp", r_handoff_mtp)(*pool_p, hb_p, self.slot(slot_p), src, ingrp, *self.pool_mtp,
                                                    self.mtp_h, self.slot(slot_l))
        pend.append(out)
        while len(pend) > _LAG:
            rt.wait(pend.popleft())
        return out

    def mtp_first(self, y, slot: int, p: int, k: int, Cb: int, pend: deque, keep: list | None = None):
        """Plan 3 (MTP_PREFILL): `r_mtp_first` of the request on `slot` at committed length p (y [1] device int32 =
        the token at p - 1; the MTP step at p - 2 from mtp_h[slot]) -> acc [k + 1] = [y, d1 .. dk] (device)."""
        start0 = torch.tensor([p - 2], dtype=torch.int32).to(self.dev)
        mslot1 = self._staged(("mslots", 1), (slot,))
        if keep is not None:
            keep += [y, start0, mslot1]
        out = self._call(f"mtp_first{k}" + _mtag(), r_mtp_first, Cb, y, self.mtp_h, self.slot(slot), self.w_head,
                         self.w_mtp, self.pool_mtp, mslot1, start0, k, Cb, self.cmax, self.cfg.rms_norm_eps)
        pend.append(out)
        while len(pend) > _LAG:
            rt.wait(pend.popleft())
        return out

    def mtp_set_h(self, slot: int, streams, pend: deque):
        """Plan 3 (probes / tests): mtp_h[slot] = the MTP hidden of a one-row step's final streams."""
        out = self._f("mtp_set_h", r_mtp_set_h)(self.mtp_h, self.slot(slot), streams, self.w_head)
        pend.append(out)
        while len(pend) > _LAG:
            rt.wait(pend.popleft())
        return out

    def vspec(self, vids, slot: int, start, nv, Cb: int, kin, kout, kall, a_in, use_in, pend: deque,
              keep: list | None = None):
        """Plan 3 (VFOLD): the verify (`launch_rows` with kslots + dev, VREGIONS "step") and `spec_draft` in ONE launch
        (`r_vspec`) -> (g, spec_draft's outputs...)."""
        k = vids.shape[0] - 1
        B = k + 1
        slots = self._staged("slots", (slot,) * B)
        mslots = self._staged(("mslots", B), (slot,) * B)
        mslot1 = self._staged(("mslots", 1), (slot,))
        if keep is not None:
            keep += [slots, nv, start, kin, kout, mslots, mslot1, a_in, use_in, kall]
        tpm = self.tpm if SUM != "ag" else None
        pat = "".join(p for p, _ in self.segs)
        Ls = tuple(L for _, ls in self.segs for L in ls)
        out = self._call(_vtag() + "vspec_" + pat + _mtag(), r_vspec, Cb, vids, self.w_head, self.cfg.hc_mult, pat,
                         [self.w[L] for L in Ls], [self.pools[L] for L in Ls], slots, start, nv, Cb, "bf16",
                         self.cfg.rms_norm_eps, tpm, (kin, kout), kall, a_in, use_in, self.w_mtp, self.pool_mtp,
                         mslots, mslot1, self.cmax)
        self.last_streams = out[2]
        pend.append(out[-1])
        while len(pend) > _LAG:
            rt.wait(pend.popleft())
        return (out[0],) + tuple(out[3:])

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

    def launch_rows(self, ids, rows, pend: deque, keep: list | None = None, fb=None, kslots=None, dev=None):
        """One decode step of B = len(ids) rows (C2 / C4 plan 1: the profile's fixed row bucket): rows[i] = (slot,
        pos) of real row i (len(rows) <= B; the rest are padding rows on scratch slot 0 at position 0 with n_valid 0,
        as the engine pads). ids [B] int32 (device). Every op of the step is row-wise (the MoE items are (row, expert)
        pairs; the cross-rank sums are AG + a local fixed-order sum per element), so a row's outputs do not depend on
        its batch mates. keep: a list that receives the step's input tensors (the caller holds them until collect).
        fb = (prev_out, idx): the pipelined form (ids None): the tokens are gathered on device from the previous
        step's ids inside the embed region (`r_embed_fb`). -> (ids [B], margins [B], fed ids [B]).
        kslots (plan 13 verify, B > 1): (slot_in [1], slots_out [B]) device int32: the rows are consecutive tokens of
        ONE request (every row's DSA slot the same, positions consecutive); the KDA layers run the chain kernel (row i
        from row i-1's state, row i's post-row state into KDA slot slots_out[i]); region names "v" + the block's."""
        B = int(ids.shape[0] if fb is None else fb[1].shape[0])
        n = len(rows)
        assert 1 <= n <= B, (n, B)
        eps, mix = self.cfg.rms_norm_eps, "bf16"
        cmax = getattr(self, "cmax", self.buckets[-1])
        Cb = self.bucket(min(max(p for _, p in rows), cmax - 1))
        if B == 1:
            slots = self.slot(rows[0][0])
            nv = self.nv
            start = torch.tensor([rows[0][1]], dtype=torch.int32).to(self.dev)
        else:
            for s, _ in rows:
                assert 0 <= s < self.S, (s, self.S)
            slots = self._staged("slots", tuple(s for s, _ in rows) + (0,) * (B - n))
            # plan 13: a verify row past the cache (pos >= cmax: never committed) writes scratch slot 0 instead
            nv = self._staged("n_valid", tuple(1 if p < cmax else 0 for _, p in rows) + (0,) * (B - n))
            start = torch.tensor([p for _, p in rows] + [0] * (B - n), dtype=torch.int32).to(self.dev)
        if dev is not None:  # plan 2 (c1-mtp, device acceptance): the rows' start / n_valid on device, Cb a bound
            assert B > 1 and n == B, (B, n)
            start, nv, Cb = dev
        if keep is not None:
            keep += [slots, nv, start]
        segs = getattr(self, "segs1", self.segs) if B == 1 else self.segs  # C1 plan 4: the regions at R 1 only
        fuse = FUSE_EH and B == 1 and fb is None
        n_seg = len(segs)

        def args(pat, Ls):  # a region's inputs after its pattern and streams
            return ([self.w[L] for L in Ls], [self.pools[L] for L in Ls], slots, start, nv, Cb if "D" in pat else 0,
                    mix, eps)

        if kslots is not None and VREGIONS == "step" and fb is None:  # plan 2: the whole verify in one launch
            assert B > 1, B
            tpm = self.tpm if SUM != "ag" else None
            if keep is not None:
                keep.extend(kslots)
            pat = "".join(p for p, _ in self.segs)
            Ls = tuple(L for _, ls in self.segs for L in ls)
            out = self._call(_vtag() + "step_" + pat, r_vstep, Cb, ids, self.w_head, self.cfg.hc_mult, pat, *args(pat, Ls),
                             tpm, kslots)
            self.last_streams = out[2]
            pend.append(out[0])
            while len(pend) > _LAG:
                rt.wait(pend.popleft())
            return out[0], out[1], ids
        if fuse and n_seg == 1:  # "step" + FUSE_EH: the whole step in one launch
            out = self._call("step_" + segs[0][0], r_step, Cb, ids, self.w_head, self.cfg.hc_mult, segs[0][0],
                             *args(*segs[0]))
            self.last_streams = out[2]
            pend.append(out[0])
            while len(pend) > _LAG:
                rt.wait(pend.popleft())
            return out[0], out[1], ids
        i0, i1 = 0, n_seg
        if fuse:
            streams = self._call("first_" + segs[0][0], r_step_first, Cb, ids, self.w_head, self.cfg.hc_mult,
                                 segs[0][0], *args(*segs[0]))
            i0, i1 = 1, n_seg - 1
        elif fb is None:
            streams = self._call("embed", r_embed, Cb, ids, self.w_head, self.cfg.hc_mult)
        else:
            streams, ids = self._call("embed_fb", r_embed_fb, Cb, fb[0], fb[1], self.w_head, self.cfg.hc_mult)
        pend.append(streams)
        ar = (self.tpm,) if B > 1 and SUM != "ag" else ()  # C4 plan 2: all_reduce sums at R > 1
        vp = ""
        if kslots is not None:  # plan 13: the verify's KDA chain slots (after tpm, which may be None)
            assert B > 1 and not fuse, B
            ar, vp = (ar[0] if ar else None, kslots), _vtag()  # (plan 2: + the gather / one-row MoE flags)
            keep is not None and keep.extend(kslots)
        for pat, Ls in segs[i0:i1]:
            streams = self._call(f"{vp}blk_{pat}", r_block, Cb, pat, streams, *args(pat, Ls), *ar)
            pend.append(streams)
            if len(pend) > _LAG:
                rt.wait(pend.popleft())
        if fuse:
            out = self._call("last_" + segs[-1][0], r_step_last, Cb, segs[-1][0], streams, *args(*segs[-1]),
                             self.w_head)
            streams = out[2]
        else:
            hx = (HEAD1,) if kslots is not None else ()  # plan 2 (c1-mtp): the verify head's merged AG
            out = self._call("vhead" if kslots is not None else "head", r_head, Cb, streams, self.w_head, *hx)
        self.last_streams = streams
        pend.append(out[0])
        while len(pend) > _LAG:
            rt.wait(pend.popleft())
        return out[0], out[1], ids

    def _mtp_rows(self, rows):
        """(slots, start, n_valid, Cb) device inputs of MTP rows [(slot, pos)] (pos >= cmax: n_valid 0)."""
        R = len(rows)
        slots = self._staged(("mslots", R), tuple(s for s, _ in rows))
        nv = self._staged(("mnv", R), tuple(1 if p < self.cmax else 0 for _, p in rows))
        start = torch.tensor([min(p, self.cmax - 1) for _, p in rows], dtype=torch.int32).to(self.dev)
        return slots, start, nv, self.bucket(min(max(p for _, p in rows), self.cmax - 1))

    def mtp_launch(self, ids, streams, rows, pend: deque, keep: list | None = None):
        """Plan 13: the MTP layer over R = len(rows) rows (rows[i] = (request slot, position)); ids [R] device int32 =
        each row's next token, streams [R, 4, D] = the main step's final streams of those rows -> (draft ids [R],
        margins [R], z [R, D])."""
        R = len(rows)
        slots, start, nv, Cb = self._mtp_rows(rows)
        if keep is not None:
            keep += [slots, start, nv]
        tpm = self.tpm if R > 1 and SUM != "ag" else None
        out = self._call(f"mtp{R}" + _mtag(), r_mtp, Cb, ids, streams, self.w_head,
                         self.w_mtp, self.pool_mtp, slots, start, nv,
                         Cb, self.cfg.rms_norm_eps, tpm)
        pend.append(out[0])
        while len(pend) > _LAG:
            rt.wait(pend.popleft())
        return out

    def mtp_next(self, prev_ids, prev_z, sel, slot: int, pos: int, pend: deque, keep: list | None = None):
        """Plan 13: one draft step from row `sel` ([1] device int32) of the previous MTP step's outputs, at
        (slot, pos) -> (ids [1], margins [1], z [1, D])."""
        slots, start, nv, Cb = self._mtp_rows([(slot, pos)])
        if keep is not None:
            keep += [slots, start, nv, sel]
        out = self._call("mtp_next" + _mtag(), r_mtp_next, Cb, prev_ids, prev_z, sel, self.w_head, self.w_mtp, self.pool_mtp,
                         slots, start, nv, Cb, self.cfg.rms_norm_eps)
        pend.append(out[0])
        while len(pend) > _LAG:
            rt.wait(pend.popleft())
        return out

    def mtp_ext(self, vids, g, idx, a_sel, streams, rows, pend: deque, keep: list | None = None):
        """Plan 13: `r_mtp_ext` over the verify's rows -> (draft ids [R], margins, z, acc [2])."""
        R = len(rows)
        slots, start, nv, Cb = self._mtp_rows(rows)
        if keep is not None:
            keep += [slots, start, nv, idx, a_sel]
        tpm = self.tpm if R > 1 and SUM != "ag" else None
        out = self._call(f"mtp_ext{R}" + _mtag(), r_mtp_ext, Cb, vids, g, idx, a_sel, streams,
                         self.w_head, self.w_mtp,
                         self.pool_mtp, slots, start, nv, Cb, self.cfg.rms_norm_eps, tpm)
        pend.append(out[0])
        while len(pend) > _LAG:
            rt.wait(pend.popleft())
        return out

    def mtp_next_acc(self, prev_ids, prev_z, sel, acc, slot: int, pos: int, pend: deque, keep: list | None = None):
        """Plan 13: `r_mtp_next_acc` at (slot, pos) -> (ids [1], margins, z, acc + [id])."""
        slots, start, nv, Cb = self._mtp_rows([(slot, pos)])
        if keep is not None:
            keep += [slots, start, nv, sel]
        out = self._call("mtp_next_acc" + _mtag(), r_mtp_next_acc, Cb, prev_ids, prev_z, sel, acc, self.w_head, self.w_mtp,
                         self.pool_mtp, slots, start, nv, Cb, self.cfg.rms_norm_eps)
        pend.append(out[0])
        while len(pend) > _LAG:
            rt.wait(pend.popleft())
        return out

    def mtp_draft(self, vids, g, idx, a_sel, sel0, streams, rows, rows1, pend: deque, keep: list | None = None):
        """Plan 2 of glm-8k1k-c1-mtp (DRAFT1): `r_mtp_draft` in one launch: the extend over the verify's rows `rows`,
        then one-row steps at rows1 [(slot, pos)] x (k - 1) -> acc [k + 1] (device: g_a + the k drafts)."""
        R = len(rows)
        slots, start, nv, Cb = self._mtp_rows(rows)
        slots1, start1, nv1, Cb1 = self._mtp_rows(rows1)
        Cb = max(Cb, Cb1)
        if keep is not None:
            keep += [slots, start, nv, slots1, start1, nv1, idx, a_sel, sel0]
        tpm = self.tpm if R > 1 and SUM != "ag" else None
        out = self._call(f"mtp_draft{R}_{len(rows1)}" + _mtag(), r_mtp_draft, Cb, vids, g, idx, a_sel, sel0, streams, self.w_head,
                         self.w_mtp, self.pool_mtp, slots, start, nv, slots1, start1, nv1, Cb, self.cfg.rms_norm_eps,
                         tpm)
        pend.append(out)
        while len(pend) > _LAG:
            rt.wait(pend.popleft())
        return out

    def spec_draft(self, vids, g, start, kout, kall, a_in, use_in, streams, slot: int, Cb: int, pend: deque,
                   keep: list | None = None):
        """Plan 2 (c1-mtp, DEVACC): `r_spec_draft` in one launch -> (acc, start_next, nv_next, kin_next, kout_next,
        info)."""
        k = vids.shape[0] - 1
        mslots = self._staged(("mslots", k + 1), (slot,) * (k + 1))
        mslot1 = self._staged(("mslots", 1), (slot,))
        if keep is not None:
            keep += [mslots, mslot1, a_in, use_in, kall]
        tpm = self.tpm if SUM != "ag" else None
        out = self._call(f"spec_draft{k + 1}" + _mtag(), r_spec_draft, Cb, vids, g, start, kout, kall, a_in, use_in,
                         streams, self.w_head, self.w_mtp, self.pool_mtp, mslots, mslot1, Cb, self.cmax,
                         self.cfg.rms_norm_eps, tpm)
        pend.append(out[5])
        while len(pend) > _LAG:
            rt.wait(pend.popleft())
        return out

    def mtp_reset(self, slot: int, pend: deque):
        """Plan 13: zero request slot `slot` of the MTP layer's caches (a new request: no state of an earlier one)."""
        out = self._f("mtp_reset", r_mtp_reset)(*self.pool_mtp, self.mtp_h, self.slot(slot))
        pend.append(out)
        while len(pend) > _LAG:
            rt.wait(pend.popleft())
        return out


def r_embed_fb(prev_out, idx, w_head, hc: int):
    """C2 / C4 plan 1: the embed of a step whose tokens are the previous step's on-device ids [B'] (pipelined decode):
    fed[i] = prev_out[idx[i]], idx[i] = B' for a padding row (token 0, as the host pads) -> (streams as r_embed,
    fed [B])."""
    src = torch.cat([prev_out, torch.zeros(1, dtype=prev_out.dtype, device=prev_out.device)])
    fed = src[idx.long()]
    return r_embed(fed, w_head, hc), fed


L64Engine = L64Decode  # the stage-2 probe's name


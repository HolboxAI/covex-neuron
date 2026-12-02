"""C1 plan 1 (mHC sub-step): decode mHC kernels for the 64-rank latency decode (`engine/l64.py`) at 1-4 rows (any
N <= 16): round 19's fused20 kernels (`mhc_nki.py`) with a shorter head and, at the call site, one launch per mHC
site. The same math, instruction for instruction.

Where the time goes (j3 / j4 / j9: ~90 us per layer in-region at 1 row, ~4 ms of the 14.83 ms C1 step; round 19's
NTFF, mhc_nki.md "Short-chain decode kernels"): per kernel ~8 us preamble, the 768 KB fnT load landing ~7 us after
issue (the projection waits for both of its 384 KB partition-half DMAs), and the Sinkhorn tail (117 dependent VectorE
instructions at ~0.19 us); three launches per layer (hc_pre_norm, the attention->FFN boundary, the FFN's hc_post).

What this module changes:
  1. fnT in K-chunks (`chunks`, default one per projection block: 8 x 96 KB at N <= 8): separate SBUF tiles, so
     projection block b waits only for its own chunk and the chunks spread over more DMA queues (fused20: every block
     waits for both 384 KB halves). The projection's matmuls, operands and accumulation order are fused20's.
  2. (bench arm `psum`) the Sinkhorn's comb tile in PSUM (the reciprocal / sums in SBUF): the same instructions on
     the same fp32 values; a probe of whether VectorE's dependent-instruction latency is lower on PSUM operands.
  3. (call site, `engine/l64.py`) the FFN block's hc_post is folded into the next layer's hc_pre_norm inside a decode
     block: `hc_post_pre_norm21_tkg` with the next layer's ATTENTION weights (the boundary kernel is generic in its
     weights), so a layer runs 2 mHC launches instead of 3 (the block's last layer keeps hc_post20_tkg).
What it cannot change (CPU-side finding, neuronx-cc ISA validation): a Sinkhorn normalization needs 3 dependent
VectorE instructions (sum, reciprocal, multiply). The DVE / GpSimd ALUs have no divide (tensor_tensor,
scalar_tensor_tensor, tensor_scalar: `has_valid_scalar_tensor_tensor_op` fails for divide and power), and a unary
reciprocal cannot be an ALU stage of scalar_tensor_tensor (binary ops only), so (1 / s) x comb stays 2 instructions.

Measured (j12, one LNC2 core; mhc_nki.md "C1 plan 1 mHC sub-step"): steps 1 and 2 change no kernel time (N 1 / 2 /
4, isolated and in a 4-layer block: within +-1%); step 3 (the fold, with fused20's kernels or these) saves 2.9% / 4.2%
/ 0% of the per-layer mHC at N 1 / 2 / 4 (88.8 -> 86.2 us at N 1). So the l64 decode keeps fused20's kernels
(`l64.MHC = "fused20"`) and takes the fold; the variants stay as bench arms.

Numerics: every output (h, the new streams, the coefficient tensor [128, N, 24] replicated) is fused20's bit for bit
(the same instructions on the same values; only DMA splitting and the comb tile's buffer differ): checked under the
NKI simulator and neuronx-cc + BIRSim (tests/test_mhc_l64_nki.py) and on device (bench/bench_mhc_l64.py).
Deterministic (static DMAs, fixed order); no reduction spans rows.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

import os

from .mhc_nki import (EPS, HC, HC_EPS, ITERS, N_MAX, NC, PMAX, _block, _collapse20, _collapse_g, _diag_mask,
                      _load_post_comb20, _load_pre_consts20, _norm_rows, _norm_rows_g, _post_mix, _pre_mix20,
                      _pre_setup20, _sinkhorn20, _split3, _store_coef20)


def _name(f, name: str):
    """Name a factory-made kernel variant: __name__ AND __qualname__. j23: lite's NKI compile-cache key
    (`nki_cache.create_nki_cache_key`) covers the entry's file, __qualname__, source text and argument shapes, not its
    closure, so every variant of a factory (same source, qualname `make_gather_kernels.<locals>.gsum_tkg`) reused the
    first variant compiled in the process: in j19 / j21 / j23 every gsum ran the n 1 kernel (each rank's sum = rank 0's
    partial) and every phase c arm the first arm's kernel."""
    f.__name__ = f.__qualname__ = name
    return f


def _load_pre_consts21(fnT, cst, K, chunks):
    """fw: `chunks` tiles [128, K / chunks, 24] bf16 (fnT's k range [c K / chunks, (c + 1) K / chunks)), cs [128, 48]."""
    kc = K // chunks
    fws = []
    for c in range(chunks):
        t = nl.ndarray((PMAX, kc, NC), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=fnT.ap(pattern=[[K * NC, PMAX], [NC, kc], [1, NC]], offset=c * kc * NC))
        fws.append(t)
    cs = nl.ndarray((PMAX, 2 * NC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cs, src=cst)
    return fws, cs


def _pre_mix21(xs, fws, cs, ones, mask, N, D, K):
    """fused20's `_pre_mix20` with fnT in chunk tiles (block b reads its chunk): the same instructions, operands and
    order -> (z [128, N, 6, 4], cf [128, N, 6, 4] with pre | post), replicated on every partition."""
    f32, bf16 = nl.float32, xs.dtype
    G = NC // HC
    B = _block(N, K)
    NB = N * B
    kc = K // len(fws)
    kernel_assert(kc % B == 0, f"fnT chunk {kc} not a multiple of the projection block {B}")

    xv = xs.reshape((PMAX, N, K))
    sq = nl.ndarray((PMAX, N, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=xv, data2=xv, op=nl.multiply, engine=nisa.engine.vector)
    ss = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=2)
    sp = [nl.ndarray((PMAX, N), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(sp, ss, nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf))
    ps_t = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_t, stationary=ones, moving=sp[i], accumulate=i > 0)
    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rs, data=ps_t, op0=nl.multiply, operand0=1.0 / (HC * D), op1=nl.add, operand1=EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    xn2 = nl.ndarray((PMAX, K * N), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xn2.reshape((PMAX, K, N)), data1=xv.permute((0, 2, 1)),
                       data2=rs.expand_dim(1).broadcast(1, K), op=nl.multiply, engine=nisa.engine.vector)

    ps_o = nl.ndarray((NB, B, NC), dtype=f32, buffer=nl.psum)
    for b in range(K // B):
        c, o = (b * B) // kc, (b * B) % kc
        nisa.nc_matmul(dst=ps_o, stationary=xn2[:, b * B * N:(b + 1) * B * N], moving=fws[c][:, o:o + B, :],
                       accumulate=b > 0)
    dg = nl.ndarray((NB, N, NC, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=dg, data1=ps_o.permute((0, 2, 1)).expand_dim(1).broadcast(1, N), data2=mask,
                       op=nl.multiply, engine=nisa.engine.vector)
    pt = nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=pt, op=nl.add, data=dg, axis=3)
    pp = [nl.ndarray((NB, N, NC), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(pp, pt, nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf))
    ps_m = nl.ndarray((PMAX, N, NC), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_m, stationary=ones[0:NB, :], moving=pp[i], accumulate=i > 0)

    z = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=ps_m, data2=cs[:, NC:2 * NC].expand_dim(1).broadcast(1, N), op=nl.multiply,
                       engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=z, data1=z, data2=cs[:, 0:NC].expand_dim(1).broadcast(1, N), op=nl.add,
                       engine=nisa.engine.vector)
    cf = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    sg = nl.ndarray((PMAX, N, 2, HC), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.sigmoid, data=z[:, :, 0:2, :])
    nisa.tensor_scalar(dst=cf[:, :, 0, :], data=sg[:, :, 0, :], op0=nl.add, operand0=HC_EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=cf[:, :, 1, :], data=sg[:, :, 1, :], op0=nl.multiply, operand0=2.0,
                       engine=nisa.engine.vector)
    return z, cf


def _sinkhorn_psum(z, N):
    """`_sinkhorn20` with the bordered comb tile c5 in PSUM (sums / reciprocals in SBUF: VectorE may not read two PSUM
    operands): the same instructions in the same order on the same fp32 values, then one copy of c5 to SBUF for the
    coefficient store -> c5 [128, N, 5, 5] fp32 in SBUF."""
    f32 = nl.float32
    G = NC // HC
    zc = z[:, :, 2:G, :]
    r4 = nl.ndarray((PMAX, N, HC), dtype=f32, buffer=nl.sbuf)
    ex = nl.ndarray((PMAX, N, HC, HC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=r4, op=nl.maximum, data=zc, axis=3)
    nisa.tensor_tensor(dst=ex, data1=zc, data2=r4.expand_dim(3).broadcast(3, HC), op=nl.subtract,
                       engine=nisa.engine.vector)
    nisa.activation(dst=ex, op=nl.exp, data=ex)
    nisa.tensor_reduce(dst=r4, op=nl.add, data=ex, axis=3)
    c5 = nl.ndarray((PMAX, N, HC + 1, HC + 1), dtype=f32, buffer=nl.psum)
    nisa.memset(dst=c5, value=HC_EPS, engine=nisa.engine.vector)
    cb = c5[:, :, 0:HC, 0:HC]
    nisa.reciprocal(dst=r4, data=r4)
    nisa.tensor_tensor(dst=cb, data1=ex, data2=r4.expand_dim(3).broadcast(3, HC), op=nl.multiply,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=cb, data=cb, op0=nl.add, operand0=HC_EPS, engine=nisa.engine.vector)

    def normalize(axis):
        if axis == 3:
            nisa.tensor_reduce(dst=r4, op=nl.add, data=c5[:, :, 0:HC, :], axis=3)
        else:
            nisa.tensor_reduce(dst=r4, op=nl.add, data=c5[:, :, :, 0:HC].permute((0, 1, 3, 2)), axis=3)
        nisa.reciprocal(dst=r4, data=r4)
        nisa.tensor_tensor(dst=cb, data1=cb, data2=r4.expand_dim(axis).broadcast(axis, HC), op=nl.multiply,
                           engine=nisa.engine.vector)

    normalize(2)
    for _ in range(ITERS - 1):
        normalize(3)
        normalize(2)
    out = nl.ndarray((PMAX, N, HC + 1, HC + 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=out, src=c5, engine=nisa.engine.vector)
    return out


def _setup21(N, K):
    ones = nl.ndarray((PMAX, PMAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    return ones, _diag_mask(N, _block(N, K))


def make_kernels(chunks: int = 0, psum: bool = False):
    """(hc_pre_norm21_tkg, hc_post_pre_norm21_tkg) for one variant: fnT in `chunks` K-chunks (0: one per projection
    block, K / B), the Sinkhorn comb tile in PSUM if `psum`. Plain functions (the caller applies nki.jit)."""

    def nch(N, K):
        return K // _block(N, K) if chunks == 0 else chunks

    def sinkhorn(z, N):
        return _sinkhorn_psum(z, N) if psum else _sinkhorn20(z, N)

    def hc_pre_norm21_tkg(streams, fnT, cst, nw):
        """hc_pre_norm20_tkg with the chunked fnT -> (h [N, D] bf16, coef [128, N, 24] fp32 replicated)."""
        N, H4, D = streams.shape
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        p = nl.program_id(0) if nl.program_ndim() else 0
        kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0,
                      f"hc_pre_norm21_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: "
                      f"{tuple(streams.shape)}")
        Q = D // PMAX
        K = HC * Q
        kernel_assert(tuple(fnT.shape) == (PMAX, K * NC) and tuple(cst.shape) == (PMAX, 2 * NC)
                      and tuple(nw.shape) == (D,), f"fnT / cst / nw shapes {tuple(fnT.shape)} / {tuple(cst.shape)} / "
                      f"{tuple(nw.shape)}")
        bf16 = streams.dtype
        Ph = PMAX // nprog

        h = nl.ndarray((N, D), dtype=bf16, buffer=nl.shared_hbm)
        coef = nl.ndarray((PMAX, N, NC), dtype=nl.float32, buffer=nl.shared_hbm)

        xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=0))
        fws, cs = _load_pre_consts21(fnT, cst, K, nch(N, K))
        nwt = nl.ndarray((PMAX, Q), dtype=nw.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=nwt, src=nw.ap(pattern=[[Q, PMAX], [1, Q]], offset=0))
        ones, mask = _setup21(N, K)

        z, cf = _pre_mix21(xs, fws, cs, ones, mask, N, D, K)
        cb16 = _collapse_g(xs, cf, N, Q)
        hb = _norm_rows_g(cb16, nwt, ones, N, Q, D)
        nisa.dma_copy(dst=h.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=hb[p * Ph:(p + 1) * Ph])
        c5 = sinkhorn(z, N)
        _store_coef20(coef, cf, c5, N, p, Ph)
        return h, coef

    def hc_post_pre_norm21_tkg(y, streams, coef_in, fnT, cst, nw):
        """hc_post_pre_norm20_tkg with the chunked fnT: a block's hc_post (post | comb of coef_in [128, N, 24]), then
        the next block's hc_pre_norm (fnT / cst / nw: the FFN block's, or at the l64 layer boundary the next layer's
        attention block's) -> (out [N, 4, D] bf16, h [N, D] bf16, coef [128, N, 24] fp32 replicated)."""
        N, H4, D = streams.shape
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        p = nl.program_id(0) if nl.program_ndim() else 0
        kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0 and tuple(y.shape) == (N, D),
                      f"hc_post_pre_norm21_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: "
                      f"{tuple(streams.shape)}, y {tuple(y.shape)}")
        Q = D // PMAX
        K = HC * Q
        kernel_assert(tuple(coef_in.shape) == (PMAX, N, NC) and tuple(fnT.shape) == (PMAX, K * NC)
                      and tuple(cst.shape) == (PMAX, 2 * NC) and tuple(nw.shape) == (D,),
                      f"coef_in / fnT / cst / nw shapes {tuple(coef_in.shape)} / {tuple(fnT.shape)} / "
                      f"{tuple(cst.shape)} / {tuple(nw.shape)}")
        f32, bf16 = nl.float32, streams.dtype
        Ph = PMAX // nprog

        out = nl.ndarray((N, HC, D), dtype=bf16, buffer=nl.shared_hbm)
        h = nl.ndarray((N, D), dtype=bf16, buffer=nl.shared_hbm)
        coef = nl.ndarray((PMAX, N, NC), dtype=f32, buffer=nl.shared_hbm)

        xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=0))
        ys = nl.ndarray((PMAX, N, Q), dtype=y.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=ys, src=y.ap(pattern=[[Q, PMAX], [D, N], [1, Q]], offset=0))
        cfin = _load_post_comb20(coef_in, N)
        fws, cs = _load_pre_consts21(fnT, cst, K, nch(N, K))
        nwt = nl.ndarray((PMAX, Q), dtype=nw.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=nwt, src=nw.ap(pattern=[[Q, PMAX], [1, Q]], offset=0))
        ones, mask = _setup21(N, K)

        ob = _post_mix(ys, xs, cfin, N, Q)
        nisa.dma_copy(dst=out.ap(pattern=[[Q, Ph], [HC * D, N], [D, HC], [1, Q]], offset=p * Ph * Q),
                      src=ob[p * Ph:(p + 1) * Ph])

        z, cf = _pre_mix21(ob, fws, cs, ones, mask, N, D, K)
        cb16 = _collapse_g(ob, cf, N, Q)
        hb = _norm_rows_g(cb16, nwt, ones, N, Q, D)
        nisa.dma_copy(dst=h.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=hb[p * Ph:(p + 1) * Ph])
        c5 = sinkhorn(z, N)
        _store_coef20(coef, cf, c5, N, p, Ph)
        return out, h, coef

    tag = f"c{chunks}" + ("p" if psum else "")
    _name(hc_pre_norm21_tkg, f"hc_pre_norm21_{tag}_tkg")  # (j23: __qualname__ too, or the variants share a cache key)
    _name(hc_post_pre_norm21_tkg, f"hc_post_pre_norm21_{tag}_tkg")
    return hc_pre_norm21_tkg, hc_post_pre_norm21_tkg


# ------------------------------------------------------------------------------------------- plan 2: split Sinkhorn
# c1 plan 2: the boundary kernels without their Sinkhorn tail (~23 us of 117 dependent VectorE instructions), which
# moves into its own kernel `comb20_tkg`. Nothing reads a site's comb until the NEXT boundary kernel (its hc_post),
# after the site's attention / FFN kernel and AG(world) + sum, so the call site (`engine/l64.py`, MHC_SPLIT) issues
# comb20 right after the attention / FFN kernel and before `_gsum`: the Sinkhorn may run while the all-gather is in
# flight instead of delaying h. The "z" kernels are fused20's (`hc_pre_norm20_tkg` / `hc_post_pre_norm20_tkg`)
# instruction for instruction minus `_sinkhorn20`; their coefficient tensor holds pre | post and, in the comb columns,
# the RAW comb logits z (fp32, row-major [i, j]). comb20_tkg loads it (a plain fp32 DMA: the same bits), runs the same
# `_sinkhorn20` on the same values and stores pre | post | comb exactly as `_store_coef20` does: bitwise fused20's coef.
# Measured (j17): no gain. neuronx-cc runs comb20 after the AG, not during it (the engines idle through every AG), so
# the 64-rank step got slower (14.68 -> 16.52 ms); l64.MHC_SPLIT stays off (mhc_nki.md "C1 plan 2").


def _store_coef_z(coef, cf, z, N, p, Ph):
    """coef[part, n] = pre | post | z_comb [i, j] (raw logits) for program p's partitions (two DMAs)."""
    nisa.dma_copy(dst=coef.ap(pattern=[[N * NC, Ph], [NC, N], [1, 2 * HC]], offset=p * Ph * N * NC),
                  src=cf[p * Ph:(p + 1) * Ph, :, 0:2, :])
    nisa.dma_copy(dst=coef.ap(pattern=[[N * NC, Ph], [NC, N], [HC, HC], [1, HC]], offset=p * Ph * N * NC + 2 * HC),
                  src=z[p * Ph:(p + 1) * Ph, :, 2:NC // HC, :])


def hc_pre_norm20z_tkg(streams, fnT, cst, nw):
    """hc_pre_norm20_tkg without the Sinkhorn -> (h [N, D] bf16, coefz [128, N, 24] fp32: pre | post | z_comb)."""
    N, H4, D = streams.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0,
                  f"hc_pre_norm20z_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: "
                  f"{tuple(streams.shape)}")
    Q = D // PMAX
    K = HC * Q
    kernel_assert(tuple(fnT.shape) == (PMAX, K * NC) and tuple(cst.shape) == (PMAX, 2 * NC)
                  and tuple(nw.shape) == (D,), f"fnT / cst / nw shapes {tuple(fnT.shape)} / {tuple(cst.shape)} / "
                  f"{tuple(nw.shape)}")
    bf16 = streams.dtype
    Ph = PMAX // nprog

    h = nl.ndarray((N, D), dtype=bf16, buffer=nl.shared_hbm)
    coef = nl.ndarray((PMAX, N, NC), dtype=nl.float32, buffer=nl.shared_hbm)

    xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=0))
    fw, cs = _load_pre_consts20(fnT, cst, K)
    nwt = nl.ndarray((PMAX, Q), dtype=nw.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=nwt, src=nw.ap(pattern=[[Q, PMAX], [1, Q]], offset=0))
    ones, mask = _pre_setup20(N, K)

    z, cf = _pre_mix20(xs, fw, cs, ones, mask, N, D, K)
    _store_coef_z(coef, cf, z, N, p, Ph)  # the comb logits leave first: comb20 can start before h is ready
    cb16 = _collapse_g(xs, cf, N, Q)
    hb = _norm_rows_g(cb16, nwt, ones, N, Q, D)
    nisa.dma_copy(dst=h.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=hb[p * Ph:(p + 1) * Ph])
    return h, coef


def hc_post_pre_norm20z_tkg(y, streams, coef_in, fnT, cst, nw):
    """hc_post_pre_norm20_tkg without the Sinkhorn of the next block; coef_in: a comb20 output (pre | post | comb)
    -> (out [N, 4, D] bf16, h [N, D] bf16, coefz [128, N, 24] fp32: pre | post | z_comb)."""
    N, H4, D = streams.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0 and tuple(y.shape) == (N, D),
                  f"hc_post_pre_norm20z_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: "
                  f"{tuple(streams.shape)}, y {tuple(y.shape)}")
    Q = D // PMAX
    K = HC * Q
    kernel_assert(tuple(coef_in.shape) == (PMAX, N, NC) and tuple(fnT.shape) == (PMAX, K * NC)
                  and tuple(cst.shape) == (PMAX, 2 * NC) and tuple(nw.shape) == (D,),
                  f"coef_in / fnT / cst / nw shapes {tuple(coef_in.shape)} / {tuple(fnT.shape)} / {tuple(cst.shape)} "
                  f"/ {tuple(nw.shape)}")
    f32, bf16 = nl.float32, streams.dtype
    Ph = PMAX // nprog

    out = nl.ndarray((N, HC, D), dtype=bf16, buffer=nl.shared_hbm)
    h = nl.ndarray((N, D), dtype=bf16, buffer=nl.shared_hbm)
    coef = nl.ndarray((PMAX, N, NC), dtype=f32, buffer=nl.shared_hbm)

    xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=0))
    ys = nl.ndarray((PMAX, N, Q), dtype=y.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=ys, src=y.ap(pattern=[[Q, PMAX], [D, N], [1, Q]], offset=0))
    cfin = _load_post_comb20(coef_in, N)
    fw, cs = _load_pre_consts20(fnT, cst, K)
    nwt = nl.ndarray((PMAX, Q), dtype=nw.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=nwt, src=nw.ap(pattern=[[Q, PMAX], [1, Q]], offset=0))
    ones, mask = _pre_setup20(N, K)

    ob = _post_mix(ys, xs, cfin, N, Q)
    nisa.dma_copy(dst=out.ap(pattern=[[Q, Ph], [HC * D, N], [D, HC], [1, Q]], offset=p * Ph * Q),
                  src=ob[p * Ph:(p + 1) * Ph])

    z, cf = _pre_mix20(ob, fw, cs, ones, mask, N, D, K)
    _store_coef_z(coef, cf, z, N, p, Ph)
    cb16 = _collapse_g(ob, cf, N, Q)
    hb = _norm_rows_g(cb16, nwt, ones, N, Q, D)
    nisa.dma_copy(dst=h.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=hb[p * Ph:(p + 1) * Ph])
    return out, h, coef


def comb20_tkg(coefz):
    """The split Sinkhorn: coefz [128, N, 24] (pre | post | z_comb, a z kernel's output) -> coef [128, N, 24] fp32
    (pre | post | comb), bitwise the fused20 kernel's coefficient tensor: the same `_sinkhorn20` on the same fp32 z."""
    PM, N, nc = coefz.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(PM == PMAX and nc == NC and 0 < N <= N_MAX and PMAX % nprog == 0,
                  f"comb20_tkg needs coefz [{PMAX}, N <= {N_MAX}, {NC}]: {tuple(coefz.shape)}")
    Ph = PMAX // nprog
    G = NC // HC
    coef = nl.ndarray((PMAX, N, NC), dtype=nl.float32, buffer=nl.shared_hbm)
    t = nl.ndarray((PMAX, N, G, HC), dtype=nl.float32, buffer=nl.sbuf)  # pre | post | z (the replicated rows)
    nisa.dma_copy(dst=t, src=coefz.ap(pattern=[[N * NC, PMAX], [NC, N], [HC, G], [1, HC]], offset=0))
    c5 = _sinkhorn20(t, N)
    _store_coef20(coef, t, c5, N, p, Ph)
    return coef


# ------------------------------------------------------------------------------------------- plan 3: in-kernel gather
# c1 plan 3: each l64 site's AG(world) + fixed-order fp32 sum moves out of the XLA graph into the mHC boundary kernel
# that consumes it (`nki.collectives.all_gather`, DMA engine), and the PREVIOUS boundary's 20-iteration Sinkhorn
# (deferred: the z kernels store the raw comb logits) runs on VectorE while that gather is in flight. j17: in-graph,
# every compute engine idles through each ~32 us AG and neuronx-cc never places graph work inside it; inside one kernel
# the collective's DMA and the VectorE Sinkhorn have no dependency, so the engines' queues overlap them.
#   gpost_pre_norm20z_tkg(part, streams, coefz_prev, fnT, cst, nw): AG(part) -> comb_prev = _sinkhorn20(z_prev) ->
#       y = sum of the gathered partials of ranks 0..n-1 (a pairwise tree of VectorE adds, fixed order, the same NEFF
#       and inputs on every rank -> every rank bitwise the same y) -> hc_post(y, streams, post_prev | comb_prev) -> the next
#       block's hc_pre_norm without its Sinkhorn -> (out, h, coefz) as hc_post_pre_norm20z_tkg.
#   gpost20_tkg(part, streams, coefz_prev): the block end: AG + Sinkhorn + hc_post (each program its D half).
# With a 1-rank world (the simulator's default communicator) the sum is the partial itself and both kernels are the
# z kernel + comb20 path bit for bit (the same instructions on the same values). The fp32 sum differs from today's
# torch `.sum(0)` only in its (fixed, rank-independent) order.
# Gather modes: "sbuf" (the partial DMA'd to an SBUF tile [128, N * Q] and gathered SBUF -> SBUF [128, W * N * Q]; each
# LNC2 program gathers its own tile), "hbm" (the kernel's HBM input gathered into a shared HBM [W * N, D], then the n
# ranks' rows DMA'd into SBUF).
WORLD = 64
GATHER_MODES = ("sbuf", "hbm", "ar")
# Plan 2 (C1 MTP, glm-8k1k-c1-mtp): at N > 1 rows (the 4-row verify) the "ar" mode reduces the partial in the
# column-block-major layout (element (n, d) at offset (d // AR_BQ) N AR_BQ + n AR_BQ + d % AR_BQ; C4 plan 2's
# [128, R, 32] idea at block AR_BQ): every power-of-2 split of the buffer into chunks of >= N AR_BQ elements holds
# whole column blocks of every row, so a row's reduction order does not depend on its position or its mates (the
# row-major [N, D] all_reduce's does: C4 plan 2 j7). The permute is one HBM -> HBM DMA inside the kernel; the sum is
# read back into the kernel's [128, N, Q] tile with the inverse pattern. N 1 keeps the row-major buffer (unchanged).
AR_BQ = int(os.environ.get("GLM_L64_AR_BQ", "16"))
assert AR_BQ in (8, 16), AR_BQ  # <= the kernels' Q (gpost: 16 per LNC2 program half)
# "ar" (j22: an in-kernel all_reduce(add) was bitwise the true sum): all_reduce of the HBM partial within replica groups of
# n contiguous ranks ([[0..n-1], [n..2n-1], ..]; at n 32 the two halves hold identical attention partials, so every rank
# gets the same sum), then a DMA of the result to SBUF. The summation order is the collective's, not `_tree_sum`'s.


def _tree_sum(g, n, B, ys):
    """ys [128, N, Q] = the sum of the n contiguous blocks g[:, i B:(i + 1) B] (n a power of two) as a pairwise tree
    of contiguous-slice VectorE adds (block i + n/2 onto block i, halving): a fixed order, the same on every rank.
    j21 / j22: a single tensor_reduce over the rank axis as a permuted (non-innermost) view returned block 0 alone on
    device (the simulator and BIRSim summed it), while the raw gathered blocks were all correct."""
    f32 = nl.float32
    kernel_assert(n & (n - 1) == 0, f"tree sum needs a power-of-two rank count: {n}")
    flat = ys.reshape((PMAX, B))
    if n == 1:
        nisa.tensor_copy(dst=flat, src=g[:, 0:B], engine=nisa.engine.vector)
        return
    cur, m = g, n
    while m > 1:
        h = m // 2
        dst = flat if h == 1 else nl.ndarray((PMAX, h * B), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=dst, data1=cur[:, 0:h * B], data2=cur[:, h * B:2 * h * B], op=nl.add,
                           engine=nisa.engine.vector)
        cur, m = dst, h


def _gather_issue(part, N, D, Q, off, world, n, mode):
    """Issue AG(world) of this rank's fp32 partial part [N, D] (the columns d = off + part_idx * Q + q) and return
    finish() -> ys [128, N, Q] fp32: the sum over ranks 0..n-1 (`_tree_sum`: fixed order) (call it after the work that
    should overlap the gather)."""
    import nki.collectives as ncc

    f32 = nl.float32
    n = min(n, world)
    B = N * Q
    rg = ncc.ReplicaGroup.from_partition_op(world, ncc.rg_partition_op.bitwise_and, 0)  # [[0, .., world - 1]]
    if mode == "ar":
        grp = ncc.ReplicaGroup.from_partition_op(world, ncc.rg_partition_op.div, n)
        if N > 1:  # plan 2 (C1 MTP): the all_reduce on the column-block-major buffer (`AR_BQ`), not row-major
            bq = AR_BQ
            kernel_assert(Q % bq == 0 and off % bq == 0 and D % bq == 0, f"AR_BQ {bq} must divide Q {Q} / off {off}")
            blk = nl.ndarray((N, D), dtype=f32, buffer=nl.shared_hbm)  # element (n, d) at (d // bq, n, d % bq)
            nisa.dma_copy(dst=blk.ap(pattern=[[bq, N], [N * bq, D // bq], [1, bq]], offset=0),
                          src=part.ap(pattern=[[D, N], [bq, D // bq], [1, bq]], offset=0))
            yb = nl.ndarray((N, D), dtype=f32, buffer=nl.shared_hbm)
            ncc.all_reduce(srcs=[blk], dsts=[yb], replica_group=grp, op=nl.add)

            def finish_blk():
                ys = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)  # ys[pp, n, q] = column off + pp Q + q
                nisa.dma_copy(dst=ys.reshape((PMAX, N, Q // bq, bq)),
                              src=yb.ap(pattern=[[Q * N, PMAX], [bq, N], [N * bq, Q // bq], [1, bq]], offset=off * N))
                return ys

            return finish_blk
        yh = nl.ndarray((N, D), dtype=f32, buffer=nl.shared_hbm)
        ncc.all_reduce(srcs=[part], dsts=[yh], replica_group=grp, op=nl.add)

        def finish_ar():
            ys = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ys, src=yh.ap(pattern=[[Q, PMAX], [D, N], [1, Q]], offset=off))
            return ys

        return finish_ar
    if mode == "sbuf":
        src = nl.ndarray((PMAX, B), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=src.reshape((PMAX, N, Q)), src=part.ap(pattern=[[Q, PMAX], [D, N], [1, Q]], offset=off))
        g = nl.ndarray((PMAX, world * B), dtype=f32, buffer=nl.sbuf)  # g[p, r B + n Q + q]
        ncc.all_gather(srcs=[src], dsts=[g], replica_group=rg, collective_dim=1)

        def blocks():
            return g
    else:
        kernel_assert(mode == "hbm", f"gather mode {mode}")
        gh = nl.ndarray((world * N, D), dtype=f32, buffer=nl.shared_hbm)
        ncc.all_gather(srcs=[part], dsts=[gh], replica_group=rg, collective_dim=0)

        def blocks():
            t = nl.ndarray((PMAX, n * B), dtype=f32, buffer=nl.sbuf)  # t[p, r B + n Q + q]
            nisa.dma_copy(dst=t.reshape((PMAX, n, N, Q)), src=gh.ap(pattern=[[Q, PMAX], [N * D, n], [D, N], [1, Q]],
                                                                     offset=off))
            return t

    def finish():
        ys = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)
        _tree_sum(blocks(), n, B, ys)
        return ys

    return finish


def _load_coefz(coefz, N):
    """coefz [128, N, 24] (pre | post | z_comb) -> [128, N, 6, 4] fp32 on every partition (comb20_tkg's load)."""
    t = nl.ndarray((PMAX, N, NC // HC, HC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=coefz.ap(pattern=[[N * NC, PMAX], [NC, N], [HC, NC // HC], [1, HC]], offset=0))
    return t


# Plan 4 of glm-8k1k-c1-mtp: the deferred Sinkhorn at N > 1 rows (the 4-row verify's boundary kernels) with the rows
# spread over partition groups. `_sinkhorn20(t, N)` runs its ~117 VectorE instructions on [128, N, 5, 5] (every row on
# every partition: the post-mix reads every row's comb on every partition); the instructions' cost grows with the free
# size (j18 NTFF: the boundary kernel is VectorE-bound, Sinkhorn lines 20.6 us per call at N 1, 28.9 at N 4).
# SPREAD (GLM_L64_MHC_SPREAD, default on): row n's z (replicated in t) is copied to partitions 32 n .. 32 n + 31 (the
# same partitions: no data movement across partitions), ONE `_sinkhorn20` runs on [128, 1, 5, 5] (each partition its
# row's comb: per element exactly the N-row instructions' values), then every row's comb is broadcast to every
# partition by exact selection matmuls (`_split3` into 3 bf16 parts, Sel_n[k, p] = (k == 32 n), 3 accumulating matmuls
# per row: 1.0 x part products, the parts' fp32 sum == the fp32 value): c5 [128, N, 5, 5] bitwise `_sinkhorn20(t,
# N)`'s. N 1 (and N > 4) keep `_sinkhorn20`.
SPREAD = os.environ.get("GLM_L64_MHC_SPREAD", "1") == "1"


def _sinkhorn20_spread(t, N, one_mm: bool = False):
    """`_sinkhorn20(t, N)` (t [128, N, 6, 4] replicated) for 1 < N <= 4 with the rows on partition groups of 32 ->
    c5 [128, N, 5, 5] fp32 SBUF, bitwise `_sinkhorn20`'s. one_mm (plan 5 of c1-mtp, NX): the selection broadcast as ONE
    matmul (stationary ones, moving the 3 parts x N rows masked to partition 32 n: one nonzero product per output, the
    same exact part values) instead of 3 N matmuls: bitwise the same c5."""
    kernel_assert(1 < N <= 4, f"_sinkhorn20_spread needs 1 < N <= 4: {N}")
    f32, bf16 = nl.float32, nl.bfloat16
    G = NC // HC
    W = (HC + 1) * (HC + 1)
    GP = 32
    tg = nl.ndarray((PMAX, 1, G, HC), dtype=f32, buffer=nl.sbuf)
    for n in range(PMAX // GP):  # group n <- row min(n, N - 1) (the same partitions of the replicated t)
        nisa.tensor_copy(dst=tg[n * GP:(n + 1) * GP, 0, :, :], src=t[n * GP:(n + 1) * GP, min(n, N - 1), :, :],
                         engine=nisa.engine.vector)
    ones = nl.ndarray((PMAX, N * PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0, engine=nisa.engine.gpsimd)
    sel = nl.ndarray((PMAX, N * PMAX), dtype=bf16, buffer=nl.sbuf)  # sel[k, (n, p)] = (k == 32 n)
    nisa.affine_select(dst=sel, pattern=[[-GP, N], [0, PMAX]], channel_multiplier=1, on_true_tile=ones,
                       on_false_value=0.0, cmp_op=nl.equal, offset=0)
    cg = _sinkhorn20(tg, 1)  # [128, 1, 5, 5]: row n's comb on partitions 32 n ..
    if one_mm:
        p3 = nl.ndarray((PMAX, 3, W), dtype=bf16, buffer=nl.sbuf)
        _split3([p3[:, 0, :], p3[:, 1, :], p3[:, 2, :]], cg.reshape((PMAX, W)),
                nl.ndarray((PMAX, W), dtype=f32, buffer=nl.sbuf))
        s01 = nl.ndarray((PMAX, N), dtype=bf16, buffer=nl.sbuf)  # s01[k, n] = (k == 32 n)
        nisa.affine_select(dst=s01, pattern=[[-GP, N]], channel_multiplier=1, on_true_tile=ones[:, 0:N],
                           on_false_value=0.0, cmp_op=nl.equal, offset=0)
        mv = nl.ndarray((PMAX, 3, N, W), dtype=bf16, buffer=nl.sbuf)  # mv[k, i, n, w] = part_i[k, w] (k == 32 n)
        nisa.tensor_tensor(dst=mv, data1=p3.expand_dim(2).broadcast(2, N),
                           data2=s01.expand_dim(1).broadcast(1, 3).expand_dim(3).broadcast(3, W), op=nl.multiply,
                           engine=nisa.engine.vector)
        ps1 = nl.ndarray((PMAX, 3, N, W), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps1.reshape((PMAX, 3 * N * W)), stationary=ones[:, 0:PMAX],
                       moving=mv.reshape((PMAX, 3 * N * W)), accumulate=False)
        c5 = nl.ndarray((PMAX, N, HC + 1, HC + 1), dtype=f32, buffer=nl.sbuf)
        cv = c5.reshape((PMAX, N, W))
        nisa.tensor_copy(dst=cv, src=ps1[:, 0, :, :], engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=cv, data1=cv, data2=ps1[:, 1, :, :], op=nl.add, engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=cv, data1=cv, data2=ps1[:, 2, :, :], op=nl.add, engine=nisa.engine.vector)
        return c5
    parts = [nl.ndarray((PMAX, W), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(parts, cg.reshape((PMAX, W)), nl.ndarray((PMAX, W), dtype=f32, buffer=nl.sbuf))
    # one matmul per (part, row) into its own columns (no PSUM accumulation group spans two matmuls: BIRSim clobbers
    # earlier groups of a tile when a new group starts in it), then the parts' fp32 sum (p0 + p1) + p2 on VectorE
    ps = nl.ndarray((PMAX, 3, N, W), dtype=f32, buffer=nl.psum)
    for i in range(3):
        for n in range(N):
            nisa.nc_matmul(dst=ps[:, i, n, :], stationary=sel[:, n * PMAX:(n + 1) * PMAX], moving=parts[i],
                           accumulate=False)
    c5 = nl.ndarray((PMAX, N, HC + 1, HC + 1), dtype=f32, buffer=nl.sbuf)
    cv = c5.reshape((PMAX, N, W))
    nisa.tensor_copy(dst=cv, src=ps[:, 0, :, :], engine=nisa.engine.vector)  # (VectorE reads one PSUM operand)
    nisa.tensor_tensor(dst=cv, data1=cv, data2=ps[:, 1, :, :], op=nl.add, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=cv, data1=cv, data2=ps[:, 2, :, :], op=nl.add, engine=nisa.engine.vector)
    return c5


def _sink(t, N, spread: bool, one_mm: bool = False):
    """The deferred Sinkhorn of the gather kernels: `_sinkhorn20_spread` (spread, 1 < N <= 4) or `_sinkhorn20`."""
    return _sinkhorn20_spread(t, N, one_mm) if spread and 1 < N <= 4 else _sinkhorn20(t, N)


def _post_mix_c5(ys, xs, t, c5, N, Q):
    """`_post_mix` reading post from t [128, N, 6, 4] (row 1) and comb [j, i] from the Sinkhorn tile c5 (rows 0..3,
    columns 0..3) in place of the stored coefficient tensor: the same instructions on the same fp32 values."""
    f32, bf16 = nl.float32, xs.dtype
    acc = nl.ndarray((PMAX, N, HC, Q), dtype=f32, buffer=nl.sbuf)
    tj = nl.ndarray((PMAX, N, HC, Q), dtype=f32, buffer=nl.sbuf)
    ob = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=acc, data1=ys.expand_dim(2).broadcast(2, HC),
                       data2=t[:, :, 1, :].expand_dim(3).broadcast(3, Q), op=nl.multiply, engine=nisa.engine.vector)
    for j in range(HC):
        nisa.tensor_tensor(dst=tj, data1=xs[:, :, j, :].expand_dim(2).broadcast(2, HC),
                           data2=c5[:, :, j, 0:HC].expand_dim(3).broadcast(3, Q), op=nl.multiply,
                           engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=ob if j == HC - 1 else acc, data1=acc, data2=tj, op=nl.add, engine=nisa.engine.vector)
    return ob


# ------------------------------------------------------------------------------- C1 plan 7: the post-AR chain on VectorE
# j30 NTFF (rank 0, 178 boundary instances = 89 per step x 2 programs, ad06f443): the in-kernel AR (~20 us) ends with
# the deferred Sinkhorn (median AR end - Sinkhorn end -1.2 us); from max(sum in SBUF, Sinkhorn end) to the h store the
# chain is 19.8 us: _post_mix_c5 3.5 (median; 2.85 when the Sinkhorn ends first), _pre_mix20 8.7, _collapse_g 3.05,
# _norm_rows_g 4.0, the h DMA 0.6. GpSimd busy in collapse + norm 4.44 us without its rsqrt (tensor_tensor ~0.41 us on
# [128, 4, 32] / 0.25 us on [128, 32] vs VectorE ~0.29 / ~0.17). Round 19 put them on GpSimd only to overlap the
# Sinkhorn, which plan 3 moved under the AR: VectorE is idle after the AR. VEC (GLM_L64_MHC_VEC) builds the boundary
# kernels with
#   * _post_mix_c5v: the four y-independent products comb[j] x x_j issued first (they need only the Sinkhorn), then
#     acc = y x post and the four adds in the same order: the same instructions on the same values;
#   * _collapse20 (VectorE; N 1: 1 tensor_scalar + 3 scalar_tensor_tensor) instead of _collapse_g (7 GpSimd);
#   * "s" (bitwise today's kernel in the NKI simulator): _norm_rows_s = _norm_rows_g with its split3 and its two
#     products (bf16(col x r), bf16(xn x w)) on VectorE; the square stays on GpSimd and the per-partition sum of
#     squares and the multiply-add on ScalarE, exactly as today;
#   * "1": round 17's _norm_rows (VectorE square / tensor_reduce / split3 / multiply-add / multiplies; GpSimd rsqrt).
#     NOT bitwise: the NKI simulator computes GpSimd's bf16 x bf16 -> fp32 square at bf16 precision (plan 7 CPU
#     probe: 3850 of 4096 squares of random bf16 off the exact fp32 product, max rel 3.5e-3; VectorE: all exact), so
#     today's _norm_rows_g sums bf16-rounded squares and "1" sums the exact ones (torch's rms_norm in fp32): layer 3's
#     h differs in 29 of 4096 elements by 1 bf16 ulp at N 1. The collapse (bf16 x fp32) is bitwise either way.
# j35 (64 ranks, c1p2_l64_probe l64, ctx ~8700, 23a918ce): chained step A (vec 0) 10.959 ms, B "s" 10.622, C "1"
# 10.634, A2 10.958 -> "s" saves 0.338 ms (-3.1%); device busy 12.11 -> 11.65 ms; greedy ids bitwise equal in every arm
# (outputs sha256 fa4673ca...), deterministic, rank-equal, oracle prefixes 24/8/24. B's NTFF: the chain from max(sum
# in SBUF, Sinkhorn end) to the h store 19.8 -> 16.2 us (collapse 3.05 -> 1.09, norm 4.0 -> 3.1, post-mix after the
# sum 2.8). Default "s" (bitwise today's kernel in the simulator and ids equal on device); "1" is no faster.
VEC_MODES = ("0", "1", "s")
VEC = os.environ.get("GLM_L64_MHC_VEC", "s")
assert VEC in VEC_MODES, VEC


def _post_mix_c5v(ys, xs, t, c5, N, Q):
    """`_post_mix_c5` with the four comb x x_j products (independent of y) computed first into their own tiles, so
    they run while the sum is still in flight; then acc = y x post, acc += p_0 .. p_3 in _post_mix_c5's order: the
    same fp32 instructions on the same values, bitwise its result."""
    f32, bf16 = nl.float32, xs.dtype
    tjs = [nl.ndarray((PMAX, N, HC, Q), dtype=f32, buffer=nl.sbuf) for _ in range(HC)]
    for j in range(HC):
        nisa.tensor_tensor(dst=tjs[j], data1=xs[:, :, j, :].expand_dim(2).broadcast(2, HC),
                           data2=c5[:, :, j, 0:HC].expand_dim(3).broadcast(3, Q), op=nl.multiply,
                           engine=nisa.engine.vector)
    acc = nl.ndarray((PMAX, N, HC, Q), dtype=f32, buffer=nl.sbuf)
    ob = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=acc, data1=ys.expand_dim(2).broadcast(2, HC),
                       data2=t[:, :, 1, :].expand_dim(3).broadcast(3, Q), op=nl.multiply, engine=nisa.engine.vector)
    for j in range(HC):
        nisa.tensor_tensor(dst=ob if j == HC - 1 else acc, data1=acc, data2=tjs[j], op=nl.add,
                           engine=nisa.engine.vector)
    return ob


def _norm_rows_s(cb16, nwt, ones, N, Q, D):
    """`_norm_rows_g` with its split3 and its two products on VectorE: the square (GpSimd), the per-partition sums of
    squares (ScalarE activation add-reduce), the multiply-add (ScalarE) and the rsqrt (GpSimd) as _norm_rows_g."""
    f32, bf16 = nl.float32, cb16.dtype
    sq = nl.ndarray((PMAX, N, Q), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=cb16, data2=cb16, op=nl.multiply, engine=nisa.engine.gpsimd)
    ss = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    junk = nl.ndarray((PMAX, Q), dtype=f32, buffer=nl.sbuf)
    for n in range(N):
        nisa.activation(dst=junk, op=nl.copy, data=sq[:, n, :], reduce_op=nl.add, reduce_res=ss[:, n:n + 1],
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
    sp = [nl.ndarray((PMAX, N), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(sp, ss, nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf))
    ps_t = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_t, stationary=ones, moving=sp[i], accumulate=i > 0)
    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rs, data=ps_t, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS,
                       engine=nisa.engine.scalar)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    xn = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xn, data1=cb16, data2=rs.expand_dim(2).broadcast(2, Q), op=nl.multiply,
                       engine=nisa.engine.vector)
    hb = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=hb, data1=xn, data2=nwt.expand_dim(1).broadcast(1, N), op=nl.multiply,
                       engine=nisa.engine.vector)
    return hb


# ------------------------------------------------------------------- C1 plan 8: the rs-folded mHC projection (N == 1)
# j35 arm B NTFF (rank 0, 8df6185b's kernel): `_pre_mix20` spends 2.6 us of the 16.3 us post-AR chain on the RMS
# statistics of the new streams ob (square, reduce, split3, 3 ones matmuls, multiply-add, GpSimd rsqrt, xn2 = bf16(ob *
# rs)) before its first projection matmul; TensorE idles meanwhile. rs is one scalar per row, so fn . (ob * rs) ==
# rs * (fn . ob) in exact arithmetic: `_pre_mix20r` (N == 1) projects ob itself (bf16: xn2's [128, K] layout at N 1)
# and applies rs at z as ONE scalar_tensor_tensor (mix x rs x scale; same instruction count as today's z multiply),
# so the statistics run on VectorE / ScalarE / GpSimd while TensorE streams the projection (the projection matmuls
# precede the statistics' matmuls in program order: TensorE is in order). Not bitwise today's kernel: it drops the
# bf16 rounding bf16(ob * rs), which the fp32 oracle (`reference.ops.hc_weights`: fp32 F.linear of the fp32-normed
# streams) does not have. RSF (GLM_L64_MHC_RSF) builds the boundary kernels with
#   "1":  _pre_mix20r at N == 1 (N > 1: _pre_mix20);
#   "b":  "1" + `_post_mix_c5b` (2 of the 4 y-independent post-mix products on GpSimd: bf16 x fp32 products);
#   "c":  "1" + `_norm_rows_c` (the block norm's square + per-partition sum as ONE ScalarE activation(square) with an
#         add-reduce instead of a GpSimd square + a ScalarE copy-reduce);
#   "bc": "1" + both. b / c need vec "s" (they are variants of its post-mix and block norm).
# CPU gate (NKI simulator, N 1, 24 seeds, synthetic / layer 3 / layer 44): error vs the fp32 reference on the kernel's
# own streams, norm rel, today -> "1": z 1.7e-3 / 9.9e-5 / 3.9e-4 -> 5.9e-7 / 5.3e-8 / 1.4e-7, comb 1.4e-3 / 1.8e-6 /
# 1.7e-5 -> 4.4e-7 / 4.4e-8 / 4.4e-8, h 2.88e-3 / 2.81e-3 / 2.87e-3 -> 2.88e-3 / 2.80e-3 / 2.85e-3; streams bitwise
# in every variant. j39 (64 ranks, c1p2_l64_probe l64, ctx ~8700, d5372206): chained step A ("0") 10.622 ms, B "1"
# 10.443, C "bc" 10.452, A2 10.622 -> "1" saves 0.179 ms (-1.7%); device busy 12.23 -> 11.54 ms; deterministic,
# rank-equal, oracle prefixes 24/8/24 (A's); ids differ from A on prompts 1 / 2 from steps 15 / 66 (B and C identical,
# sha a9438eb6...). Self-test gather arm on 64 ranks: coef2 vs fp32 2.5e-7 / 1.6e-7 (round 4: 7.0e-4 / 8.1e-4). B's
# NTFF: post-AR chain 16.3 -> 13.9 us per boundary (pre_mix 8.5 -> 6.2; the statistics end 0.55 us after the projection
# and are off the path). The add-ons (C) gain nothing over B. Default "1".
RSF_MODES = ("0", "1", "b", "c", "bc")
RSF = os.environ.get("GLM_L64_MHC_RSF", "1")
assert RSF in RSF_MODES, RSF


def _pre_mix20r(ob, fw, cs, ones, mask, N, D, K):
    """`_pre_mix20` at N == 1 with rs folded into z: the projection of the bf16 streams ob [128, 1, 4, Q] themselves,
    then z = (mix * rs) * scale + base, rs = rsqrt(sum(ob^2) / (4 D) + eps) (fp32; the statistics as _pre_mix20's but
    the multiply-add on ScalarE). The diagonal extraction / broadcast and the coefficients after z are _pre_mix20's.
    Returns (z, cf) like `_pre_mix20`."""
    kernel_assert(N == 1, f"_pre_mix20r needs N == 1: {N}")
    f32, bf16 = nl.float32, ob.dtype
    G = NC // HC
    B = _block(N, K)
    NB = N * B
    xv = ob.reshape((PMAX, K))  # [part, k] = xn2's layout at N 1 (k = stream * Q + q)

    # ---- mix projection of ob (first in TensorE's program order): K / B block matmuls into one PSUM tile
    ps_o = nl.ndarray((NB, B, NC), dtype=f32, buffer=nl.psum)
    for b in range(K // B):
        nisa.nc_matmul(dst=ps_o, stationary=xv[:, b * B:(b + 1) * B], moving=fw[:, b * B:(b + 1) * B, :],
                       accumulate=b > 0)

    # ---- RMS statistics (fp32) of ob, off the projection's path
    sq = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=xv, data2=xv, op=nl.multiply, engine=nisa.engine.vector)
    ss = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=1)
    sp = [nl.ndarray((PMAX, N), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(sp, ss, nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf))
    ps_t = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_t, stationary=ones, moving=sp[i], accumulate=i > 0)
    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rs, data=ps_t, op0=nl.multiply, operand0=1.0 / (HC * D), op1=nl.add, operand1=EPS,
                       engine=nisa.engine.scalar)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)

    # ---- diagonal blocks -> mix (unnormalized) on every partition, as _pre_mix20
    dg = nl.ndarray((NB, N, NC, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=dg, data1=ps_o.permute((0, 2, 1)).expand_dim(1).broadcast(1, N), data2=mask,
                       op=nl.multiply, engine=nisa.engine.vector)
    pt = nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=pt, op=nl.add, data=dg, axis=3)
    pp = [nl.ndarray((NB, N, NC), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(pp, pt, nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf))
    ps_m = nl.ndarray((PMAX, N, NC), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_m, stationary=ones[0:NB, :], moving=pp[i], accumulate=i > 0)

    # ---- z = (mix * rs) * scale + base; cf as _pre_mix20
    z = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    z2 = z.reshape((PMAX, NC))
    nisa.scalar_tensor_tensor(dst=z2, data=ps_m[:, 0, :], op0=nl.multiply, operand0=rs[:, 0:1], op1=nl.multiply,
                              operand1=cs[:, NC:2 * NC])
    nisa.tensor_tensor(dst=z2, data1=z2, data2=cs[:, 0:NC], op=nl.add, engine=nisa.engine.vector)
    cf = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    sg = nl.ndarray((PMAX, N, 2, HC), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.sigmoid, data=z[:, :, 0:2, :])
    nisa.tensor_scalar(dst=cf[:, :, 0, :], data=sg[:, :, 0, :], op0=nl.add, operand0=HC_EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=cf[:, :, 1, :], data=sg[:, :, 1, :], op0=nl.multiply, operand0=2.0,
                       engine=nisa.engine.vector)
    return z, cf


def _post_mix_c5b(ys, xs, t, c5, N, Q):
    """`_post_mix_c5v` with the products comb[j] x x_j of j = 2, 3 on GpSimd (bf16 x fp32 -> fp32, then the same fp32
    adds in the same order on VectorE): VectorE runs p_0, p_1, acc = y x post and the adds while GpSimd runs p_2, p_3."""
    f32, bf16 = nl.float32, xs.dtype
    tjs = [nl.ndarray((PMAX, N, HC, Q), dtype=f32, buffer=nl.sbuf) for _ in range(HC)]
    for j in (2, 3, 0, 1):  # GpSimd's two first in program order
        nisa.tensor_tensor(dst=tjs[j], data1=xs[:, :, j, :].expand_dim(2).broadcast(2, HC),
                           data2=c5[:, :, j, 0:HC].expand_dim(3).broadcast(3, Q), op=nl.multiply,
                           engine=nisa.engine.gpsimd if j >= 2 else nisa.engine.vector)
    acc = nl.ndarray((PMAX, N, HC, Q), dtype=f32, buffer=nl.sbuf)
    ob = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=acc, data1=ys.expand_dim(2).broadcast(2, HC),
                       data2=t[:, :, 1, :].expand_dim(3).broadcast(3, Q), op=nl.multiply, engine=nisa.engine.vector)
    for j in range(HC):
        nisa.tensor_tensor(dst=ob if j == HC - 1 else acc, data1=acc, data2=tjs[j], op=nl.add,
                           engine=nisa.engine.vector)
    return ob


def _norm_rows_c(cb16, nwt, ones, N, Q, D):
    """`_norm_rows_s` with the square and the per-partition sum of squares as ONE ScalarE activation(square) with an
    add-reduce (one per row) instead of the GpSimd square + the ScalarE copy-reduce."""
    f32, bf16 = nl.float32, cb16.dtype
    ss = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    junk = nl.ndarray((PMAX, Q), dtype=f32, buffer=nl.sbuf)
    for n in range(N):
        nisa.activation(dst=junk, op=nl.square, data=cb16[:, n, :], reduce_op=nl.add, reduce_res=ss[:, n:n + 1],
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
    sp = [nl.ndarray((PMAX, N), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(sp, ss, nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf))
    ps_t = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_t, stationary=ones, moving=sp[i], accumulate=i > 0)
    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rs, data=ps_t, op0=nl.multiply, operand0=1.0 / D, op1=nl.add, operand1=EPS,
                       engine=nisa.engine.scalar)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    xn = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xn, data1=cb16, data2=rs.expand_dim(2).broadcast(2, Q), op=nl.multiply,
                       engine=nisa.engine.vector)
    hb = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=hb, data1=xn, data2=nwt.expand_dim(1).broadcast(1, N), op=nl.multiply,
                       engine=nisa.engine.vector)
    return hb


# ------------------------------------------------------------------ C1 plan 9: the Gram-form block norm (N == 1)
# j39 arm B NTFF (rank 0, e4b43a63's kernel, 178 boundary instances): after the collapse each boundary still runs the
# block norm's serial statistics chain (GpSimd square, ScalarE copy-reduce, split3, 3 ones matmuls, multiply-add, GpSimd
# rsqrt: 2.95-3.4 us) before xn / hb / the h DMA. The collapsed row is col = sum_j pre_j x_j (x_j: the bf16 post-mix
# streams ob), so sum_d col_d^2 = pre^T G pre with the 4 x 4 Gram matrix G_jl = sum_d x_j,d x_l,d, which depends on ob
# only: its products (VectorE: bf16 x bf16 exact in fp32), per-partition reduce and exact cross-partition sum (split3,
# 3 ones matmuls) run while TensorE streams the mix projection; once pre exists, r = rsqrt(pre^T G pre / D + eps) is 3
# tiny ops beside the collapse (pp = pre_j pre_l / D, one scalar_tensor_tensor product + add-reduce against G, GpSimd
# eps-add + rsqrt). After the collapse only xn = bf16(cb16 * r), hb = bf16(xn * w) and the h DMA remain (C.rms_norm's
# order kept). NOT bitwise e4b43a63: r is the RMS of the fp32 col (the FP32 oracle's) instead of bf16(col)'s; the
# quadratic form loses relative precision when the streams cancel in the collapse (|col| << |x|; CPU gate). NORM
# (GLM_L64_MHC_NORM, with rsf "1" at N 1; otherwise ignored):
#   "g":   the Gram-form block norm (the projection's rs from plan 8's statistics, unchanged: coef bitwise rsf "1");
#   "gt":  "g" + the projection's rs from trace(G) / (4 D) (plan 8's square / reduce / split3 / 3 matmuls dropped);
#   "g8":  "g" + projection block B = 8 at N 1 (diag mask + reduce on [8, 24, 8] instead of [16, 24, 16]);
#   "gt8": "gt" + B = 8.
# CPU gate (NKI simulator, N 1, 24 seeds, synthetic / layer 3 / layer 44, vs rsf "1"): streams bitwise; coefz bitwise
# ("g"), fp32 rounding otherwise; h vs fp32 2.879e-3 / 2.798e-3 / 2.851e-3 -> 2.887e-3 / 2.788e-3 / 2.856e-3 (240-seed
# paired "g": +0.005% / -0.16% / +0.05%, |t| <= 1.4: rounding-flip noise), h within 1 ulp of rsf 1's in >= 99.8% of
# elements; r vs the fp64 RMS of the fp32 col 2e-8 (rsf 1's bf16(col) form: ~1e-4), 8e-6 at |col| / |x| ~ 3e-2.
# j41 (64 ranks, c1p2_l64_probe l64, ctx ~8700, 1a906dbc): chained step A ("0") 10.457 ms, B "g" 10.306, C "gt" 10.260,
# D "gt8" 10.241, A2 10.460 -> "gt8" saves 0.215 ms (-2.1%); all deterministic, rank-equal; oracle prefixes A / D
# 24/8/24, B 5/8/24, C 3/8/9 (B / C diverge at oracle steps of margin 0.17 / 0.53 / 0.39 < the evaluator's 1.0, i.e.
# past its high-margin prefixes 3 / 8 / 9); self-test gather arm (phase s) passes for every value, h2 vs fp32 equal to
# "0"'s. Default "gt8".
NORM_MODES = ("0", "g", "gt", "g8", "gt8")
NORM = os.environ.get("GLM_L64_MHC_NORM", "gt8")
assert NORM in NORM_MODES, NORM


def _eye_hc():
    """[128, 4, 4] fp32: 1 where j == l, else 0 (affine_select on the free pattern, GpSimd)."""
    one = nl.ndarray((PMAX, HC * HC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0)
    ey = nl.ndarray((PMAX, HC * HC), dtype=nl.float32, buffer=nl.sbuf)
    nisa.affine_select(dst=ey, pattern=[[1, HC], [-1, HC]], channel_multiplier=0, on_true_tile=one,
                       on_false_value=0.0, cmp_op=nl.equal, offset=0)
    return ey


def _gram(ob, ones, Q):
    """Gs [128, 16] fp32 PSUM, replicated: G_jl = sum over all partitions and q of ob[p, 0, j, q] * ob[p, 0, l, q]
    (VectorE exact bf16 products, fp32 per-partition reduce over q, split3 + 3 ones matmuls: the stats idiom)."""
    f32, bf16 = nl.float32, ob.dtype
    x = ob[:, 0, :, :]  # [128, 4, Q]
    pr = nl.ndarray((PMAX, HC, HC, Q), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=pr, data1=x.expand_dim(2).broadcast(2, HC), data2=x.expand_dim(1).broadcast(1, HC),
                       op=nl.multiply, engine=nisa.engine.vector)
    gp = nl.ndarray((PMAX, HC * HC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=gp.reshape((PMAX, HC, HC)), op=nl.add, data=pr, axis=3)
    gs = [nl.ndarray((PMAX, HC * HC), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(gs, gp, nl.ndarray((PMAX, HC * HC), dtype=f32, buffer=nl.sbuf))
    ps_g = nl.ndarray((PMAX, HC * HC), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_g, stationary=ones, moving=gs[i], accumulate=i > 0)
    return ps_g


def _pre_mix20g(ob, fw, cs, ones, mask, N, D, K, B, trace, eye):
    """`_pre_mix20r` (N == 1) with projection block B and the Gram of ob built in the projection's window
    (TensorE order: projection, [plan 8's statistics], Gram, diagonal broadcast). trace: the projection's rs from
    trace(G) / (4 D) instead of plan 8's statistics (eye: _eye_hc()). Returns (z, cf, Gs)."""
    kernel_assert(N == 1 and K % B == 0, f"_pre_mix20g needs N == 1, B | K: {N}, {B}, {K}")
    f32, bf16 = nl.float32, ob.dtype
    G = NC // HC
    Q = D // PMAX
    NB = N * B
    xv = ob.reshape((PMAX, K))

    ps_o = nl.ndarray((NB, B, NC), dtype=f32, buffer=nl.psum)
    for b in range(K // B):
        nisa.nc_matmul(dst=ps_o, stationary=xv[:, b * B:(b + 1) * B], moving=fw[:, b * B:(b + 1) * B, :],
                       accumulate=b > 0)

    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    if not trace:  # plan 8's statistics, unchanged
        sq = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sq, data1=xv, data2=xv, op=nl.multiply, engine=nisa.engine.vector)
        ss = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=1)
        sp = [nl.ndarray((PMAX, N), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
        _split3(sp, ss, nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf))
        ps_t = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.psum)
        for i in range(3):
            nisa.nc_matmul(dst=ps_t, stationary=ones, moving=sp[i], accumulate=i > 0)
    gs = _gram(ob, ones, Q)
    if trace:  # sum_jl G_jl [j == l] / (4 D) (exact power-of-two scale) as one product + add-reduce
        ps_t = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
        junk = nl.ndarray((PMAX, HC * HC), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=junk, data=gs, op0=nl.multiply, operand0=1.0 / (HC * D), op1=nl.multiply,
                                  operand1=eye, reduce_op=nl.add, reduce_res=ps_t[:, 0:1])
        nisa.tensor_scalar(dst=rs, data=ps_t, op0=nl.add, operand0=EPS, engine=nisa.engine.scalar)
    else:
        nisa.tensor_scalar(dst=rs, data=ps_t, op0=nl.multiply, operand0=1.0 / (HC * D), op1=nl.add, operand1=EPS,
                           engine=nisa.engine.scalar)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)

    dg = nl.ndarray((NB, N, NC, B), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=dg, data1=ps_o.permute((0, 2, 1)).expand_dim(1).broadcast(1, N), data2=mask,
                       op=nl.multiply, engine=nisa.engine.vector)
    pt = nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=pt, op=nl.add, data=dg, axis=3)
    pp = [nl.ndarray((NB, N, NC), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(pp, pt, nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf))
    ps_m = nl.ndarray((PMAX, N, NC), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_m, stationary=ones[0:NB, :], moving=pp[i], accumulate=i > 0)

    z = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    z2 = z.reshape((PMAX, NC))
    nisa.scalar_tensor_tensor(dst=z2, data=ps_m[:, 0, :], op0=nl.multiply, operand0=rs[:, 0:1], op1=nl.multiply,
                              operand1=cs[:, NC:2 * NC])
    nisa.tensor_tensor(dst=z2, data1=z2, data2=cs[:, 0:NC], op=nl.add, engine=nisa.engine.vector)
    cf = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    sg = nl.ndarray((PMAX, N, 2, HC), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.sigmoid, data=z[:, :, 0:2, :])
    nisa.tensor_scalar(dst=cf[:, :, 0, :], data=sg[:, :, 0, :], op0=nl.add, operand0=HC_EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=cf[:, :, 1, :], data=sg[:, :, 1, :], op0=nl.multiply, operand0=2.0,
                       engine=nisa.engine.vector)
    return z, cf, gs


def _collapse_norm_gram(ob, cf, gs, nwt, Q, D):
    """N == 1: `_collapse20` and the block norm with r = rsqrt(pre^T G pre / D + eps) (the fp32 col's RMS), the r
    chain interleaved with the collapse in VectorE program order (pp, c0, q, c1..c3; GpSimd eps-add + rsqrt), then
    xn = bf16(cb16 * r), h = bf16(xn * w) as `_norm_rows_s` -> (hb [128, 1, Q] bf16, r [128, 1] fp32)."""
    f32, bf16 = nl.float32, ob.dtype
    pre = cf[:, 0, 0, :]  # [128, 4]
    pp = nl.ndarray((PMAX, HC, HC), dtype=f32, buffer=nl.sbuf)  # pre_j * pre_l
    nisa.tensor_tensor(dst=pp, data1=pre.expand_dim(2).broadcast(2, HC), data2=pre.expand_dim(1).broadcast(1, HC),
                       op=nl.multiply, engine=nisa.engine.vector)
    acc = nl.ndarray((PMAX, Q), dtype=f32, buffer=nl.sbuf)
    cb16 = nl.ndarray((PMAX, 1, Q), dtype=bf16, buffer=nl.sbuf)
    x2 = ob[:, 0, :, :]
    nisa.tensor_scalar(dst=acc, data=x2[:, 0, :], op0=nl.multiply, operand0=cf[:, 0, 0, 0:1],
                       engine=nisa.engine.vector)
    q = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)  # sum_jl G_jl / D * pp_jl (1 / D: exact)
    junk = nl.ndarray((PMAX, HC * HC), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=junk, data=gs, op0=nl.multiply, operand0=1.0 / D, op1=nl.multiply,
                              operand1=pp.reshape((PMAX, HC * HC)), reduce_op=nl.add, reduce_res=q)
    rs = nl.ndarray((PMAX, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rs, data=q, op0=nl.add, operand0=EPS, engine=nisa.engine.gpsimd)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    for j in range(1, HC):
        nisa.scalar_tensor_tensor(dst=cb16[:, 0, :] if j == HC - 1 else acc, data=x2[:, j, :], op0=nl.multiply,
                                  operand0=cf[:, 0, 0, j:j + 1], op1=nl.add, operand1=acc)
    xn = nl.ndarray((PMAX, 1, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xn, data1=cb16, data2=rs.expand_dim(2).broadcast(2, Q), op=nl.multiply,
                       engine=nisa.engine.vector)
    hb = nl.ndarray((PMAX, 1, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=hb, data1=xn, data2=nwt.expand_dim(1).broadcast(1, 1), op=nl.multiply,
                       engine=nisa.engine.vector)
    return hb, rs


def gram_norm_tkg(streams, cfz, nw):
    """Test kernel (C1 plan 9 CPU gate): the Gram-form block norm alone on streams [1, 4, D] bf16 with the coefficient
    rows cfz [128, 1, 24] fp32 (pre in columns 0..3) -> (h [1, D] bf16, r [128, 1] fp32 replicated)."""
    N, H4, D = streams.shape
    Q = D // PMAX
    h = nl.ndarray((N, D), dtype=streams.dtype, buffer=nl.shared_hbm)
    r = nl.ndarray((PMAX, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    xs = nl.ndarray((PMAX, N, HC, Q), dtype=streams.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=0))
    cf = _load_coefz(cfz, N)
    nwt = nl.ndarray((PMAX, Q), dtype=nw.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=nwt, src=nw.ap(pattern=[[Q, PMAX], [1, Q]], offset=0))
    ones = nl.ndarray((PMAX, PMAX), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    gs = _gram(xs, ones, Q)
    hb, rs = _collapse_norm_gram(xs, cf, gs, nwt, Q, D)
    nisa.dma_copy(dst=h.ap(pattern=[[Q, PMAX], [D, N], [1, Q]], offset=0), src=hb)
    nisa.dma_copy(dst=r, src=rs)
    return h, r


# ------------------------------------------------------- plan 5 of glm-8k1k-c1-mtp: the N > 1 boundary kernels (NX)
# The 4-row verify runs ~91 gather boundary kernels per step at N 4 rows; after plan 4's spread Sinkhorn the perf-sim
# post-sum chain is ~25.7 us at N 4 vs ~14.4 us at N 1 (VectorE-bound): C1 plans 8 / 9 took the N 1 kernels to the
# rs-folded projection with the Gram-form block norm and projection block 8 ("gt8"), the N > 1 kernels kept round 19's
# `_pre_mix20` (the RMS statistics and xn2 = bf16(ob * rs) on the path before the projection, block 16: the diagonal
# mask / reduce on [64, 4, 24, 16]), `_collapse20` + `_norm_rows_s` (its serial statistics chain after the collapse).
# NX (GLM_L64_MHC_NX, default on) builds the N > 1 boundary kernels with
#   * `_pre_mix20gn`: plan 8 / 9's "gt" projection per row: ob projected directly (its [part, (k, n)] copy on ScalarE
#     instead of xn2 = bf16(ob * rs) on VectorE after the statistics), projection block NX_B (default 8),
#     rs per row from the trace of its Gram matrix (built in the projection's window), z = (mix * rs) * scale + base;
#   * `_collapse_norm_gram_n`: the collapse (`_collapse20`) with the block norm's r = rsqrt(pre^T G pre / D + eps) per
#     row (the fp32 col's RMS, plan 9's), so after the collapse only xn = bf16(cb16 r), h = bf16(xn w) remain;
#   * the spread Sinkhorn's selection broadcast as one matmul (`_sinkhorn20_spread(one_mm)`, bitwise).
# Not bitwise the NX-off kernels (as plans 8 / 9 at N 1: z / coefficients at fp32 rounding, h from the fp32 col's RMS);
# streams (hc_post) bitwise. The self-tests check the N > 1 kernels exactly as plans 8 / 9's N 1 kernels
# (`selftest.mhc_norm_check` with coef2_fp32; h within MHC_NORM_H_LIMIT of the torch norm). N 1 kernels unchanged.
NX = os.environ.get("GLM_L64_MHC_NX", "1") == "1"
NX_B = int(os.environ.get("GLM_L64_MHC_NX_B", "16"))
assert NX_B in (2, 4, 8, 16), NX_B


def _gram_n(ob, ones, N, Q):
    """Gs [128, N, 16] fp32 PSUM, replicated: per row n, G_jl = sum over partitions and q of ob[p, n, j, q] ob[p, n, l, q]
    (`_gram` per row)."""
    f32, bf16 = nl.float32, ob.dtype
    pr = nl.ndarray((PMAX, N, HC, HC, Q), dtype=f32, buffer=nl.sbuf)
    for n in range(N):  # (an instruction's free pattern has at most 3 dimensions)
        x = ob[:, n, :, :]
        nisa.tensor_tensor(dst=pr[:, n, :, :, :], data1=x.expand_dim(2).broadcast(2, HC),
                           data2=x.expand_dim(1).broadcast(1, HC), op=nl.multiply, engine=nisa.engine.vector)
    gp = nl.ndarray((PMAX, N, HC * HC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=gp.reshape((PMAX, N * HC * HC)), op=nl.add,
                       data=pr.reshape((PMAX, N * HC * HC, Q)), axis=2)
    gs = [nl.ndarray((PMAX, N * HC * HC), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(gs, gp.reshape((PMAX, N * HC * HC)), nl.ndarray((PMAX, N * HC * HC), dtype=f32, buffer=nl.sbuf))
    ps_g = nl.ndarray((PMAX, N, HC * HC), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_g.reshape((PMAX, N * HC * HC)), stationary=ones, moving=gs[i], accumulate=i > 0)
    return ps_g


def _diag_masks_n(N, B):
    """The projection diagonal in two cheap stages (plan 5 of c1-mtp): mi [N*B, 24, B] fp32 = 1 where partition // N
    == i' (the block column of the row's k), mn [N*B, N] fp32 = 1 where partition % N == n (the row). GpSimd, built
    while the DMAs run. `_diag_mask(N, B)` = mi x mn (broadcast), the same zeros / ones."""
    NB = N * B
    f32 = nl.float32
    one = nl.ndarray((NB, NC * B), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=one, value=1.0, engine=nisa.engine.gpsimd)
    m1 = nl.ndarray((NB, NC * B), dtype=f32, buffer=nl.sbuf)
    m2 = nl.ndarray((NB, NC * B), dtype=f32, buffer=nl.sbuf)
    nisa.affine_select(dst=m1, pattern=[[0, NC], [-N, B]], channel_multiplier=1, on_true_tile=one,
                       on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
    nisa.affine_select(dst=m2, pattern=[[0, NC], [-N, B]], channel_multiplier=1, on_true_tile=one,
                       on_false_value=0.0, cmp_op=nl.greater_equal, offset=-N)
    nisa.tensor_tensor(dst=m1, data1=m1, data2=m2, op=nl.subtract, engine=nisa.engine.gpsimd)
    o2 = nl.ndarray((NB, B * N), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=o2, value=1.0, engine=nisa.engine.gpsimd)
    mb = nl.ndarray((NB, B * N), dtype=f32, buffer=nl.sbuf)  # (partition == i'' N + n)
    nisa.affine_select(dst=mb, pattern=[[-N, B], [-1, N]], channel_multiplier=1, on_true_tile=o2,
                       on_false_value=0.0, cmp_op=nl.equal, offset=0)
    mn = nl.ndarray((NB, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=mn, op=nl.add, data=mb.reshape((NB, B, N)).permute((0, 2, 1)), axis=2)
    return m1.reshape((NB, NC, B)), mn


def _pre_mix20gn(ob, fw, cs, ones, masks, N, D, K, B):
    """`_pre_mix20g` ("gt") for N rows: the projection of ob [128, N, 4, Q] itself (its [part, (k, n)] copy: half on
    ScalarE, half on GpSimd, exact), rs[n] = rsqrt(sum ob_n^2 / (4 D) + eps) off VectorE, the Gram per row (for the
    block norm), the diagonal in two stages (`_diag_masks_n`: the block column, then the row: N x less VectorE work
    than `_pre_mix20`'s [N B, N, 24, B] mask, the same partial values), z = (mix * rs) * scale + base.
    Returns (z, cf, Gs)."""
    kernel_assert(K % B == 0 and N * B <= PMAX and K % 2 == 0,
                  f"_pre_mix20gn: B {B} must divide K {K}, N B <= 128 (N {N})")
    f32, bf16 = nl.float32, ob.dtype
    G = NC // HC
    Q = D // PMAX
    NB = N * B
    mi, mn = masks

    xT = nl.ndarray((PMAX, K * N), dtype=bf16, buffer=nl.sbuf)  # [part, (k, n)] (a matmul's stationary has ONE
    #   free dimension: ob's [128, N, B] view is rejected by the BIR verifier)
    xv, x3 = ob.reshape((PMAX, N, K)), xT.reshape((PMAX, K, N))
    Kh = K // 2
    nisa.tensor_copy(dst=x3[:, 0:Kh, :], src=xv[:, :, 0:Kh].permute((0, 2, 1)), engine=nisa.engine.scalar)
    nisa.tensor_copy(dst=x3[:, Kh:K, :], src=xv[:, :, Kh:K].permute((0, 2, 1)), engine=nisa.engine.gpsimd)

    ps_o = nl.ndarray((NB, B, NC), dtype=f32, buffer=nl.psum)  # [(i, n), i', c]
    for b in range(K // B):
        nisa.nc_matmul(dst=ps_o, stationary=xT[:, b * B * N:(b + 1) * B * N], moving=fw[:, b * B:(b + 1) * B, :],
                       accumulate=b > 0)
    # rs per row off VectorE: ScalarE square + add-reduce per row, the exact cross-partition sum (split3 on GpSimd,
    # 3 ones matmuls), ScalarE multiply-add, GpSimd rsqrt (VectorE builds the Gram meanwhile)
    ss = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    junk = nl.ndarray((PMAX, K), dtype=f32, buffer=nl.sbuf)
    for n in range(N):
        nisa.activation(dst=junk, op=nl.square, data=xv[:, n, :], reduce_op=nl.add, reduce_res=ss[:, n:n + 1],
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
    sp = [nl.ndarray((PMAX, N), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    tmp = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=sp[0], src=ss, engine=nisa.engine.gpsimd)
    nisa.tensor_tensor(dst=tmp, data1=ss, data2=sp[0], op=nl.subtract, engine=nisa.engine.gpsimd)
    nisa.tensor_copy(dst=sp[1], src=tmp, engine=nisa.engine.gpsimd)
    nisa.tensor_tensor(dst=sp[2], data1=tmp, data2=sp[1], op=nl.subtract, engine=nisa.engine.gpsimd)
    ps_t = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_t, stationary=ones, moving=sp[i], accumulate=i > 0)
    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=rs, data=ps_t, op0=nl.multiply, operand0=1.0 / (HC * D), op1=nl.add, operand1=EPS,
                       engine=nisa.engine.scalar)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    gs = _gram_n(ob, ones, N, Q)  # (for the block norm's r, `_collapse_norm_gram_n`)

    dg = nl.ndarray((NB, NC, B), dtype=f32, buffer=nl.sbuf)  # ps_o[(i, n'), i', c] [i == i']
    nisa.tensor_tensor(dst=dg, data1=ps_o.permute((0, 2, 1)), data2=mi, op=nl.multiply, engine=nisa.engine.vector)
    p1 = nl.ndarray((NB, NC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=p1, op=nl.add, data=dg, axis=2)
    pt = nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf)  # row (i, n')'s partial of mix[n'], 0 for n != n'
    nisa.tensor_tensor(dst=pt, data1=p1.expand_dim(1).broadcast(1, N), data2=mn.expand_dim(2).broadcast(2, NC),
                       op=nl.multiply, engine=nisa.engine.vector)
    pp = [nl.ndarray((NB, N, NC), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
    _split3(pp, pt, nl.ndarray((NB, N, NC), dtype=f32, buffer=nl.sbuf))
    ps_m = nl.ndarray((PMAX, N, NC), dtype=f32, buffer=nl.psum)
    for i in range(3):
        nisa.nc_matmul(dst=ps_m, stationary=ones[0:NB, :], moving=pp[i], accumulate=i > 0)

    z = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    zv = z.reshape((PMAX, N, NC))
    nisa.tensor_tensor(dst=zv, data1=ps_m, data2=rs.expand_dim(2).broadcast(2, NC), op=nl.multiply,
                       engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=zv, data1=zv, data2=cs[:, NC:2 * NC].expand_dim(1).broadcast(1, N), op=nl.multiply,
                       engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=zv, data1=zv, data2=cs[:, 0:NC].expand_dim(1).broadcast(1, N), op=nl.add,
                       engine=nisa.engine.vector)
    cf = nl.ndarray((PMAX, N, G, HC), dtype=f32, buffer=nl.sbuf)
    sg = nl.ndarray((PMAX, N, 2, HC), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sg, op=nl.sigmoid, data=z[:, :, 0:2, :])
    nisa.tensor_scalar(dst=cf[:, :, 0, :], data=sg[:, :, 0, :], op0=nl.add, operand0=HC_EPS,
                       engine=nisa.engine.vector)
    nisa.tensor_scalar(dst=cf[:, :, 1, :], data=sg[:, :, 1, :], op0=nl.multiply, operand0=2.0,
                       engine=nisa.engine.vector)
    return z, cf, gs


def _collapse_norm_gram_n(ob, cf, gs, nwt, N, Q, D):
    """`_collapse_norm_gram` for N rows: the collapse (`_collapse20`), r[n] = rsqrt(pre_n^T G_n pre_n / D + eps),
    xn = bf16(cb16 r), h = bf16(xn w) -> hb [128, N, Q] bf16."""
    f32, bf16 = nl.float32, ob.dtype
    pre = cf[:, :, 0, :]  # [128, N, 4]
    pp = nl.ndarray((PMAX, N, HC, HC), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=pp, data1=pre.expand_dim(3).broadcast(3, HC), data2=pre.expand_dim(2).broadcast(2, HC),
                       op=nl.multiply, engine=nisa.engine.vector)
    junk = nl.ndarray((PMAX, N, HC * HC), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=junk, data=gs, op0=nl.multiply, operand0=1.0 / D, op1=nl.multiply,
                              operand1=pp.reshape((PMAX, N, HC * HC)))
    rs = nl.ndarray((PMAX, N), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=rs, op=nl.add, data=junk, axis=2)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.add, operand0=EPS, engine=nisa.engine.gpsimd)
    nisa.tensor_scalar(dst=rs, data=rs, op0=nl.rsqrt, operand0=0.0, engine=nisa.engine.gpsimd)
    cb16 = _collapse20(ob, cf, N, Q)
    xn = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=xn, data1=cb16, data2=rs.expand_dim(2).broadcast(2, Q), op=nl.multiply,
                       engine=nisa.engine.vector)
    hb = nl.ndarray((PMAX, N, Q), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=hb, data1=xn, data2=nwt.expand_dim(1).broadcast(1, N), op=nl.multiply,
                       engine=nisa.engine.vector)
    return hb


def make_gather_kernels(n: int, world: int = WORLD, mode: str = "sbuf", vec: str = "0", rsf: str = "0",
                        norm: str = "0", spread: bool = False, nx: bool = False, nx_b: int = 16):
    """(gpost_pre_norm20z_tkg, gpost20_tkg, gsum_tkg) summing the partials of ranks 0..n-1 of a `world`-rank gather
    (plain functions: the caller applies nki.jit). gsum_tkg(part) -> y [N, D] fp32: the gather + sum alone (probe /
    tests). vec ("0" / "1" / "s", C1 plan 7): the post-AR chain on VectorE (VEC above). rsf ("0" / "1" / "b" / "c" /
    "bc", C1 plan 8): the rs-folded projection at N 1 and its add-ons (RSF above). norm ("0" / "g" / "gt" / "g8" /
    "gt8", C1 plan 9): the Gram-form block norm at N 1 (NORM above), with rsf "1" only (else ignored)."""
    assert mode in GATHER_MODES and 0 < n <= world, (mode, n, world)
    assert vec in VEC_MODES, vec
    assert rsf in RSF_MODES and (vec == "s" or rsf in ("0", "1")), (vec, rsf)
    assert norm in NORM_MODES, norm
    norm = norm if rsf == "1" and vec == "s" else "0"
    post_mix = _post_mix_c5 if vec == "0" else _post_mix_c5v
    if "b" in rsf:
        post_mix = _post_mix_c5b
    collapse = _collapse_g if vec == "0" else _collapse20
    norm_rows = {"0": _norm_rows_g, "1": _norm_rows, "s": _norm_rows_s}[vec]
    if "c" in rsf:
        norm_rows = _norm_rows_c

    def pre_mix(ob, fw, cs, ones, mask, N, D, K):
        if rsf != "0" and N == 1:
            return _pre_mix20r(ob, fw, cs, ones, mask, N, D, K)
        return _pre_mix20(ob, fw, cs, ones, mask, N, D, K)

    def gpost_pre_norm20z_tkg(part, streams, coefz_prev, fnT, cst, nw):
        """AG(part) + the deferred Sinkhorn of coefz_prev + the sum + hc_post + the next block's hc_pre_norm without
        its Sinkhorn -> (out [N, 4, D] bf16, h [N, D] bf16, coefz [128, N, 24] fp32: pre | post | z_comb)."""
        N, H4, D = streams.shape
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        p = nl.program_id(0) if nl.program_ndim() else 0
        kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0 and tuple(part.shape) == (N, D),
                      f"gpost_pre_norm20z_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: "
                      f"{tuple(streams.shape)}, part {tuple(part.shape)}")
        Q = D // PMAX
        K = HC * Q
        kernel_assert(tuple(coefz_prev.shape) == (PMAX, N, NC) and tuple(fnT.shape) == (PMAX, K * NC)
                      and tuple(cst.shape) == (PMAX, 2 * NC) and tuple(nw.shape) == (D,),
                      f"coefz_prev / fnT / cst / nw shapes {tuple(coefz_prev.shape)} / {tuple(fnT.shape)} / "
                      f"{tuple(cst.shape)} / {tuple(nw.shape)}")
        f32, bf16 = nl.float32, streams.dtype
        Ph = PMAX // nprog

        out = nl.ndarray((N, HC, D), dtype=bf16, buffer=nl.shared_hbm)
        h = nl.ndarray((N, D), dtype=bf16, buffer=nl.shared_hbm)
        coef = nl.ndarray((PMAX, N, NC), dtype=f32, buffer=nl.shared_hbm)

        finish = _gather_issue(part, N, D, Q, 0, world, n, mode)  # first: the gather runs under everything below
        t = _load_coefz(coefz_prev, N)
        xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=0))
        fw, cs = _load_pre_consts20(fnT, cst, K)
        nwt = nl.ndarray((PMAX, Q), dtype=nw.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=nwt, src=nw.ap(pattern=[[Q, PMAX], [1, Q]], offset=0))
        gram = norm != "0" and N == 1  # C1 plan 9
        gram_n = nx and N > 1  # plan 5 of c1-mtp
        if gram_n:
            bx = nx_b
            while N * bx > PMAX:  # (N > 8 rows)
                bx //= 2
            ones = nl.ndarray((PMAX, PMAX), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.memset(dst=ones, value=1.0)
            mask = _diag_masks_n(N, bx)
        elif gram:
            B = 8 if "8" in norm else _block(N, K)
            ones = nl.ndarray((PMAX, PMAX), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.memset(dst=ones, value=1.0)
            mask = _diag_mask(N, B)
            eye = _eye_hc() if "t" in norm else None
        else:
            ones, mask = _pre_setup20(N, K)

        c5 = _sink(t, N, spread, nx)  # the previous boundary's comb (comb20_tkg's instructions) while the gather flies
        ys = finish()
        ob = post_mix(ys, xs, t, c5, N, Q)
        nisa.dma_copy(dst=out.ap(pattern=[[Q, Ph], [HC * D, N], [D, HC], [1, Q]], offset=p * Ph * Q),
                      src=ob[p * Ph:(p + 1) * Ph])

        if gram_n:
            z, cf, gs = _pre_mix20gn(ob, fw, cs, ones, mask, N, D, K, bx)
            _store_coef_z(coef, cf, z, N, p, Ph)
            hb = _collapse_norm_gram_n(ob, cf, gs, nwt, N, Q, D)
        elif gram:
            z, cf, gs = _pre_mix20g(ob, fw, cs, ones, mask, N, D, K, B, "t" in norm, eye)
            _store_coef_z(coef, cf, z, N, p, Ph)
            hb, _ = _collapse_norm_gram(ob, cf, gs, nwt, Q, D)
        else:
            z, cf = pre_mix(ob, fw, cs, ones, mask, N, D, K)
            _store_coef_z(coef, cf, z, N, p, Ph)
            cb16 = collapse(ob, cf, N, Q)
            hb = norm_rows(cb16, nwt, ones, N, Q, D)
        nisa.dma_copy(dst=h.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=hb[p * Ph:(p + 1) * Ph])
        return out, h, coef

    def gpost20_tkg(part, streams, coefz_prev):
        """The block end: AG(part) + the deferred Sinkhorn of coefz_prev + the sum + hc_post (hc_post20_tkg's
        layout: program p computes and stores its D half) -> out [N, 4, D] bf16."""
        N, H4, D = streams.shape
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        p = nl.program_id(0) if nl.program_ndim() else 0
        kernel_assert(0 < N <= N_MAX and H4 == HC and D % (PMAX * nprog) == 0 and tuple(part.shape) == (N, D)
                      and tuple(coefz_prev.shape) == (PMAX, N, NC),
                      f"gpost20_tkg needs 0 < N <= {N_MAX}, 4 streams, D % (128 * nprog) == 0: {tuple(streams.shape)}"
                      f", part {tuple(part.shape)}, coefz {tuple(coefz_prev.shape)}")
        bf16 = streams.dtype
        Dh = D // nprog
        Q = Dh // PMAX

        out = nl.ndarray((N, HC, D), dtype=bf16, buffer=nl.shared_hbm)
        finish = _gather_issue(part, N, D, Q, p * Dh, world, n, mode)
        t = _load_coefz(coefz_prev, N)
        xs = nl.ndarray((PMAX, N, HC, Q), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=streams.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=p * Dh))
        c5 = _sink(t, N, spread, nx)
        ys = finish()
        ob = post_mix(ys, xs, t, c5, N, Q)
        nisa.dma_copy(dst=out.ap(pattern=[[Q, PMAX], [HC * D, N], [D, HC], [1, Q]], offset=p * Dh), src=ob)
        return out

    def gsum_tkg(part):
        """AG(part) + the sum alone -> y [N, D] fp32 (program p stores its partition half)."""
        N, D = part.shape
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        p = nl.program_id(0) if nl.program_ndim() else 0
        kernel_assert(0 < N <= N_MAX and D % (PMAX * nprog) == 0, f"gsum_tkg part {tuple(part.shape)}")
        Q = D // PMAX
        Ph = PMAX // nprog
        y = nl.ndarray((N, D), dtype=nl.float32, buffer=nl.shared_hbm)
        ys = _gather_issue(part, N, D, Q, 0, world, n, mode)()
        nisa.dma_copy(dst=y.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=ys[p * Ph:(p + 1) * Ph])
        return y

    tag = (f"n{n}w{world}{mode}" + ("" if mode != "ar" else f"b{AR_BQ}")  # (plan 2 of c1-mtp: the N > 1 AR layout)
           + ("" if vec == "0" else f"v{vec}")
           + ("" if rsf == "0" else f"r{rsf}") + ("" if norm == "0" else f"n{norm}")  # distinct NKI cache keys
           + ("sp" if spread else "")  # (plan 4 of c1-mtp: the spread Sinkhorn at N > 1)
           + (f"x{nx_b}" if nx else ""))  # (plan 5 of c1-mtp: the N > 1 forms, NX)
    for f, nm in ((gpost_pre_norm20z_tkg, "gpost_pre_norm20z"), (gpost20_tkg, "gpost20"), (gsum_tkg, "gsum")):
        _name(f, f"{nm}_{tag}_tkg")
    return gpost_pre_norm20z_tkg, gpost20_tkg, gsum_tkg


def make_ag_sink_kernel(world: int = WORLD, mode: str = "sbuf", gather: bool = True, sink: bool = True):
    """Probe kernel (job 1 (c), the overlap): ag_sink(part, coefz) -> (y [N, D] fp32, coef [128, N, 24]): the gather
    + sum of all `world` ranks (if gather; else y = part through SBUF) and comb20's Sinkhorn of coefz (if sink; else
    coef = coefz) in one kernel, the gather issued first."""

    def ag_sink_tkg(part, coefz):
        N, D = part.shape
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        p = nl.program_id(0) if nl.program_ndim() else 0
        Q = D // PMAX
        Ph = PMAX // nprog
        y = nl.ndarray((N, D), dtype=nl.float32, buffer=nl.shared_hbm)
        coef = nl.ndarray((PMAX, N, NC), dtype=nl.float32, buffer=nl.shared_hbm)
        if gather:
            finish = _gather_issue(part, N, D, Q, 0, world, world, mode)
        t = _load_coefz(coefz, N)
        c5 = _sinkhorn20(t, N) if sink else None
        if gather:
            ys = finish()
        else:
            ys = nl.ndarray((PMAX, N, Q), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ys, src=part.ap(pattern=[[Q, PMAX], [D, N], [1, Q]], offset=0))
        nisa.dma_copy(dst=y.ap(pattern=[[Q, Ph], [D, N], [1, Q]], offset=p * Ph * Q), src=ys[p * Ph:(p + 1) * Ph])
        if sink:
            _store_coef20(coef, t, c5, N, p, Ph)
        else:
            _store_coef_z(coef, t, t, N, p, Ph)  # coefz unchanged
        return y, coef

    _name(ag_sink_tkg, f"ag_sink_{int(gather)}{int(sink)}_w{world}{mode}_tkg")
    return ag_sink_tkg


VARIANTS = {"l64": dict(chunks=0, psum=False), "l64p": dict(chunks=0, psum=True)}
hc_pre_norm21_tkg, hc_post_pre_norm21_tkg = make_kernels(**VARIANTS["l64"])  # the production variant


# ------------------------------------------------------------------------------------------- torch entry points
_K = {}
PROGS = 2  # LNC2 grid


def kernels(variant: str = "l64"):
    """(hc_pre_norm21, hc_post_pre_norm21, hc_post20) of a variant as wrap_nki callers on the LNC2 grid, built once
    outside any traced region (defining an nki.jit kernel while dynamo traces fails: l64 / the bench call this first)."""
    if variant not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .mhc_nki import hc_post20_tkg

        pre, bnd = (hc_pre_norm21_tkg, hc_post_pre_norm21_tkg) if variant == "l64" else make_kernels(**VARIANTS[variant])
        _K[variant] = tuple(wrap_nki(nki.jit(k)) for k in (pre, bnd, hc_post20_tkg))
    return _K[variant]


def pre_norm(streams, w, norm_w, eps=1e-5, variant: str = "l64"):
    """`mhc.hc_pre_norm20_fused` with hc_pre_norm21_tkg -> (h [N, D] bf16, coef [128, N, 24] fp32 replicated)."""
    assert eps == 1e-5, eps
    return kernels(variant)[0][PROGS](streams.contiguous(), w["fnT"], w["cst128"], norm_w.contiguous())


def post_pre_norm(y, streams, coef, w, norm_w, eps=1e-5, variant: str = "l64"):
    """`mhc.hc_post_pre_norm20_fused` with hc_post_pre_norm21_tkg -> (streams2 [N, 4, D] bf16, h [N, D] bf16, coef2
    [128, N, 24]); w / norm_w: the next block's mHC weights (the FFN's, or the next layer's attention's)."""
    assert eps == 1e-5, eps
    return kernels(variant)[1][PROGS](y.contiguous(), streams.contiguous(), coef.contiguous(), w["fnT"], w["cst128"],
                                      norm_w.contiguous())


def post(y, streams, coef, variant: str = "l64"):
    """A block's hc_post from coef [128, N, 24] (fused20's hc_post20_tkg)."""
    return kernels(variant)[2][PROGS](y.contiguous(), streams.contiguous(), coef.contiguous())


_KS = []


def split_kernels():
    """(hc_pre_norm20z, hc_post_pre_norm20z, comb20) as wrap_nki callers on the LNC2 grid, built once outside any
    traced region (l64.L64Decode / the bench / the self-test call this first)."""
    if not _KS:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        _KS.extend(wrap_nki(nki.jit(k)) for k in (hc_pre_norm20z_tkg, hc_post_pre_norm20z_tkg, comb20_tkg))
    return tuple(_KS)


def pre_norm_z(streams, w, norm_w, eps=1e-5):
    """`mhc.hc_pre_norm20_fused` without the Sinkhorn -> (h, coefz [128, N, 24]: pre | post | z_comb); comb20 makes
    coefz the fused kernel's coef."""
    assert eps == 1e-5, eps
    return split_kernels()[0][PROGS](streams.contiguous(), w["fnT"], w["cst128"], norm_w.contiguous())


def post_pre_norm_z(y, streams, coef, w, norm_w, eps=1e-5):
    """`mhc.hc_post_pre_norm20_fused` without the next block's Sinkhorn; coef: a comb20 output -> (streams2, h,
    coefz)."""
    assert eps == 1e-5, eps
    return split_kernels()[1][PROGS](y.contiguous(), streams.contiguous(), coef.contiguous(), w["fnT"], w["cst128"],
                                     norm_w.contiguous())


def comb20(coefz):
    """The split Sinkhorn: coefz -> coef [128, N, 24] (bitwise the fused20 kernel's)."""
    return split_kernels()[2][PROGS](coefz.contiguous())


def make_cc_diag_kernels(world: int = WORLD):
    """j21 diagnostics (bench c1p3_gather_probe phase x): (ag_raw_sbuf, ag_raw_hbm, ar_raw) returning the raw
    collective result: the SBUF gather [128, world * Q] (g[p, r Q + q] = rank r's part[0, p Q + q]), the HBM gather
    [world, D], and an in-kernel all_reduce(add) [1, D]."""
    import nki.collectives as ncc

    def rg():
        return ncc.ReplicaGroup.from_partition_op(world, ncc.rg_partition_op.bitwise_and, 0)

    def ag_raw_sbuf_tkg(part):
        N, D = part.shape
        Q = D // PMAX
        src = nl.ndarray((PMAX, Q), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=src, src=part.ap(pattern=[[Q, PMAX], [1, Q]], offset=0))
        g = nl.ndarray((PMAX, world * Q), dtype=nl.float32, buffer=nl.sbuf)
        ncc.all_gather(srcs=[src], dsts=[g], replica_group=rg(), collective_dim=1)
        out = nl.ndarray((PMAX, world * Q), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=g)
        return out

    def ag_raw_hbm_tkg(part):
        N, D = part.shape
        g = nl.ndarray((world * N, D), dtype=nl.float32, buffer=nl.shared_hbm)
        ncc.all_gather(srcs=[part], dsts=[g], replica_group=rg(), collective_dim=0)
        Q = D // PMAX
        t = nl.ndarray((PMAX, world * N, Q), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=g.ap(pattern=[[Q, PMAX], [D, world * N], [1, Q]], offset=0))
        out = nl.ndarray((world * N, D), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out.ap(pattern=[[Q, PMAX], [D, world * N], [1, Q]], offset=0), src=t)
        return out

    def ar_raw_tkg(part):
        N, D = part.shape
        y = nl.ndarray((N, D), dtype=nl.float32, buffer=nl.shared_hbm)
        ncc.all_reduce(srcs=[part], dsts=[y], replica_group=rg(), op=nl.add)
        return y

    for f, nm in ((ag_raw_sbuf_tkg, "rawsbuf"), (ag_raw_hbm_tkg, "rawhbm"), (ar_raw_tkg, "rawar")):
        _name(f, f"ag_sink_{nm}_w{world}_tkg")  # (COLLECTIVE_KERNELS names)
    return ag_raw_sbuf_tkg, ag_raw_hbm_tkg, ar_raw_tkg


_KG = {}
GATHER_WORLD = WORLD  # tests: 1 (the NKI simulator's default communicator is a 1-rank world)
COLLECTIVE_KERNELS = ("gpost_pre_norm20z_", "gpost20_", "gsum_", "ag_sink_")  # name prefixes of in-kernel-CC kernels


def install_collective_detection():
    """j19: the lite backend loads (and compiles) a graph "with collective context" only when
    `_has_collectives_in_graph` finds a c10d collective or an `_compiler.nki_hop` kernel whose config reports
    has_collectives; `libtorch_neuronx_lite.nki.nki_hop.wrap_nki` (this engine's NKI path) carries no such flag, so a
    region whose only collective is inside an NKI kernel ran without it: on 64 ranks every rank's all_gather result
    held rank 0's chunk only (n 1 bitwise, n 32 / 64 = rank 0's row). This wraps the detector to also report the
    wrap_nki kernels named in COLLECTIVE_KERNELS. Idempotent; call before the first trace of such a region."""
    from libtorch_neuronx_lite._compiler.neuron_dynamo_backend import backend as B
    from libtorch_neuronx_lite.nki import nki_hop as H

    if getattr(B._has_collectives_in_graph, "_glm_cc", False):
        return
    orig = B._has_collectives_in_graph

    def name(f):
        return getattr(f, "__name__", None) or getattr(getattr(f, "func", None), "__name__", "") or ""

    def has_cc(gm):
        if orig(gm):
            return True
        for node in gm.graph.nodes:
            if node.op == "call_function" and node.target is H.nki_kernel_wrapper:
                if name(H.kernel_registry.get_func(node.kwargs["kernel_idx"])).startswith(COLLECTIVE_KERNELS):
                    return True
        return False

    has_cc._glm_cc = True
    B._has_collectives_in_graph = has_cc


def gather_kernels(n: int, mode: str = "sbuf", vec: str | None = None, rsf: str | None = None,
                   norm: str | None = None, spread: bool | None = None, nx: bool | None = None):
    """(gpost_pre_norm20z, gpost20, gsum) summing ranks 0..n-1 of the GATHER_WORLD gather, as wrap_nki callers on the
    LNC2 grid, built once outside any traced region (l64.L64Decode / the bench / the self-test call this first).
    vec: C1 plan 7's post-AR chain variant (default VEC, GLM_L64_MHC_VEC); rsf: C1 plan 8's (default RSF,
    GLM_L64_MHC_RSF); norm: C1 plan 9's (default NORM, GLM_L64_MHC_NORM); nx: plan 5 of c1-mtp's N > 1 forms (default
    NX, GLM_L64_MHC_NX; block NX_B) -- the callers pass nx False at N 1 (`_nx_of`), so the N 1 kernels keep their
    NEFFs."""
    vec = VEC if vec is None else vec
    rsf = RSF if rsf is None else rsf
    norm = NORM if norm is None else norm
    spread = SPREAD if spread is None else spread
    nx = NX if nx is None else nx
    key = (n, GATHER_WORLD, mode, vec, rsf, norm, spread, nx, NX_B if nx else 0)
    if key not in _KG:
        if GATHER_WORLD > 1:
            install_collective_detection()
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        _KG[key] = tuple(wrap_nki(nki.jit(k))
                         for k in make_gather_kernels(min(n, GATHER_WORLD), GATHER_WORLD, mode, vec, rsf, norm, spread,
                                                      nx, NX_B))
    return _KG[key]


def _spread_of(streams, spread):
    """The spread Sinkhorn applies at N > 1 rows only (N 1 keeps its kernels: the R1 step's NEFF is unchanged)."""
    return (SPREAD if spread is None else spread) and streams.shape[0] > 1


def _nx_of(streams, nx):
    """Plan 5 of c1-mtp: the N > 1 forms (NX) at N > 1 rows only (the N 1 kernels are unchanged)."""
    return (NX if nx is None else nx) and streams.shape[0] > 1


def gpost_pre_norm_z(part, streams, coefz, w, norm_w, n: int, eps=1e-5, mode: str = "sbuf", vec: str | None = None,
                     rsf: str | None = None, norm: str | None = None, spread: bool | None = None,
                     nx: bool | None = None):
    """C1 plan 3: AG(world) of this rank's fp32 partial part [N, D] + the deferred Sinkhorn of coefz (a z kernel's
    output) + the fixed-order sum of ranks 0..n-1 + hc_post + the next block's hc_pre_norm without its Sinkhorn
    -> (streams2, h, coefz2)."""
    assert eps == 1e-5, eps
    ks = gather_kernels(n, mode, vec, rsf, norm, _spread_of(streams, spread), _nx_of(streams, nx))
    return ks[0][PROGS](part.contiguous(), streams.contiguous(), coefz.contiguous(), w["fnT"], w["cst128"],
                        norm_w.contiguous())


def gpost(part, streams, coefz, n: int, mode: str = "sbuf", vec: str | None = None, rsf: str | None = None,
          norm: str | None = None, spread: bool | None = None, nx: bool | None = None):
    """C1 plan 3, the block end: AG + deferred Sinkhorn + sum + hc_post -> streams2."""
    ks = gather_kernels(n, mode, vec, rsf, norm, _spread_of(streams, spread), _nx_of(streams, nx))
    return ks[1][PROGS](part.contiguous(), streams.contiguous(), coefz.contiguous())


def gsum(part, n: int, mode: str = "sbuf"):
    """C1 plan 3: the in-kernel AG(world) + fixed-order sum of ranks 0..n-1 alone -> y [N, D] fp32."""
    return gather_kernels(n, mode, spread=False, nx=False)[2][PROGS](part.contiguous())  # (no Sinkhorn: one set)

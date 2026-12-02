"""Sparse DSA decode attention (round 8): absorbed MLA over each row's gathered top-512 selected pools plus the open
pool's causal tail, as one NKI kernel (`dsa.mla_attention_decode`; see dsa.md "Sparse decode kernel"). Plain function:
the caller applies `nki.jit` and launches it on the LNC2 grid (`[2]`).

`dsa_decode_tkg(q_lat, lat_rows, idxT, orow, bias)` -> o_lat [B, Hl, 512] bf16, for every row b and head h

    o_lat[b, h] = sum_k softmax_k(q_lat[b, h] . key_k) * key_k   over the row's keys k (fp32 statistics)

where the keys are the 4 tokens of each selected pool (one 4 KiB row of `lat` viewed as [S * Cmax/4, 2048]) and the
visible tokens of the open pool; q_lat already carries the 1/16 scale (`einsum(q, W_uk) * SCALE`, as the dense path).

Inputs (HBM; prepared by `dsa.decode_kernel_args` from the selection, see its docstring for the exact construction):
    q_lat     [B, Hl, 512] bf16      B even (rows split over the programs), (B / nprog) * Hl <= 128
    lat_rows  [S * Cmax/4, 2048] bf16  the post-write latent cache viewed as pool rows (no copy)
    idxT      [128, B * 4] int32     idxT[p, 4 b + g] = flat pool row (slot * Cmax/4 + pool) of row b's selection entry
                                     128 g + p (entries in ascending pool order; entries >= n_sel[b] hold a valid row)
    orow      [1, B] int32           flat row of each row's open pool (slot * Cmax/4 + min((pos + 1) // 4, Cmax/4 - 1))
    bias      [128, B * 5] fp32      additive key mask, 0 (key kept) or -1e30 (key dropped):
                                     [p, 5 b + g] (g < 4) for selection entry 128 g + p (kept iff g*128 + p < n_sel[b]);
                                     [p, 5 b + 4] for the tail tile of row b's program (partition 4 b' + i holds token i
                                     of the program's row b'; kept iff b' == b's program-local index and i < (pos+1) % 4)

Work split: program p owns rows [p * Bp, (p + 1) * Bp), Bp = B / nprog; both programs run the same static program.

Per program (static unroll, no `fori_loop`):
  q^T       q_lat rows -> [Bp*Hl, 512] -> 4 bit-exact TensorE transposes -> qT [128 d, 4 chunks, (b, h)] bf16.
  tail      one scalar-offset HWDGE read per row of its open pool row as [4 tokens, 512] into partitions 4b..4b+3 of
            tl [4 Bp, 512] (the 2-D [S*Cmax/4, 2048] view, two-level pattern [[512, 4], [1, 512]] inside one row);
            4 transposes -> tl^T, 4 matmuls -> logits of every (tail token, row) pair [4 Bp, Bp*Hl]; the bias keeps only
            each row's own visible tokens (key-major block 16 of the row's scores; partitions >= 4 Bp masked).
  per row   4 gathers of 128 pool rows each (one 4 KiB row per partition; a [128, 1] int32 SBUF vector offset, the
            nkilib moe_cte form) into the row's token-major buffer [128 pools, 4 tiles, (4 tokens x 512)];
            per tile 16 bit-exact TensorE transposes (token t, chunk c) -> lat^T [128 d, (t, c), 128 pools] bf16;
            logits key-major: for (tile, token) the [128 d, 128 pools] lat^T chunk is the stationary and the row's
            qT [128 d, Hl] the moving operand, 4 chunks accumulated in fp32 PSUM -> [128 pools, Hl];
            + the pool mask (bias) -> S[:, b, (tile, token), h] fp32.
  softmax   one batched chain per group of G = min(Bp, 8) rows (one group at B <= 16): per-partition max over the
            17 blocks, cross-partition max by a TensorE transpose + VectorE reduce, broadcast back by a ones matmul;
            E = exp(S - max) fp32 (ScalarE), P = bf16(E) (the attention weights for TensorE), the denominators
            sum_k E fp32: per-partition sums, then the partition sum on TensorE over an exact 3-way bf16 split
            (x1 + x2 + x3 == x) with a ones column (exact products, fp32 PSUM); reciprocal (VectorE, fp32).
  P x lat   per row 17 accumulating matmuls into one fp32 PSUM bank [Hl, 512]: stationary P[128 pools, Hl] of each
            (tile, token) block, moving the gathered token-major rows [128 pools, 512] (no transpose), then the tail
            block (stationary P[4 Bp, Hl], moving tl [4 Bp, 512]); o = PSUM * (1 / sum) in fp32, one bf16 rounding.
  out       one DMA of the program's [Hl, Bp, 512] block to o_lat.
Dropped keys get -1e30 added (their exp is exactly 0; every row keeps >= 1 key: the open pool's token pos when
(pos + 1) % 4 != 0, else the just-completed pool, which is visible and therefore selected).

DMA forms (glmflash/neuron/NOTES.md device-safety rules; trace-time checks in tests/test_dsa_decode_nki.py, source
checks in tests/test_round8_static.py): runtime offsets appear only on HBM sources read by `dma_copy` from the 2-D
[S * Cmax/4, 2048] view with `indirect_dim=0` and a two-level pattern whose partition step is non-zero and which stays
inside one row: the [128, 1] int32 vector-offset gather [[2048, 128], [1, 2048]] (`GATHER_DGE`) and the [1, 1] int32
scalar-offset HWDGE read [[512, 4], [1, 512]] of the open pool. Every offset tile is a dedicated SBUF tensor written by
a `tensor_copy` before its DMA; no dma_transpose, no [128, M > 1] offset, no stride-0 partition pattern, no
runtime-offset write, no compute instruction at a runtime offset; oob_mode stays `error` (the caller clamps every id).
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128  # partitions
KPOOL = 4  # tokens per pool
R = 512  # latent width (KV_LORA): one token's lat row
ROW = KPOOL * R  # one pool row of lat viewed as [S * Cmax/4, 2048]: 2048 bf16 = 4 KiB
NT = 4  # 128-pool tiles per row: the 512 selection entries
NCH = R // PMAX  # latent chunks of 128 (the logits' contraction tiles)
NTOK = NT * KPOOL  # (tile, token) score blocks of the selection
NBLK = NTOK + 1  # + the open pool's tail block
GROUP_MAX = 8  # rows per softmax group (each row's gathered tiles stay resident: 16 KiB per partition)
TR_BANK = 8  # bf16 [128, 128] transposes per PSUM bank (2 KiB per partition)
NEG = -1.0e30  # additive mask: s + NEG == NEG for every finite logit, exp(NEG - max) == 0
# DGE of the vector-offset gathers: moe_cte's default form (no dge_mode; neuronx-cc generates the descriptors on the
# software DGE). HWDGE cannot take a vector offset: the NKI front end rejects it ("dma_copy_indirect only supports
# SWDGE, got dge_mode=dge_mode.hwdge").
GATHER_DGE = "default"


def _gather_dge():
    return {"dge_mode": nisa.dge_mode.hwdge} if GATHER_DGE == "hwdge" else {}


def _split3(dst3, src, tmp):
    """src (fp32) -> dst3[0] + dst3[1] + dst3[2] == src exactly, each a bf16 tile (`mhc_nki._split3`)."""
    a, b, c = dst3
    nisa.tensor_copy(dst=a, src=src, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=tmp, data1=src, data2=a, op=nl.subtract, engine=nisa.engine.vector)
    nisa.tensor_copy(dst=b, src=tmp, engine=nisa.engine.vector)
    nisa.tensor_tensor(dst=c, data1=tmp, data2=b, op=nl.subtract, engine=nisa.engine.vector)


def dsa_decode_tkg(q_lat, lat_rows, idxT, orow, bias):
    B, Hl, Rq = q_lat.shape
    NR, W = lat_rows.shape
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    pid = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(Rq == R and W == ROW, f"dsa_decode_tkg needs q_lat [B, Hl, {R}] and lat rows [N, {ROW}]: "
                                        f"{tuple(q_lat.shape)}, {tuple(lat_rows.shape)}")
    kernel_assert(B % nprog == 0, f"dsa_decode_tkg needs B % {nprog} == 0 (rows split over the programs), got B={B}")
    Bp = B // nprog
    BH = Bp * Hl
    kernel_assert(0 < BH <= PMAX and 0 < KPOOL * Bp <= PMAX and NCH * BH <= 2 * R,
                  f"dsa_decode_tkg needs (B / {nprog}) * Hl <= 128: B={B}, Hl={Hl}")
    kernel_assert(tuple(idxT.shape) == (PMAX, B * NT) and tuple(orow.shape) == (1, B)
                  and tuple(bias.shape) == (PMAX, B * (NT + 1)),
                  f"idxT / orow / bias shapes {tuple(idxT.shape)} / {tuple(orow.shape)} / {tuple(bias.shape)} "
                  f"(B={B})")
    G = min(Bp, GROUP_MAX)
    kernel_assert(Bp % G == 0, f"dsa_decode_tkg rows per program {Bp} must be a multiple of the group {G}")
    GH = G * Hl
    T4 = KPOOL * Bp  # tail partitions: token i of program row b on partition 4 b + i
    f32, i32, bf16 = nl.float32, nl.int32, q_lat.dtype
    hw = nisa.dge_mode.hwdge
    queues = (nisa.engine.sync, nisa.engine.scalar)

    o_lat = nl.ndarray((B, Hl, R), dtype=bf16, buffer=nl.shared_hbm)

    # ---- the program's inputs (static DMAs)
    q_sb = nl.ndarray((BH, R), dtype=bf16, buffer=nl.sbuf)  # [(b, h), r]
    nisa.dma_copy(dst=q_sb, src=q_lat.ap(pattern=[[R, BH], [1, R]], offset=pid * BH * R))
    idx_sb = nl.ndarray((PMAX, Bp * NT), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=idx_sb, src=idxT.ap(pattern=[[B * NT, PMAX], [1, Bp * NT]], offset=pid * Bp * NT))
    bias_sb = nl.ndarray((PMAX, Bp, NT + 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bias_sb, src=bias.ap(pattern=[[B * (NT + 1), PMAX], [1, Bp * (NT + 1)]],
                                           offset=pid * Bp * (NT + 1)))
    orow_sb = nl.ndarray((1, Bp), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=orow_sb, src=orow.ap(pattern=[[B, 1], [1, Bp]], offset=pid * Bp))
    ones_row = nl.ndarray((1, PMAX), dtype=f32, buffer=nl.sbuf)  # broadcast stationary
    nisa.memset(dst=ones_row, value=1.0)
    ones_col = nl.ndarray((PMAX, 1), dtype=bf16, buffer=nl.sbuf)  # partition-sum moving operand
    nisa.memset(dst=ones_col, value=1.0)

    # ---- the open pools' tokens: one scalar-offset HWDGE read per row (its own [1, 1] id tile)
    tl = nl.ndarray((T4, R), dtype=bf16, buffer=nl.sbuf)
    for b in range(Bp):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=orow_sb[0:1, b:b + 1])
        nisa.dma_copy(dst=tl[KPOOL * b:KPOOL * (b + 1), :],
                      src=lat_rows.ap(pattern=[[R, KPOOL], [1, R]], offset=0, scalar_offset=ob, indirect_dim=0),
                      dge_mode=hw, engine=queues[b % 2])

    # ---- the selected pools: per row 4 gathers of 128 pool rows (a [128, 1] vector offset each), issued up front
    G_BUFS = [nl.ndarray((PMAX, NT, ROW), dtype=bf16, buffer=nl.sbuf) for _ in range(G)]

    def gather_row(b):
        gat = G_BUFS[b % G]
        for g in range(NT):
            vi = nl.ndarray((PMAX, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=vi, src=idx_sb[:, b * NT + g:b * NT + g + 1])
            nisa.dma_copy(dst=gat[:, g, :],
                          src=lat_rows.ap(pattern=[[ROW, PMAX], [1, ROW]], offset=0, vector_offset=vi, indirect_dim=0),
                          **_gather_dge())

    for b in range(G):
        gather_row(b)

    # ---- q^T per latent chunk (bit-exact transposes): qT[d, c, (b, h)]
    ps_q = nl.ndarray((PMAX, NCH * BH), dtype=bf16, buffer=nl.psum)
    for c in range(NCH):
        nisa.nc_transpose(dst=ps_q[:, c * BH:(c + 1) * BH], data=q_sb[:, c * PMAX:(c + 1) * PMAX],
                          engine=nisa.engine.tensor)
    qT = nl.ndarray((PMAX, NCH, BH), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qT.reshape((PMAX, NCH * BH)), src=ps_q, engine=nisa.engine.vector)

    # ---- key-major logits S[pool | tail token, (b, block, h)] fp32 (+ mask); the tail block first
    S = nl.ndarray((PMAX, Bp * NBLK * Hl), dtype=f32, buffer=nl.sbuf)
    S4 = S.reshape((PMAX, Bp, NBLK, Hl))
    nisa.memset(dst=S4[:, :, NTOK, :], value=NEG)  # tail partitions >= 4 Bp: no key
    ps_tt = nl.ndarray((PMAX, NCH * T4), dtype=bf16, buffer=nl.psum)
    for c in range(NCH):
        nisa.nc_transpose(dst=ps_tt[:, c * T4:(c + 1) * T4], data=tl[:, c * PMAX:(c + 1) * PMAX],
                          engine=nisa.engine.tensor)
    tlT = nl.ndarray((PMAX, NCH, T4), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=tlT.reshape((PMAX, NCH * T4)), src=ps_tt, engine=nisa.engine.vector)
    ps_ts = nl.ndarray((T4, BH), dtype=f32, buffer=nl.psum)
    for c in range(NCH):
        nisa.nc_matmul(dst=ps_ts, stationary=tlT[:, c, :], moving=qT[:, c, :], accumulate=c > 0)
    nisa.tensor_tensor(dst=S4[0:T4, :, NTOK, :], data1=ps_ts.reshape((T4, Bp, Hl)),
                       data2=bias_sb[0:T4, :, NT].expand_dim(2).broadcast(2, Hl), op=nl.add,
                       engine=nisa.engine.vector)

    lT = [nl.ndarray((PMAX, KPOOL * NCH, PMAX), dtype=bf16, buffer=nl.sbuf) for _ in range(2)]
    o_sb = nl.ndarray((Hl, Bp, R), dtype=bf16, buffer=nl.sbuf)
    n_tile = 0

    for g0 in range(0, Bp, G):
        if g0 > 0:
            for b in range(g0, g0 + G):
                gather_row(b)  # the next group's gathers (each buffer is free once its row's P x lat is issued)
        # ---- logits of the group's rows
        for b in range(g0, g0 + G):
            gat = G_BUFS[b % G]
            ps_s = nl.ndarray((PMAX, NTOK * Hl), dtype=f32, buffer=nl.psum)
            for g in range(NT):
                L = lT[n_tile % 2]
                n_tile += 1
                for half in range(KPOOL * NCH // TR_BANK):
                    pt = nl.ndarray((PMAX, TR_BANK * PMAX), dtype=bf16, buffer=nl.psum)
                    for k in range(TR_BANK):
                        tc = half * TR_BANK + k
                        t, c = tc // NCH, tc % NCH
                        nisa.nc_transpose(dst=pt[:, k * PMAX:(k + 1) * PMAX],
                                          data=gat[:, g, t * R + c * PMAX:t * R + (c + 1) * PMAX],
                                          engine=nisa.engine.tensor)
                    nisa.tensor_copy(dst=L[:, half * TR_BANK:(half + 1) * TR_BANK, :].reshape(
                        (PMAX, TR_BANK * PMAX)), src=pt, engine=nisa.engine.vector if half == 0 else nisa.engine.scalar)
                for t in range(KPOOL):
                    blk = g * KPOOL + t
                    for c in range(NCH):
                        nisa.nc_matmul(dst=ps_s[:, blk * Hl:(blk + 1) * Hl], stationary=L[:, t * NCH + c, :],
                                       moving=qT[:, c, b * Hl:(b + 1) * Hl])  # flags inferred (several groups)
            s0 = b * NBLK * Hl
            nisa.tensor_tensor(dst=S[:, s0:s0 + NTOK * Hl].reshape((PMAX, NT, KPOOL, Hl)),
                               data1=ps_s.reshape((PMAX, NT, KPOOL, Hl)),
                               data2=bias_sb[:, b, 0:NT].expand_dim(2).broadcast(2, KPOOL).expand_dim(3).broadcast(
                                   3, Hl), op=nl.add, engine=nisa.engine.vector)

        # ---- one softmax chain for the group (fp32 statistics)
        Sg = S[:, g0 * NBLK * Hl:(g0 + G) * NBLK * Hl].reshape((PMAX, G, NBLK, Hl))
        pmax = nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=pmax, op=nl.maximum, data=Sg.permute((0, 1, 3, 2)), axis=3)
        ps_m = nl.ndarray((GH, PMAX), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_m, data=pmax.reshape((PMAX, GH)), engine=nisa.engine.tensor)
        nmax = nl.ndarray((GH, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=nmax, op=nl.maximum, data=ps_m, axis=1, negate=True)
        ps_r = nl.ndarray((1, GH), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=ps_r, data=nmax, engine=nisa.engine.tensor)
        nrow = nl.ndarray((1, GH), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=nrow, src=ps_r, engine=nisa.engine.vector)
        ps_b = nl.ndarray((PMAX, GH), dtype=f32, buffer=nl.psum)  # -max of every (row, head), on every partition
        nisa.nc_matmul(dst=ps_b, stationary=ones_row, moving=nrow, accumulate=False)
        E = nl.ndarray((PMAX, G, NBLK, Hl), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=E, data1=Sg, data2=ps_b.reshape((PMAX, G, Hl)).expand_dim(2).broadcast(2, NBLK),
                           op=nl.add, engine=nisa.engine.vector)
        nisa.activation(dst=E, op=nl.exp, data=E)
        P = nl.ndarray((PMAX, G, NBLK, Hl), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=P, src=E, engine=nisa.engine.vector)
        rs = nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=rs, op=nl.add, data=E.permute((0, 1, 3, 2)), axis=3)
        parts = [nl.ndarray((PMAX, G, Hl), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]
        _split3(parts, rs, nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf))
        ps_d = nl.ndarray((Hl, G), dtype=f32, buffer=nl.psum)  # denominators [h, row]
        for i in range(G):
            for k in range(3):
                nisa.nc_matmul(dst=ps_d[:, i:i + 1], stationary=parts[k][:, i, :], moving=ones_col)  # inferred
        inv = nl.ndarray((Hl, G), dtype=f32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv, data=ps_d)

        # ---- P x lat on the token-major rows (+ the tail), normalised in fp32, one bf16 rounding
        for i in range(G):
            b = g0 + i
            gat = G_BUFS[b % G]
            po = nl.ndarray((Hl, R), dtype=f32, buffer=nl.psum)
            for g in range(NT):
                for t in range(KPOOL):
                    blk = g * KPOOL + t
                    nisa.nc_matmul(dst=po, stationary=P[:, i, blk, :], moving=gat[:, g, t * R:(t + 1) * R],
                                   accumulate=blk > 0)
            nisa.nc_matmul(dst=po, stationary=P[0:T4, i, NTOK, :], moving=tl, accumulate=True)
            nisa.tensor_scalar(dst=o_sb[:, b, :], data=po, op0=nl.multiply, operand0=inv[:, i:i + 1],
                               engine=nisa.engine.vector)

    nisa.dma_copy(dst=o_lat.ap(pattern=[[R, Hl], [Hl * R, Bp], [1, R]], offset=pid * Bp * Hl * R), src=o_sb)
    return o_lat

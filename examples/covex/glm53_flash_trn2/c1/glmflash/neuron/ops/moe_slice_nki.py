"""C1 plan 1 (stage 1): decode MoE over EXPERT SLICES (ETP_k x EP_{64/k}) for the 64-rank latency layout, one NKI
kernel per layer and rank (the bench measures it on one core; nothing in the engine calls it yet).

Every routed expert's 2048-wide intermediate is cut into k slices of Is = 2048 / k features (k in {8, 16, 64}: Is 256,
128, 32); a rank holds one slice of each expert of its EP group (k 64: one 32-feature slice of every expert, 0.39 MB
FP8 per expert). The kernel computes, for R <= 16 rows and NI items (item = one expert slice held by this rank), the
rank's fp32 partial of the routed (+ shared) expert output:

    y[o, r] = sum_items sum_{i in slice} Wd[o, i] * h_item[i, r]
    h_item[i, r] = bf16( silu(min(g, 10)) * clamp(u, -10, 10) * aff[item, r] )      (g / u: the slice's gate / up rows)

i.e. the numerics of the routed-row decode kernel (`moe_fp8_nki.py`: fp32 block-scaled partial products of the FP8
bytes, the clamped SwiGLU and the routing weight in fp32, one bf16 rounding of h, fp32 accumulation of the down
partials), restricted to the slice's features. Summing the 64 ranks' partials (fixed rank order, fp32) gives the
layer's MoE output.

Plain function: the caller applies `nki.jit` and launches it on the LNC2 grid ([2]); program p takes items p, p + 2,
... (NI even: the caller pads with a zero-affinity item on a valid slice). Output parts [nprog, 128, NOB * R] fp32: partition q, column (ob, r) = output 128 ob + q of row r
(the caller sums the two programs in fp32 and permutes: `moe_slice.sum_parts`).

Inputs (HBM; every per-slice tensor is a 2-D view [E_S, row] so a runtime-offset DMA selects a row by
`scalar_offset` on dim 0; layouts built at load time by `moe_slice.slice_layouts`):
    x      [R, H] bf16
    w_gu   [E_S, 128 * KB * 2 * Is] fp8   per slice [k, kb, gate|up, i] = W_{gate|up}[i0 + i, 128 kb + k]
    gu_sc  [E_S, Pf * NF * 2 * KB] fp32   per slice [p, jt, gate|up, kb] = s_{gate|up}[(i0 + Pf jt + p) // 128, kb]
    w_dn   [E_S, Pf * NF * H] fp8         per slice [p, jt, o] = Wd[o, i0 + Pf jt + p]
    dn_sc  [E_S, 128 * NF * NOB] fp32     per slice [q, jt, ob] = s_dn[ob, (i0 + Pf jt) // 128] (every partition)
    ids    [1, NI] int32                  the items' slice rows (clamped to [0, E_S - 1] by the caller)
    aff    [Pf, NI * R] fp32              per item and row the routing weight (incl. x2.5; 1.0 for the shared slice,
                                          0 for rows not routed to the item), the same on every partition
(Pf = min(Is, 128) feature partitions per tile, NF = Is / Pf feature tiles, KB = H / 128, NOB = H / 128.)

Per item (statically unrolled: no fori_loop, so nothing drains between items and every DMA can be in flight):
  gate|up  per feature tile jt and gate|up g: KB matmuls (stationary: the slice's [128 k, Pf] block of block row kb,
           FP8; moving: x^T[kb] [128, R] bf16) into separate PSUM columns [Pf, kb, R]; ONE VectorE multiply by the
           per-partition scale rows [Pf, kb] (broadcast over R) and ONE reduce over kb -> fp32 g / u [Pf, R].
  SwiGLU   min / clamp / silu / product / routing weight, fp32, one rounding to bf16 h [Pf, R].
  down     per jt: NOB matmuls (stationary: Wd^T rows [Pf, 128 o] FP8; moving h [Pf, R]) into PSUM [128, ob, R]; one
           VectorE multiply by the down scale [128, ob] and one add into the fp32 accumulator acc_y [128, ob, R].
Weights stream through a ring of NB item slots (WAR on the slot only), on the two HWDGE queues (SP / ACT) alternating.

DMA forms (glmflash/neuron/NOTES.md device-safety rules): runtime offsets only on HBM sources read by HWDGE
`dma_copy` from 2-D [E_S, row] views with `indirect_dim=0`, a dedicated [1, 1] int32 SBUF offset tile per item
(written by `tensor_copy` from the ids tile before the item's DMAs), and a two-level pattern whose partition step is
non-zero and which stays inside one row; every other DMA static; scale data needed on every partition is laid out per
partition in HBM; no stride-0 partition pattern; no compute instruction at a runtime offset; writes only to the
kernel's own output.
"""

import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.kernel_assert import kernel_assert

PMAX = 128
R_MAX = 16  # rows per call (KB * R and NOB * R fp32 fit one PSUM bank)
PSUM_FMAX = 512
RING_BYTES = 96 * 1024  # per-partition SBUF budget of the weight ring (gate|up + down slots)
LIMIT = 10.0  # swiglu_limit


def ring_slots(NJ: int, Is: int, H: int) -> int:
    """Item slots of the weight ring: as many as fit RING_BYTES per partition (>= 2), at most the program's items."""
    KB = H // PMAX
    NF = max(1, Is // PMAX)
    per = KB * 2 * Is + NF * H  # fp8 bytes per partition of one item (gate|up on 128 partitions, down on Pf)
    return max(1, min(NJ, max(2, RING_BYTES // per)))


def moe_slice_tkg(x, w_gu, gu_sc, w_dn, dn_sc, ids, aff):
    R, H = x.shape
    ES = w_gu.shape[0]
    NI = ids.shape[1]
    KB = H // PMAX
    NOB = H // PMAX
    kernel_assert(H % PMAX == 0 and 0 < R <= R_MAX, f"moe_slice_tkg needs H % 128 == 0, 0 < R <= {R_MAX}: {R}, {H}")
    kernel_assert(w_gu.shape[1] % (PMAX * KB * 2) == 0, f"w_gu {tuple(w_gu.shape)} vs H={H}")
    Is = w_gu.shape[1] // (PMAX * KB * 2)
    NF = max(1, Is // PMAX)
    Pf = Is // NF
    kernel_assert(Pf * NF == Is and (Is <= PMAX or Is % PMAX == 0) and Pf % 32 == 0,
                  f"moe_slice_tkg slice width Is={Is}: a multiple of 32 up to 128, else of 128")
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(NI % nprog == 0, f"moe_slice_tkg needs NI % nprog == 0 (pad with a zero-affinity item): {NI}")
    NJ = NI // nprog
    kernel_assert(tuple(gu_sc.shape) == (ES, Pf * NF * 2 * KB) and tuple(w_dn.shape) == (ES, Pf * NF * H)
                  and tuple(dn_sc.shape) == (ES, PMAX * NF * NOB) and tuple(aff.shape) == (Pf, NI * R),
                  f"moe_slice_tkg layouts: gu_sc {tuple(gu_sc.shape)} w_dn {tuple(w_dn.shape)} dn_sc "
                  f"{tuple(dn_sc.shape)} aff {tuple(aff.shape)} (ES={ES} Is={Is} NI={NI} R={R})")
    kernel_assert(KB * R <= PSUM_FMAX and NOB * R <= PSUM_FMAX, f"PSUM: KB*R, NOB*R <= {PSUM_FMAX}")
    NB = ring_slots(NJ, Is, H)

    fp8 = nl.float8_e4m3
    wg = w_gu if w_gu.dtype == fp8 else w_gu.view(fp8)
    wd = w_dn if w_dn.dtype == fp8 else w_dn.view(fp8)
    f32, bf16, i32 = nl.float32, nl.bfloat16, nl.int32
    hw = nisa.dge_mode.hwdge
    sp, aq = nisa.engine.sync, nisa.engine.scalar
    vec, act, tens = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
    GUW = KB * 2 * Is  # fp8 bytes per partition of a slice's gate|up
    GSW = NF * 2 * KB  # gate|up scale values per partition
    DNW = NF * H  # fp8 bytes per partition of a slice's down rows
    DSW = NF * NOB  # down scale values per partition

    parts = nl.ndarray((nprog, PMAX, NOB * R), dtype=f32, buffer=nl.shared_hbm)  # [p, q, (ob, r)]: output 128 ob + q

    # ---- the program's item ids, one [1, 1] offset tile per item (the device-proven scalar-offset form)
    id_sb = nl.ndarray((1, NJ), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=id_sb, src=ids.ap(pattern=[[NI, 1], [nprog, NJ]], offset=p))
    offs = []
    for j in range(NJ):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=id_sb[0:1, j:j + 1])
        offs.append(ob)

    # ---- the weight ring (allocated up front) and the per-item loads
    gu_r = nl.ndarray((PMAX, NB, GUW), dtype=fp8, buffer=nl.sbuf)
    dn_r = nl.ndarray((Pf, NB, DNW), dtype=fp8, buffer=nl.sbuf)
    gs_r = nl.ndarray((Pf, NB, GSW), dtype=f32, buffer=nl.sbuf)
    ds_r = nl.ndarray((PMAX, NB, DSW), dtype=f32, buffer=nl.sbuf)

    def load_item(j):
        b = j % NB
        q0, q1 = (sp, aq) if j % 2 == 0 else (aq, sp)
        nisa.dma_copy(dst=gu_r[:, b, :], src=wg.ap(pattern=[[GUW, PMAX], [1, GUW]], offset=0, scalar_offset=offs[j],
                                                    indirect_dim=0), dge_mode=hw, engine=q0)
        nisa.dma_copy(dst=gs_r[:, b, :], src=gu_sc.ap(pattern=[[GSW, Pf], [1, GSW]], offset=0, scalar_offset=offs[j],
                                                       indirect_dim=0), dge_mode=hw, engine=q1)
        nisa.dma_copy(dst=dn_r[:, b, :], src=wd.ap(pattern=[[DNW, Pf], [1, DNW]], offset=0, scalar_offset=offs[j],
                                                    indirect_dim=0), dge_mode=hw, engine=q1)
        nisa.dma_copy(dst=ds_r[:, b, :], src=dn_sc.ap(pattern=[[DSW, PMAX], [1, DSW]], offset=0,
                                                       scalar_offset=offs[j], indirect_dim=0), dge_mode=hw, engine=q0)

    for j in range(NB):
        load_item(j)

    # ---- x^T [128, KB, R] (bit-exact bf16 TensorE transposes) and the program's routing weights [Pf, NJ, R]
    x_sb = nl.ndarray((R, H), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    RP = R + R % 2  # bf16 PSUM columns per k-tile, even: every transpose output starts 4-byte aligned
    pxT = nl.ndarray((PMAX, KB, RP), dtype=bf16, buffer=nl.psum)
    for kb in range(KB):
        nisa.nc_transpose(dst=pxT[:, kb, 0:R], data=x_sb[0:R, kb * PMAX:(kb + 1) * PMAX], engine=tens)
    xT = nl.ndarray((PMAX, KB, R), dtype=bf16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=xT, src=pxT[:, :, 0:R], engine=vec)
    aff_sb = nl.ndarray((Pf, NJ, R), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=aff_sb, src=aff.ap(pattern=[[NI * R, Pf], [nprog * R, NJ], [1, R]], offset=p * R))

    acc_y = nl.ndarray((PMAX, NOB, R), dtype=f32, buffer=nl.sbuf)  # y^T of output 128 ob + q
    nisa.memset(dst=acc_y, value=0.0, engine=nisa.engine.gpsimd)
    NPS = 2  # PSUM ring depth per role (gate, up, down): 6 tiles of <= 1 bank
    ps_g = [nl.ndarray((Pf, KB * R), dtype=f32, buffer=nl.psum) for _ in range(NPS)]
    ps_u = [nl.ndarray((Pf, KB * R), dtype=f32, buffer=nl.psum) for _ in range(NPS)]
    ps_d = [nl.ndarray((PMAX, NOB * R), dtype=f32, buffer=nl.psum) for _ in range(NPS)]
    tg = nl.ndarray((Pf, KB, R), dtype=f32, buffer=nl.sbuf)
    tu = nl.ndarray((Pf, KB, R), dtype=f32, buffer=nl.sbuf)
    g_f = nl.ndarray((Pf, R), dtype=f32, buffer=nl.sbuf)
    u_f = nl.ndarray((Pf, R), dtype=f32, buffer=nl.sbuf)
    h_bf = nl.ndarray((Pf, NF, R), dtype=bf16, buffer=nl.sbuf)
    td = nl.ndarray((PMAX, NOB, R), dtype=f32, buffer=nl.sbuf)

    k = 0
    for j in range(NJ):
        b = j % NB
        for jt in range(NF):
            pg, pu = ps_g[k % NPS], ps_u[k % NPS]
            for g, pt in ((0, pg), (1, pu)):
                for kb in range(KB):
                    c0 = (kb * 2 + g) * Is + jt * Pf
                    nisa.nc_matmul(dst=pt[:, kb * R:(kb + 1) * R], stationary=gu_r[:, b, c0:c0 + Pf],
                                   moving=xT[:, kb, :], accumulate=False)
            # block-scaled partials summed over kb in fp32
            for g, pt, tt, red in ((0, pg, tg, g_f), (1, pu, tu, u_f)):
                s0 = (jt * 2 + g) * KB
                nisa.tensor_tensor(dst=tt, data1=pt.reshape((Pf, KB, R)),
                                   data2=gs_r[:, b, s0:s0 + KB].expand_dim(2).broadcast(2, R), op=nl.multiply,
                                   engine=vec)
                nisa.tensor_reduce(dst=red, op=nl.add, data=tt.permute((0, 2, 1)), axis=2)
            # clamped SwiGLU x routing weight, fp32, one rounding to bf16
            nisa.tensor_scalar(dst=g_f, data=g_f, op0=nl.minimum, operand0=LIMIT, engine=vec)
            nisa.tensor_scalar(dst=u_f, data=u_f, op0=nl.maximum, operand0=-LIMIT, op1=nl.minimum, operand1=LIMIT,
                               engine=vec)
            nisa.activation(dst=g_f, op=nl.silu, data=g_f)
            nisa.tensor_tensor(dst=g_f, data1=g_f, data2=u_f, op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=h_bf[:, jt, :], data1=g_f, data2=aff_sb[:, j, :], op=nl.multiply, engine=vec)
            k += 1
        for jt in range(NF):
            pd = ps_d[k % NPS]
            for ob in range(NOB):
                nisa.nc_matmul(dst=pd[:, ob * R:(ob + 1) * R], stationary=dn_r[:, b, jt * H + ob * PMAX:
                                                                                 jt * H + (ob + 1) * PMAX],
                               moving=h_bf[:, jt, :], accumulate=False)
            sc = ds_r[:, b, jt * NOB:(jt + 1) * NOB].expand_dim(2).broadcast(2, R)
            nisa.tensor_tensor(dst=td, data1=pd.reshape((PMAX, NOB, R)), data2=sc, op=nl.multiply, engine=vec)
            nisa.tensor_tensor(dst=acc_y, data1=acc_y, data2=td, op=nl.add, engine=vec)
            k += 1
        if j + NB < NJ:
            load_item(j + NB)  # into the slot this item released

    # partition q holds outputs 128 ob + q: one contiguous run per partition (stage 1 j3: the [H, R] scatter of 4R-byte
    # runs cost ~40 us of DMA descriptors); the caller permutes (`moe_slice.sum_parts`)
    nisa.dma_copy(dst=parts.ap(pattern=[[NOB * R, PMAX], [1, NOB * R]], offset=p * PMAX * NOB * R), src=acc_y)
    return parts


# ---------------------------------------------------------------------------------------------------------------------
# k 64 (Is 32): the packed single-DMA form. One slice = ONE HBM row of 128 partitions x ROWB bytes:
#   [gu: 16 j x 128 (h, g, f) fp8 | dn: 1024 fp8 | gs: 16 fp32 | ds: 32 fp32]  (moe_slice.slice64_layout)
#   gu[k, j, (h, g, f)] = W_g|u[i0 + f, 128 (2 j + h) + k]          (two k-blocks side by side in one stationary)
#   dn[(c, i), n]       = Wd[1024 c + n, i0 + i]                     (the down rows of quadrant c: outputs 1024 c ..)
#   gs[(h, g, f), j]    = s_g|u[i0 // 128, 2 j + h]
#   ds[*, (m, c)]       = s_dn[8 c + m, i0 // 128]                   (every partition)
# Per item (R rows): 16 gate|up matmuls (stationary [128 k, 128 (h, g, f)] FP8, moving [x^T(2j) | x^T(2j+1)] [128,
# 2R]: partitions h = 0 hold the even k-blocks' partials in columns 0..R-1, h = 1 the odd ones in R..2R-1); one
# VectorE scale multiply and one reduce over j; the valid column block per half copied out; one fp32 TensorE transpose
# (exact) -> [R, 128] rows: g = even + odd halves, u likewise (free-dim adds); the clamped SwiGLU x routing weight,
# fp32, one bf16 rounding -> h [R, 32]; h replicated 4x along the free dim and transposed (bf16, exact) -> h on all
# four quadrants [128, R], masked to the block diagonal h_bd [128, (c, r)]; 8 down matmuls (stationary dn[:, 128 m ..]
# [128 (c, i), 128], moving h_bd [128, 4R]: quadrant c contributes only to column block c) -> PSUM [128, (m, c, r)] =
# outputs 1024 c + 128 m + q; one scale multiply and one add into acc_y. 26 TensorE instructions per item (the
# generic form: 96) and ONE weight DMA per item (the generic form: 4).
SL_IS = 32
SL_GU = 16 * PMAX  # fp8 bytes per partition: 16 j x 128 columns
SL_DN = 1024
SL_GS = 16  # fp32 values
SL_DS = 32
ROWB = SL_GU + SL_DN + 4 * (SL_GS + SL_DS)  # 3264 bytes per partition
RING64 = 16


def _x_transposed(x, R, KB):
    """x [R, H] (HBM) -> x^T [128, KB, R] bf16 in SBUF (bit-exact TensorE transposes; even PSUM columns)."""
    bf16 = x.dtype
    RP = R + R % 2
    x_sb = nl.ndarray((R, KB * PMAX), dtype=bf16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    pxT = nl.ndarray((PMAX, KB, RP), dtype=bf16, buffer=nl.psum)
    for kb in range(KB):
        nisa.nc_transpose(dst=pxT[:, kb, 0:R], data=x_sb[0:R, kb * PMAX:(kb + 1) * PMAX], engine=nisa.engine.tensor)
    xT = nl.ndarray((PMAX, KB, R), dtype=bf16, buffer=nl.sbuf)  # [k, kb, r]; viewed [k, j, (h, r)]
    nisa.tensor_copy(dst=xT, src=pxT[:, :, 0:R], engine=nisa.engine.vector)
    return xT


def _core64(tb, offs, xT, aff_sb, parts, R, KB, NJ, p, load_first=None):
    """The packed k-64 items of this program: offs[j] the [1, 1] slice-row offset tile of item j, aff_sb [R, NJ] fp32 the
    rows' routing weights, xT [128, KB, R]; writes parts[p] [128, (m, c, r)]. load_first(load_item) issues the ring's
    first loads (called before anything else here) and returns (xT, aff_sb)."""
    J = KB // 2
    NM = 8
    NB = min(NJ, RING64)
    fp8, u8 = nl.float8_e4m3, nl.uint8
    f32, bf16 = nl.float32, nl.bfloat16
    hw = nisa.dge_mode.hwdge
    sp, aq = nisa.engine.sync, nisa.engine.scalar
    vec, tens = nisa.engine.vector, nisa.engine.tensor
    RP = R + R % 2
    ring = nl.ndarray((PMAX, NB, ROWB), dtype=u8, buffer=nl.sbuf)

    def load_item(j):
        if isinstance(offs[j], tuple):  # ("row", static row index expression): a static DMA, no routing dependency
            nisa.dma_copy(dst=ring[:, j % NB, :], src=tb.ap(pattern=[[ROWB, PMAX], [1, ROWB]],
                                                            offset=offs[j][1] * PMAX * ROWB),
                          dge_mode=hw, engine=sp if j % 2 == 0 else aq)
            return
        nisa.dma_copy(dst=ring[:, j % NB, :], src=tb.ap(pattern=[[ROWB, PMAX], [1, ROWB]], offset=0,
                                                        scalar_offset=offs[j], indirect_dim=0),
                      dge_mode=hw, engine=sp if j % 2 == 0 else aq)

    if load_first is not None:
        xT, aff_sb = load_first(load_item, NB)
    else:
        for j in range(NB):
            load_item(j)
    xT2 = xT.reshape((PMAX, J, 2 * R))
    # quadrant mask qm[(c, i), c'] = (c == c') (exact 0 / 1), bf16
    ones = nl.ndarray((PMAX, 4), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    qm = nl.ndarray((PMAX, 4), dtype=bf16, buffer=nl.sbuf)
    nisa.affine_select(dst=qm, pattern=[[-SL_IS, 4]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0,
                       cmp_op=nl.greater_equal, offset=0)
    qm2 = nl.ndarray((PMAX, 4), dtype=bf16, buffer=nl.sbuf)  # (p - 32 c' >= 32) -> 1: subtract to get the diagonal
    nisa.affine_select(dst=qm2, pattern=[[-SL_IS, 4]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0,
                       cmp_op=nl.greater_equal, offset=-SL_IS)
    nisa.tensor_tensor(dst=qm, data1=qm, data2=qm2, op=nl.subtract, engine=vec)

    acc_y = nl.ndarray((PMAX, NM, 4, R), dtype=f32, buffer=nl.sbuf)  # [q, m, c, r]: output 1024 c + 128 m + q
    nisa.memset(dst=acc_y, value=0.0, engine=nisa.engine.gpsimd)
    NPS = 2
    ps_gu = [nl.ndarray((PMAX, J * 2 * R), dtype=f32, buffer=nl.psum) for _ in range(NPS)]
    ps_tr = [nl.ndarray((R, PMAX), dtype=f32, buffer=nl.psum) for _ in range(NPS)]
    ps_h = [nl.ndarray((PMAX, RP), dtype=bf16, buffer=nl.psum) for _ in range(NPS)]
    ps_d = [nl.ndarray((PMAX, NM * 4 * R), dtype=f32, buffer=nl.psum) for _ in range(NPS)]
    tgu = nl.ndarray((PMAX, J, 2 * R), dtype=f32, buffer=nl.sbuf)
    red = nl.ndarray((PMAX, 2 * R), dtype=f32, buffer=nl.sbuf)
    acc2 = nl.ndarray((PMAX, R), dtype=f32, buffer=nl.sbuf)
    rows = nl.ndarray((R, PMAX), dtype=f32, buffer=nl.sbuf)
    gg = nl.ndarray((R, SL_IS), dtype=f32, buffer=nl.sbuf)
    uu = nl.ndarray((R, SL_IS), dtype=f32, buffer=nl.sbuf)
    h4 = nl.ndarray((R, 4, SL_IS), dtype=bf16, buffer=nl.sbuf)
    hbd = nl.ndarray((PMAX, 4, R), dtype=bf16, buffer=nl.sbuf)
    td = nl.ndarray((PMAX, NM, 4, R), dtype=f32, buffer=nl.sbuf)
    for j in range(NJ):
        b = j % NB
        s = j % NPS
        slot = ring[:, b, :]
        gs = slot[:, SL_GU + SL_DN:SL_GU + SL_DN + 4 * SL_GS].view(f32)  # [128, 16]
        ds = slot[:, SL_GU + SL_DN + 4 * SL_GS:ROWB].view(f32)  # [128, 32] = (m, c)
        pg = ps_gu[s]
        for jj in range(J):
            nisa.nc_matmul(dst=pg[:, jj * 2 * R:(jj + 1) * 2 * R], stationary=slot[:, jj * PMAX:(jj + 1) * PMAX].view(fp8),
                           moving=xT2[:, jj, :], accumulate=False)
        nisa.tensor_tensor(dst=tgu, data1=pg.reshape((PMAX, J, 2 * R)), data2=gs.expand_dim(2).broadcast(2, 2 * R),
                           op=nl.multiply, engine=vec)
        nisa.tensor_reduce(dst=red, op=nl.add, data=tgu.permute((0, 2, 1)), axis=2)
        nisa.tensor_copy(dst=acc2[0:64, :], src=red[0:64, 0:R], engine=vec)  # even k-blocks: x^T(2j) columns
        nisa.tensor_copy(dst=acc2[64:PMAX, :], src=red[64:PMAX, R:2 * R], engine=vec)  # odd: x^T(2j + 1) columns
        pt = ps_tr[s]
        nisa.nc_transpose(dst=pt, data=acc2, engine=tens)  # fp32, exact: rows [r, (h, g, f)]
        nisa.tensor_copy(dst=rows, src=pt, engine=vec)
        nisa.tensor_tensor(dst=gg, data1=rows[:, 0:32], data2=rows[:, 64:96], op=nl.add, engine=vec)
        nisa.tensor_tensor(dst=uu, data1=rows[:, 32:64], data2=rows[:, 96:128], op=nl.add, engine=vec)
        nisa.tensor_scalar(dst=gg, data=gg, op0=nl.minimum, operand0=LIMIT, engine=vec)
        nisa.tensor_scalar(dst=uu, data=uu, op0=nl.maximum, operand0=-LIMIT, op1=nl.minimum, operand1=LIMIT,
                           engine=vec)
        nisa.activation(dst=gg, op=nl.silu, data=gg)
        nisa.tensor_tensor(dst=gg, data1=gg, data2=uu, op=nl.multiply, engine=vec)
        # h x routing weight (per-row scalar), one bf16 rounding, replicated on the 4 column blocks
        nisa.tensor_scalar(dst=h4, data=gg.expand_dim(1).broadcast(1, 4), op0=nl.multiply,
                           operand0=aff_sb[:, j:j + 1], engine=vec)
        ph = ps_h[s]
        nisa.nc_transpose(dst=ph[:, 0:R], data=h4.reshape((R, PMAX)), engine=tens)  # bf16, exact: h on 4 quadrants
        nisa.tensor_tensor(dst=hbd, data1=ph[:, 0:R].expand_dim(1).broadcast(1, 4),
                           data2=qm.expand_dim(2).broadcast(2, R), op=nl.multiply, engine=vec)
        pd = ps_d[s]
        for m in range(NM):
            nisa.nc_matmul(dst=pd[:, m * 4 * R:(m + 1) * 4 * R],
                           stationary=slot[:, SL_GU + m * PMAX:SL_GU + (m + 1) * PMAX].view(fp8),
                           moving=hbd.reshape((PMAX, 4 * R)), accumulate=False)
        nisa.tensor_tensor(dst=td, data1=pd.reshape((PMAX, NM, 4, R)),
                           data2=ds.reshape((PMAX, NM, 4)).expand_dim(3).broadcast(3, R), op=nl.multiply, engine=vec)
        nisa.tensor_tensor(dst=acc_y, data1=acc_y, data2=td, op=nl.add, engine=vec)
        if j + NB < NJ:
            load_item(j + NB)

    # acc_y[q, m, c, r] (output 1024 c + 128 m + q) as is: one contiguous run per partition (`moe_slice.sum_parts64`)
    nisa.dma_copy(dst=parts.ap(pattern=[[NM * 4 * R, PMAX], [1, NM * 4 * R]], offset=p * PMAX * NM * 4 * R),
                  src=acc_y)


def moe_slice64_tkg(x, tab, ids, aff):
    R, H = x.shape
    ES = tab.shape[0]
    NI = ids.shape[1]
    KB = H // PMAX
    kernel_assert(H == 4096 and 0 < R <= R_MAX, f"moe_slice64_tkg needs H 4096, 0 < R <= {R_MAX}: {R}, {H}")
    kernel_assert(tuple(tab.shape) == (ES, PMAX * ROWB) and tuple(aff.shape) == (R, NI),
                  f"moe_slice64_tkg: tab {tuple(tab.shape)} (rows of {PMAX * ROWB}), aff {tuple(aff.shape)}")
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    kernel_assert(NI % nprog == 0, f"moe_slice64_tkg needs NI % nprog == 0: {NI}")
    NJ = NI // nprog
    u8, f32, i32 = nl.uint8, nl.float32, nl.int32
    tb = tab if tab.dtype == u8 else tab.view(u8)  # raw bytes end to end: the scale bytes are not fp8 values
    parts = nl.ndarray((nprog, PMAX, 8 * 4 * R), dtype=f32, buffer=nl.shared_hbm)  # [p, q, (m, c, r)]
    id_sb = nl.ndarray((1, NJ), dtype=i32, buffer=nl.sbuf)
    nisa.dma_copy(dst=id_sb, src=ids.ap(pattern=[[NI, 1], [nprog, NJ]], offset=p))
    offs = []
    for j in range(NJ):
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=id_sb[0:1, j:j + 1])
        offs.append(ob)

    def first(load_item, NB):  # the ring's first loads before x and the routing weights (as stage 1b's kernel)
        for j in range(NB):
            load_item(j)
        xT = _x_transposed(x, R, KB)
        aff_sb = nl.ndarray((R, NJ), dtype=f32, buffer=nl.sbuf)  # row r on partition r, the program's items
        nisa.dma_copy(dst=aff_sb, src=aff.ap(pattern=[[NI, R], [nprog, NJ]], offset=p))
        return xT, aff_sb

    _core64(tb, offs, None, None, parts, R, KB, NJ, p, load_first=first)
    return parts


ROUTE_E = 288  # routed experts
ROUTE_SCALE = 2.5  # routed_scaling_factor
MARK = -(2.0 ** 127)  # nc_match_replace8's replacement (moe_route_nki.MARK)


def moe_route_slice64_tkg(x, gate_kp, bias, tab):
    """C1 plan 1 stage 2: the router fused into the packed k-64 kernel (R = 1 row). gate_kp [128, KB * E] bf16 (the
    router weight k-major per partition: gate_kp[k, kb * E + e] = gate[e, 128 kb + k]), bias [1, E] fp32, tab the packed
    table (rows 0..E-1 the experts' slices, row E the shared expert's, row E + 1 a pad row). Routing exactly as the
    engine's decode routing kernel (`moe_route_nki`): fp32 logits of bf16 matmuls (fp32 PSUM in kb order), sigmoid,
    choice = scores + bias, the exact top 8 (max8 + nc_match_replace8: the first occurrence of each, lower id on
    ties), weights = selected scores / (their sum + 1e-20) x 2.5 (reciprocal then multiply). Items: the 8 selected
    experts in ascending id order (each with its weight) after the shared slice (weight 1) and the pad row (weight 0):
    items [shared, pad, e_0 .. e_7], program p takes items p, p + 2, ...; its first item (the shared / pad row) is a
    static DMA issued before the routing. Output as `moe_slice64_tkg`."""
    R, H = x.shape
    KB = H // PMAX
    E = bias.shape[1]
    kernel_assert(R == 1 and H == 4096 and E == ROUTE_E and tuple(gate_kp.shape) == (PMAX, KB * E),
                  f"moe_route_slice64_tkg: R 1, H 4096, E {ROUTE_E}: {tuple(x.shape)} {tuple(gate_kp.shape)}")
    ES = tab.shape[0]
    kernel_assert(ES == E + 2 and tab.shape[1] == PMAX * ROWB, f"tab {tuple(tab.shape)}: rows E + 2")
    NI = 10
    nprog = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    NJ = NI // nprog
    u8, f32, i32, bf16 = nl.uint8, nl.float32, nl.int32, nl.bfloat16
    vec = nisa.engine.vector
    tb = tab if tab.dtype == u8 else tab.view(u8)
    parts = nl.ndarray((nprog, PMAX, 8 * 4 * R), dtype=f32, buffer=nl.shared_hbm)

    g_sb = nl.ndarray((PMAX, KB * E), dtype=bf16, buffer=nl.sbuf)
    NGP = 4
    gpc = KB // NGP * E
    for j in range(NGP):
        nisa.dma_copy(dst=g_sb[:, j * gpc:(j + 1) * gpc], src=gate_kp[:, j * gpc:(j + 1) * gpc],
                      dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.scalar if j % 2 else nisa.engine.sync)
    b_sb = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=b_sb, src=bias)
    xT = _x_transposed(x, R, KB)
    ps_l = nl.ndarray((1, E), dtype=f32, buffer=nl.psum)
    for kb in range(KB):
        nisa.nc_matmul(dst=ps_l, stationary=xT[:, kb, :], moving=g_sb[:, kb * E:(kb + 1) * E], accumulate=kb > 0)
    sc = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    nisa.activation(dst=sc, op=nl.sigmoid, data=ps_l)
    ch = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ch, data1=sc, data2=b_sb, op=nl.add, engine=vec)
    top8 = nl.ndarray((1, 8), dtype=f32, buffer=nl.sbuf)
    nisa.max8(dst=top8, src=ch)
    mk = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    nisa.nc_match_replace8(dst=mk, data=ch, vals=top8, imm=MARK)
    sel = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)  # the 8 selected experts (0 / 1)
    nisa.tensor_scalar(dst=sel, data=mk, op0=nl.equal, operand0=MARK, engine=vec)
    w8 = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    ssum = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=w8, data=mk, op0=nl.equal, operand0=MARK, op1=nl.multiply, operand1=sc,
                              reduce_op=nl.add, reduce_res=ssum)
    den = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=den, data=ssum, op0=nl.add, operand0=1e-20, engine=vec)
    nisa.reciprocal(dst=den, data=den)
    aff_e = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)  # each expert's routing weight (0 if not selected)
    nisa.tensor_scalar(dst=aff_e, data=w8, op0=nl.multiply, operand0=den, op1=nl.multiply, operand1=ROUTE_SCALE,
                       engine=vec)
    # rank of each selected expert among the selected (1..8): inclusive prefix count, exact small integers in fp32
    pos = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    zero = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    iota = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    nisa.iota(dst=iota, pattern=[[1, E]], offset=0, channel_multiplier=0)
    ones_e = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=ones_e, value=1.0)
    nisa.tensor_tensor_scan(dst=pos, data0=ones_e, data1=sel, initial=zero, op0=nl.multiply, op1=nl.add)
    ids_f = nl.ndarray((1, NI), dtype=f32, buffer=nl.sbuf)
    wts = nl.ndarray((1, NI), dtype=f32, buffer=nl.sbuf)
    tmp = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    idsel = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=idsel, data1=iota, data2=sel, op=nl.multiply, engine=vec)
    for k in range(8):  # item 2 + k: the k-th selected expert (ascending id) and its weight
        c = 2 + k
        nisa.scalar_tensor_tensor(dst=tmp, data=pos, op0=nl.equal, operand0=float(k + 1), op1=nl.multiply,
                                  operand1=idsel, reduce_op=nl.add, reduce_res=ids_f[0:1, c:c + 1])
        nisa.scalar_tensor_tensor(dst=tmp, data=pos, op0=nl.equal, operand0=float(k + 1), op1=nl.multiply,
                                  operand1=aff_e, reduce_op=nl.add, reduce_res=wts[0:1, c:c + 1])
    nisa.memset(dst=ids_f[0:1, 0:1], value=float(E))  # item 0: the shared slice (weight 1)
    nisa.memset(dst=ids_f[0:1, 1:2], value=float(E + 1))  # item 1: the pad row (weight 0)
    nisa.memset(dst=wts[0:1, 0:1], value=1.0)
    nisa.memset(dst=wts[0:1, 1:2], value=0.0)
    ids_i = nl.ndarray((1, NI), dtype=i32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ids_i, src=ids_f, engine=vec)  # exact small integers
    offs = []
    aff_sb = nl.ndarray((1, NJ), dtype=f32, buffer=nl.sbuf)
    for j in range(NJ):
        c = j * nprog + p
        nisa.tensor_copy(dst=aff_sb[0:1, j:j + 1], src=wts[0:1, c:c + 1], engine=vec)
        if j == 0:
            offs.append(("row", E + p))  # the shared (p 0) / pad (p 1) row: static
            continue
        ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ob, src=ids_i[0:1, c:c + 1])
        offs.append(ob)
    _core64(tb, offs, xT, aff_sb, parts, R, KB, NJ, p)
    return parts


# ---------------------------------------------------------------------------------------------------------------------
# C1 plan 10: a latency-ordered variant of `moe_route_slice64_tkg` (R 1), bitwise the same output. The default NKI ->
# NEFF flow keeps program order on every engine (NOTES.md, round 9), so the variant reorders the EMITTED instructions;
# every value is computed by the same instruction kinds in the same fp32 order. Mode letters (GLM_L64_MOE_LAT,
# `moe_slice.MOE_LAT`; "1" = LAT_DEFAULT):
#   e  item extraction by broadcast: q = pos x sel (the selected experts' ranks 1..8, else 0) as bf16 (exact small
#      integers) and aff_e (fp32) each broadcast to 8 partitions by a ones matmul (fp32 PSUM; one nonzero product per
#      output), onehot[k, e] = (q == k + 1) in one tensor_scalar against an iota column, ids [8] and weights [8] by one
#      multiply-reduce each, two fp32 transposes [8, 1] -> [1, 8] onto partition 0. Relies on the fp32 PE path being
#      exact for 1.0 x v (the bf16 path is, NOTES.md); the device bitwise arm decides.
#   s  the same for the ids (small integers: exact on any PE path), but the program's 4 routing weights computed on
#      partition 0 by today's multiply-reduce (4 instead of 16 [1, 288] scans per program): no fp32 PE assumption.
#   h  item 0 (the static shared / pad slice) hoisted under the router logits: its 16 gate|up matmuls before the 32
#      logit matmuls, its first transpose between the two halves of them, its VectorE chain (and silu) while they run,
#      its down matmuls right after them; its scale-multiply and add into acc_y stay before item 1's (same add order).
#   p / q  the routed items in lock-step groups of 2 / 4 (stage by stage, emitted interleaved), with per-item scratch
#      and PSUM sets (j % NS), so item j + 1's instructions sit next to item j's on every engine; acc_y += td in item
#      order.
#   a  the [1, 128] PSUM -> SBUF eviction of each item's transposed gate|up rows on ScalarE (tensor_copy).
#   b / c  (C1 plan 11; replace p / q) the routed items 1..4 as ONE batch of 4 (b) or two batches of 2 (c, both
#      batches' gate|up matmuls first): the same per-item matmuls, but the batch's gate|up outputs side by side in one
#      PSUM tile [128, (a, j, h)] and its down outputs in one [128, (a, m, c)]; one scale multiply (the batch's ring
#      slots by a slot-strided AP), one reduce, 2 half copies, one fp32 transpose -> rows [a, 128] (the items on
#      partitions 0..n-1), the SwiGLU chain once on [n, 32] with the routing weight as a per-partition column (an
#      exact fp32 transpose of aff_sb), one bf16 transpose, one block-diagonal multiply, one down scale multiply;
#      acc_y += td_a in item order. Every element sees the same fp32 op sequence as today: bitwise.
#   g  (C1 plan 12) router logits in the stationary-gate form: per 128-expert chunk c (widths 128, 128, 32) and kb, the
#      gate tile g[:, kb, chunk] stationary and x^T[:, kb] moving (1 column) -> PSUM [e, 1] fp32, one bank per chunk,
#      accumulated in kb order (the same 128 bf16 products per logit summed down the k partitions as today's
#      x^T-stationary form); a sigmoid per chunk, 3 exact fp32 transposes back to [1, 288] (PSUM); ch reads that PSUM
#      row, sc (for the weights) is a ScalarE copy of it. 96 one-column matmuls instead of 32 x 288 moving columns.
#   o  (C1 plan 12; needs s) ids first: sel -> scan -> the ids extraction -> the offset casts -> the routed slot DMAs,
#      THEN item 0's hoisted tail (silu .. down matmuls) and the routing weights (w8, den, reciprocal, aff_e, the
#      program's 4 weight multiply-reduces); the routing constants (zero, ones, iotas) made at kernel start on GpSimd.
#      Same instructions, same values: bitwise.
LAT_DEFAULT = "shabgo"
LAT_MODES = ("0", "1", "e", "s", "eh", "sh", "ehp", "shp", "ehpa", "shpa", "ehqa", "shqa", "ep", "sp", "epa", "spa",
             "shab", "shac", "shb", "ehab", "shabg", "shabo", "shabgo")


def lat_mode(mode: str) -> str:
    return LAT_DEFAULT if mode == "1" else mode


def _make_route_lat(mode: str):
    """`moe_route_slice64_tkg` reordered for latency (mode letters above); a distinct __name__ / __qualname__ per mode
    (lite's NKI cache key covers the entry's file, __qualname__, source and shapes, not the closure)."""
    mode = lat_mode(mode)
    EXT = "e" if "e" in mode else ("s" if "s" in mode else "")
    HOIST = "h" in mode
    G = 4 if "q" in mode else (2 if "p" in mode else 1)
    ACTC = "a" in mode
    GB = 4 if "b" in mode else (2 if "c" in mode else 0)  # plan 11: batch size of the routed items (0: per item)
    assert not (GB and G > 1), mode
    GSTAT = "g" in mode  # plan 12: stationary-gate router logits
    IDS1 = "o" in mode  # plan 12: ids first, the routing weights after the slot DMAs
    assert not IDS1 or EXT == "s", mode

    def kern(x, gate_kp, bias, tab):
        R, H = x.shape
        KB = H // PMAX
        E = bias.shape[1]
        kernel_assert(R == 1 and H == 4096 and E == ROUTE_E and tuple(gate_kp.shape) == (PMAX, KB * E),
                      f"moe_route_slice64_lat: R 1, H 4096, E {ROUTE_E}: {tuple(x.shape)} {tuple(gate_kp.shape)}")
        ES = tab.shape[0]
        kernel_assert(ES == E + 2 and tab.shape[1] == PMAX * ROWB, f"tab {tuple(tab.shape)}: rows E + 2")
        NI = 10
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        p = nl.program_id(0) if nl.program_ndim() else 0
        kernel_assert(nprog == 2, f"moe_route_slice64_lat runs on the LNC2 grid [2]: {nprog}")
        NJ = NI // nprog
        J = KB // 2
        NM = 8
        NB = min(NJ, RING64)
        NS = 1 if GB else max(2, G)  # scratch / PSUM sets (batched: item 0 only)
        u8, f32, i32, bf16, fp8 = nl.uint8, nl.float32, nl.int32, nl.bfloat16, nl.float8_e4m3
        vec, act, tens = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor
        hw = nisa.dge_mode.hwdge
        sp, aq = nisa.engine.sync, nisa.engine.scalar
        tb = tab if tab.dtype == u8 else tab.view(u8)
        parts = nl.ndarray((nprog, PMAX, NM * 4 * R), dtype=f32, buffer=nl.shared_hbm)

        # ---- static loads: the router weight, the bias, item 0's slice row (shared on p 0, pad on p 1)
        g_sb = nl.ndarray((PMAX, KB * E), dtype=bf16, buffer=nl.sbuf)
        NGP = 4
        gpc = KB // NGP * E
        for i in range(NGP):
            nisa.dma_copy(dst=g_sb[:, i * gpc:(i + 1) * gpc], src=gate_kp[:, i * gpc:(i + 1) * gpc],
                          dge_mode=hw, engine=aq if i % 2 else sp)
        b_sb = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.dma_copy(dst=b_sb, src=bias)
        ring = nl.ndarray((PMAX, NB, ROWB), dtype=u8, buffer=nl.sbuf)

        def load_item(j, off):
            if isinstance(off, tuple):
                nisa.dma_copy(dst=ring[:, j % NB, :], src=tb.ap(pattern=[[ROWB, PMAX], [1, ROWB]],
                                                                offset=off[1] * PMAX * ROWB),
                              dge_mode=hw, engine=sp if j % 2 == 0 else aq)
                return
            nisa.dma_copy(dst=ring[:, j % NB, :], src=tb.ap(pattern=[[ROWB, PMAX], [1, ROWB]], offset=0,
                                                            scalar_offset=off, indirect_dim=0),
                          dge_mode=hw, engine=sp if j % 2 == 0 else aq)

        load_item(0, ("row", E + p))
        xT = _x_transposed(x, R, KB)
        xT2 = xT.reshape((PMAX, J, 2 * R))

        # ---- constants and the item machinery (as `_core64`)
        ones = nl.ndarray((PMAX, 4), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        qm = nl.ndarray((PMAX, 4), dtype=bf16, buffer=nl.sbuf)
        nisa.affine_select(dst=qm, pattern=[[-SL_IS, 4]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0,
                           cmp_op=nl.greater_equal, offset=0)
        qm2 = nl.ndarray((PMAX, 4), dtype=bf16, buffer=nl.sbuf)
        nisa.affine_select(dst=qm2, pattern=[[-SL_IS, 4]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0,
                           cmp_op=nl.greater_equal, offset=-SL_IS)
        nisa.tensor_tensor(dst=qm, data1=qm, data2=qm2, op=nl.subtract, engine=vec)
        acc_y = nl.ndarray((PMAX, NM, 4, R), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=acc_y, value=0.0, engine=nisa.engine.gpsimd)
        w01 = nl.ndarray((1, 2), dtype=f32, buffer=nl.sbuf)  # item 0's weight: 1 (shared, p 0) / 0 (pad, p 1)
        nisa.memset(dst=w01[0:1, 0:1], value=1.0)
        nisa.memset(dst=w01[0:1, 1:2], value=0.0)
        aff_sb = nl.ndarray((1, NJ), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=aff_sb[0:1, 0:1], src=w01[0:1, p:p + 1], engine=vec)
        gps = nisa.engine.gpsimd
        zero = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
        ones_e = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        one8 = nl.ndarray((1, 8), dtype=bf16, buffer=nl.sbuf)
        kcol = nl.ndarray((8, 1), dtype=f32, buffer=nl.sbuf)  # k + 1 on partition k
        io8 = nl.ndarray((8, E), dtype=f32, buffer=nl.sbuf)
        kv = nl.ndarray((1, 8), dtype=f32, buffer=nl.sbuf)  # k + 1

        def consts_route(eng):
            nisa.memset(dst=zero, value=0.0, engine=eng)
            nisa.memset(dst=ones_e, value=1.0, engine=eng)

        def consts_ext(eng):
            nisa.memset(dst=one8, value=1.0, engine=eng)
            nisa.iota(dst=kcol, pattern=[[0, 1]], offset=1, channel_multiplier=1)
            nisa.iota(dst=io8, pattern=[[1, E]], offset=0, channel_multiplier=0)

        def consts_kv():
            nisa.iota(dst=kv, pattern=[[1, 8]], offset=1, channel_multiplier=0)

        if IDS1:  # plan 12 o: the routing constants off the critical path
            consts_route(gps)
            consts_ext(gps)
            consts_kv()

        ps_gu = [nl.ndarray((PMAX, J * 2 * R), dtype=f32, buffer=nl.psum) for _ in range(NS)]
        ps_tr = [nl.ndarray((R, PMAX), dtype=f32, buffer=nl.psum) for _ in range(NS)]
        ps_h = [nl.ndarray((PMAX, R + R % 2), dtype=bf16, buffer=nl.psum) for _ in range(NS)]
        ps_d = [nl.ndarray((PMAX, NM * 4 * R), dtype=f32, buffer=nl.psum) for _ in range(NS)]
        tgu = [nl.ndarray((PMAX, J, 2 * R), dtype=f32, buffer=nl.sbuf) for _ in range(NS)]
        red = [nl.ndarray((PMAX, 2 * R), dtype=f32, buffer=nl.sbuf) for _ in range(NS)]
        acc2 = [nl.ndarray((PMAX, R), dtype=f32, buffer=nl.sbuf) for _ in range(NS)]
        rows = [nl.ndarray((R, PMAX), dtype=f32, buffer=nl.sbuf) for _ in range(NS)]
        gg = [nl.ndarray((R, SL_IS), dtype=f32, buffer=nl.sbuf) for _ in range(NS)]
        uu = [nl.ndarray((R, SL_IS), dtype=f32, buffer=nl.sbuf) for _ in range(NS)]
        h4 = [nl.ndarray((R, 4, SL_IS), dtype=bf16, buffer=nl.sbuf) for _ in range(NS)]
        hbd = [nl.ndarray((PMAX, 4, R), dtype=bf16, buffer=nl.sbuf) for _ in range(NS)]
        td = [nl.ndarray((PMAX, NM, 4, R), dtype=f32, buffer=nl.sbuf) for _ in range(NS)]

        def slot(j):
            return ring[:, j % NB, :]

        def st_gu(j):
            s, sl = j % NS, slot(j)
            for jj in range(J):
                nisa.nc_matmul(dst=ps_gu[s][:, jj * 2 * R:(jj + 1) * 2 * R],
                               stationary=sl[:, jj * PMAX:(jj + 1) * PMAX].view(fp8), moving=xT2[:, jj, :],
                               accumulate=False)

        def st_a(j):
            s, sl = j % NS, slot(j)
            gs = sl[:, SL_GU + SL_DN:SL_GU + SL_DN + 4 * SL_GS].view(f32)
            nisa.tensor_tensor(dst=tgu[s], data1=ps_gu[s].reshape((PMAX, J, 2 * R)),
                               data2=gs.expand_dim(2).broadcast(2, 2 * R), op=nl.multiply, engine=vec)
            nisa.tensor_reduce(dst=red[s], op=nl.add, data=tgu[s].permute((0, 2, 1)), axis=2)
            nisa.tensor_copy(dst=acc2[s][0:64, :], src=red[s][0:64, 0:R], engine=vec)
            nisa.tensor_copy(dst=acc2[s][64:PMAX, :], src=red[s][64:PMAX, R:2 * R], engine=vec)

        def st_t1(j):
            s = j % NS
            nisa.nc_transpose(dst=ps_tr[s], data=acc2[s], engine=tens)

        def st_b(j):
            s = j % NS
            nisa.tensor_copy(dst=rows[s], src=ps_tr[s], engine=act if ACTC else vec)
            r = rows[s]
            nisa.tensor_tensor(dst=gg[s], data1=r[:, 0:32], data2=r[:, 64:96], op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=uu[s], data1=r[:, 32:64], data2=r[:, 96:128], op=nl.add, engine=vec)
            nisa.tensor_scalar(dst=gg[s], data=gg[s], op0=nl.minimum, operand0=LIMIT, engine=vec)
            nisa.tensor_scalar(dst=uu[s], data=uu[s], op0=nl.maximum, operand0=-LIMIT, op1=nl.minimum,
                               operand1=LIMIT, engine=vec)
            nisa.activation(dst=gg[s], op=nl.silu, data=gg[s])
            nisa.tensor_tensor(dst=gg[s], data1=gg[s], data2=uu[s], op=nl.multiply, engine=vec)
            nisa.tensor_scalar(dst=h4[s], data=gg[s].expand_dim(1).broadcast(1, 4), op0=nl.multiply,
                               operand0=aff_sb[:, j:j + 1], engine=vec)

        def st_t2(j):
            s = j % NS
            nisa.nc_transpose(dst=ps_h[s][:, 0:R], data=h4[s].reshape((R, PMAX)), engine=tens)

        def st_c(j):
            s = j % NS
            nisa.tensor_tensor(dst=hbd[s], data1=ps_h[s][:, 0:R].expand_dim(1).broadcast(1, 4),
                               data2=qm.expand_dim(2).broadcast(2, R), op=nl.multiply, engine=vec)

        def st_dn(j):
            s, sl = j % NS, slot(j)
            for m in range(NM):
                nisa.nc_matmul(dst=ps_d[s][:, m * 4 * R:(m + 1) * 4 * R],
                               stationary=sl[:, SL_GU + m * PMAX:SL_GU + (m + 1) * PMAX].view(fp8),
                               moving=hbd[s].reshape((PMAX, 4 * R)), accumulate=False)

        def st_d(j):
            s, sl = j % NS, slot(j)
            ds = sl[:, SL_GU + SL_DN + 4 * SL_GS:ROWB].view(f32)
            nisa.tensor_tensor(dst=td[s], data1=ps_d[s].reshape((PMAX, NM, 4, R)),
                               data2=ds.reshape((PMAX, NM, 4)).expand_dim(3).broadcast(3, R), op=nl.multiply,
                               engine=vec)
            nisa.tensor_tensor(dst=acc_y, data1=acc_y, data2=td[s], op=nl.add, engine=vec)

        stages = (st_gu, st_a, st_t1, st_b, st_t2, st_c, st_dn, st_d)

        def routed_batched(items):
            """C1 plan 11 (b / c): the routed items in batches of GB (R 1), then the output DMA. Item 0 (hoisted or
            not) first, as the per-item path."""
            kernel_assert(R == 1 and NB == NJ and len(items) % GB == 0, "batched items: R 1, every item in the ring")
            if not HOIST:
                for st in stages:
                    st(0)
            else:
                st_d(0)
            groups = [items[i:i + GB] for i in range(0, len(items), GB)]
            NG = len(groups)
            ps_gub = [nl.ndarray((PMAX, GB * J * 2), dtype=f32, buffer=nl.psum) for _ in range(NG)]
            ps_trb = [nl.ndarray((GB, PMAX), dtype=f32, buffer=nl.psum) for _ in range(NG)]
            ps_hb = [nl.ndarray((PMAX, GB), dtype=bf16, buffer=nl.psum) for _ in range(NG)]
            ps_db = [nl.ndarray((PMAX, GB * NM * 4), dtype=f32, buffer=nl.psum) for _ in range(NG)]
            ps_af = [nl.ndarray((GB, 1), dtype=f32, buffer=nl.psum) for _ in range(NG)]
            tgub = [nl.ndarray((PMAX, GB, J, 2), dtype=f32, buffer=nl.sbuf) for _ in range(NG)]
            redb = [nl.ndarray((PMAX, GB, 2), dtype=f32, buffer=nl.sbuf) for _ in range(NG)]
            acc2b = [nl.ndarray((PMAX, GB), dtype=f32, buffer=nl.sbuf) for _ in range(NG)]
            rowsb = [nl.ndarray((GB, PMAX), dtype=f32, buffer=nl.sbuf) for _ in range(NG)]
            ggb = [nl.ndarray((GB, SL_IS), dtype=f32, buffer=nl.sbuf) for _ in range(NG)]
            uub = [nl.ndarray((GB, SL_IS), dtype=f32, buffer=nl.sbuf) for _ in range(NG)]
            h4b = [nl.ndarray((GB, 4, SL_IS), dtype=bf16, buffer=nl.sbuf) for _ in range(NG)]
            hbdb = [nl.ndarray((PMAX, GB, 4), dtype=bf16, buffer=nl.sbuf) for _ in range(NG)]
            tdb = [nl.ndarray((PMAX, GB, NM * 4), dtype=f32, buffer=nl.sbuf) for _ in range(NG)]
            affc = [nl.ndarray((GB, 1), dtype=f32, buffer=nl.sbuf) for _ in range(NG)]

            def b0(g):
                return groups[g][0] % NB

            # the batch's routing weights as a per-partition column (exact fp32 transposes; ready before the slots)
            for g, grp in enumerate(groups):
                nisa.nc_transpose(dst=ps_af[g], data=aff_sb[0:1, grp[0]:grp[0] + GB], engine=tens)
                nisa.tensor_copy(dst=affc[g], src=ps_af[g], engine=act)

            def bt_gu(g):
                for a, j in enumerate(groups[g]):
                    sl = slot(j)
                    for jj in range(J):
                        c0 = (a * J + jj) * 2
                        nisa.nc_matmul(dst=ps_gub[g][:, c0:c0 + 2], stationary=sl[:, jj * PMAX:(jj + 1) * PMAX].view(fp8),
                                       moving=xT2[:, jj, :], accumulate=False)

            def bt_chain(g):
                b = b0(g)
                gs = ring[:, b:b + GB, SL_GU + SL_DN:SL_GU + SL_DN + 4 * SL_GS].view(f32)  # [128, a, 16]
                nisa.tensor_tensor(dst=tgub[g], data1=ps_gub[g].reshape((PMAX, GB, J, 2)),
                                   data2=gs.expand_dim(3).broadcast(3, 2), op=nl.multiply, engine=vec)
                nisa.tensor_reduce(dst=redb[g], op=nl.add, data=tgub[g].permute((0, 1, 3, 2)), axis=3)
                nisa.tensor_copy(dst=acc2b[g][0:64, :], src=redb[g][0:64, :, 0], engine=vec)
                nisa.tensor_copy(dst=acc2b[g][64:PMAX, :], src=redb[g][64:PMAX, :, 1], engine=vec)
                nisa.nc_transpose(dst=ps_trb[g], data=acc2b[g], engine=tens)
                nisa.tensor_copy(dst=rowsb[g], src=ps_trb[g], engine=act if ACTC else vec)
                r, gg_, uu_ = rowsb[g], ggb[g], uub[g]
                nisa.tensor_tensor(dst=gg_, data1=r[:, 0:32], data2=r[:, 64:96], op=nl.add, engine=vec)
                nisa.tensor_tensor(dst=uu_, data1=r[:, 32:64], data2=r[:, 96:128], op=nl.add, engine=vec)
                nisa.tensor_scalar(dst=gg_, data=gg_, op0=nl.minimum, operand0=LIMIT, engine=vec)
                nisa.tensor_scalar(dst=uu_, data=uu_, op0=nl.maximum, operand0=-LIMIT, op1=nl.minimum,
                                   operand1=LIMIT, engine=vec)
                nisa.activation(dst=gg_, op=nl.silu, data=gg_)
                nisa.tensor_tensor(dst=gg_, data1=gg_, data2=uu_, op=nl.multiply, engine=vec)
                nisa.tensor_scalar(dst=h4b[g], data=gg_.expand_dim(1).broadcast(1, 4), op0=nl.multiply,
                                   operand0=affc[g], engine=vec)
                nisa.nc_transpose(dst=ps_hb[g], data=h4b[g].reshape((GB, PMAX)), engine=tens)
                nisa.tensor_tensor(dst=hbdb[g], data1=ps_hb[g].expand_dim(2).broadcast(2, 4),
                                   data2=qm.expand_dim(1).broadcast(1, GB), op=nl.multiply, engine=vec)
                for a, j in enumerate(groups[g]):
                    sl = slot(j)
                    for m in range(NM):
                        c0 = (a * NM + m) * 4
                        nisa.nc_matmul(dst=ps_db[g][:, c0:c0 + 4],
                                       stationary=sl[:, SL_GU + m * PMAX:SL_GU + (m + 1) * PMAX].view(fp8),
                                       moving=hbdb[g][:, a, :], accumulate=False)
                ds = ring[:, b:b + GB, SL_GU + SL_DN + 4 * SL_GS:ROWB].view(f32)  # [128, a, (m, c)]
                nisa.tensor_tensor(dst=tdb[g], data1=ps_db[g].reshape((PMAX, GB, NM * 4)), data2=ds,
                                   op=nl.multiply, engine=vec)
                for a in range(GB):
                    nisa.tensor_tensor(dst=acc_y, data1=acc_y, data2=tdb[g][:, a, :].reshape((PMAX, NM, 4, R)),
                                       op=nl.add, engine=vec)

            for g in range(NG):  # every batch's gate|up matmuls first (2 + 2: the second's slots land meanwhile)
                bt_gu(g)
            for g in range(NG):
                bt_chain(g)
            nisa.dma_copy(dst=parts.ap(pattern=[[NM * 4 * R, PMAX], [1, NM * 4 * R]],
                                       offset=p * PMAX * NM * 4 * R), src=acc_y)

        # ---- router logits (fp32 PSUM in kb order), item 0 hoisted around them
        sc = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        if HOIST:
            st_gu(0)
        if GSTAT:  # plan 12 g: gate tiles stationary, x^T moving; logits on the expert partitions [e, chunk]
            CW = [min(PMAX, E - PMAX * c) for c in range((E + PMAX - 1) // PMAX)]
            NC = len(CW)
            # one PSUM bank per chunk: in BIRSim, starting chunk c + 1's accumulation group (accumulate=False) in the
            # same tile clobbered partitions 0..w-1 of the chunks before it; separate tiles are bitwise
            ps_lT = [nl.ndarray((PMAX, 512), dtype=f32, buffer=nl.psum) for _ in range(NC)]
            scT = nl.ndarray((PMAX, NC), dtype=f32, buffer=nl.sbuf)
            for c, w in enumerate(CW):
                if HOIST and c == 1:
                    st_a(0)
                    st_t1(0)
                for kb in range(KB):
                    e0 = kb * E + PMAX * c
                    nisa.nc_matmul(dst=ps_lT[c][0:w, 0:1], stationary=g_sb[:, e0:e0 + w], moving=xT[:, kb, :],
                                   accumulate=kb > 0)
                if HOIST and not IDS1 and c == NC - 1:
                    st_b(0)
                # chunk c's sigmoid runs while chunk c + 1's matmuls do
                nisa.activation(dst=scT[0:w, c:c + 1], op=nl.sigmoid, data=ps_lT[c][0:w, 0:1])
            pt_sc = nl.ndarray((1, E), dtype=f32, buffer=nl.psum)  # the scores back on partition 0 (exact)
            for c, w in enumerate(CW):
                nisa.nc_transpose(dst=pt_sc[0:1, PMAX * c:PMAX * c + w], data=scT[0:w, c:c + 1], engine=tens)
            sc_row = pt_sc
        else:
            ps_l = nl.ndarray((1, E), dtype=f32, buffer=nl.psum)
            for kb in range(KB):
                if HOIST and kb == KB // 2:
                    st_a(0)
                    st_t1(0)
                nisa.nc_matmul(dst=ps_l, stationary=xT[:, kb, :], moving=g_sb[:, kb * E:(kb + 1) * E],
                               accumulate=kb > 0)
            if HOIST and not IDS1:
                st_b(0)  # its silu before the sigmoid on ScalarE: ready while the logits run
            nisa.activation(dst=sc, op=nl.sigmoid, data=ps_l)
            sc_row = sc

        def item0_tail():
            if IDS1:
                st_b(0)
            st_t2(0)
            st_c(0)
            st_dn(0)

        if HOIST and not IDS1:
            item0_tail()

        # ---- routing (the instructions of `moe_route_slice64_tkg`)
        ch = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ch, data1=sc_row, data2=b_sb, op=nl.add, engine=vec)
        if GSTAT and not IDS1:
            nisa.tensor_copy(dst=sc, src=pt_sc, engine=act)
        top8 = nl.ndarray((1, 8), dtype=f32, buffer=nl.sbuf)
        nisa.max8(dst=top8, src=ch)
        mk = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.nc_match_replace8(dst=mk, data=ch, vals=top8, imm=MARK)
        sel = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sel, data=mk, op0=nl.equal, operand0=MARK, engine=vec)
        aff_e = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)

        def weights():
            w8 = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
            ssum = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=w8, data=mk, op0=nl.equal, operand0=MARK, op1=nl.multiply, operand1=sc,
                                      reduce_op=nl.add, reduce_res=ssum)
            den = nl.ndarray((1, 1), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=den, data=ssum, op0=nl.add, operand0=1e-20, engine=vec)
            nisa.reciprocal(dst=den, data=den)
            nisa.tensor_scalar(dst=aff_e, data=w8, op0=nl.multiply, operand0=den, op1=nl.multiply,
                               operand1=ROUTE_SCALE, engine=vec)

        if not IDS1:
            weights()
        pos = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
        if not IDS1:
            consts_route(nisa.engine.unknown)
        nisa.tensor_tensor_scan(dst=pos, data0=ones_e, data1=sel, initial=zero, op0=nl.multiply, op1=nl.add)

        # ---- items 2 + k (k = 0..7: the selected experts in ascending id order) -> this program's offsets / weights
        offs = [None] * NJ
        if EXT:
            q_bf = nl.ndarray((1, E), dtype=bf16, buffer=nl.sbuf)  # rank 1..8 of a selected expert, else 0 (exact)
            nisa.tensor_tensor(dst=q_bf, data1=pos, data2=sel, op=nl.multiply, engine=vec)
            if not IDS1:
                consts_ext(nisa.engine.unknown)
            pq = nl.ndarray((8, E), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=pq, stationary=one8, moving=q_bf, accumulate=False)  # q on 8 partitions
            oh = nl.ndarray((8, E), dtype=f32, buffer=nl.sbuf)  # onehot[k, e] = (q[e] == k + 1)
            nisa.tensor_scalar(dst=oh, data=pq, op0=nl.equal, operand0=kcol, engine=vec)
            t8 = nl.ndarray((8, E), dtype=f32, buffer=nl.sbuf)
            iw = nl.ndarray((8, 2), dtype=f32, buffer=nl.sbuf)  # [k, (id, weight)]
            nisa.scalar_tensor_tensor(dst=t8, data=oh, op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                      operand1=io8, reduce_op=nl.add, reduce_res=iw[:, 0:1])
            if EXT == "e":
                one8f = nl.ndarray((1, 8), dtype=f32, buffer=nl.sbuf)
                nisa.memset(dst=one8f, value=1.0)
                pa = nl.ndarray((8, E), dtype=f32, buffer=nl.psum)
                nisa.nc_matmul(dst=pa, stationary=one8f, moving=aff_e, accumulate=False)  # aff_e on 8 partitions
                nisa.scalar_tensor_tensor(dst=t8, data=pa, op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                          operand1=oh, reduce_op=nl.add, reduce_res=iw[:, 1:2])
            pt8 = nl.ndarray((1, 16), dtype=f32, buffer=nl.psum)  # [ids k | weights k] on partition 0
            nisa.nc_transpose(dst=pt8[0:1, 0:8], data=iw[0:8, 0:1], engine=tens)
            if EXT == "e":
                nisa.nc_transpose(dst=pt8[0:1, 8:16], data=iw[0:8, 1:2], engine=tens)
            for j in range(1, NJ):
                k = 2 * (j - 1) + p
                ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ob, src=pt8[0:1, k:k + 1], engine=vec)  # exact small integers
                offs[j] = ob
            for j in range(1, NB):
                load_item(j, offs[j])
            if IDS1:  # plan 12 o: item 0's tail and the routing weights behind the slot DMAs
                if GSTAT:
                    nisa.tensor_copy(dst=sc, src=pt_sc, engine=act)
                if HOIST:
                    item0_tail()
                weights()
            if EXT == "e":
                for j in range(1, NJ):
                    k = 2 * (j - 1) + p
                    nisa.tensor_copy(dst=aff_sb[0:1, j:j + 1], src=pt8[0:1, 8 + k:9 + k], engine=vec)
            else:  # today's multiply-reduce on partition 0, for this program's 4 items only
                if not IDS1:
                    consts_kv()
                tmp = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
                for j in range(1, NJ):
                    k = 2 * (j - 1) + p
                    nisa.scalar_tensor_tensor(dst=tmp, data=pos, op0=nl.equal, operand0=kv[0:1, k:k + 1],
                                              op1=nl.multiply, operand1=aff_e, reduce_op=nl.add,
                                              reduce_res=aff_sb[0:1, j:j + 1])
        else:  # today's extraction
            iota = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
            nisa.iota(dst=iota, pattern=[[1, E]], offset=0, channel_multiplier=0)
            ids_f = nl.ndarray((1, NI), dtype=f32, buffer=nl.sbuf)
            wts = nl.ndarray((1, NI), dtype=f32, buffer=nl.sbuf)
            tmp = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
            idsel = nl.ndarray((1, E), dtype=f32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=idsel, data1=iota, data2=sel, op=nl.multiply, engine=vec)
            for k in range(8):
                c = 2 + k
                nisa.scalar_tensor_tensor(dst=tmp, data=pos, op0=nl.equal, operand0=float(k + 1), op1=nl.multiply,
                                          operand1=idsel, reduce_op=nl.add, reduce_res=ids_f[0:1, c:c + 1])
                nisa.scalar_tensor_tensor(dst=tmp, data=pos, op0=nl.equal, operand0=float(k + 1), op1=nl.multiply,
                                          operand1=aff_e, reduce_op=nl.add, reduce_res=wts[0:1, c:c + 1])
            nisa.memset(dst=ids_f[0:1, 0:2], value=float(E))  # (items 0 / 1 are static here; never read)
            ids_i = nl.ndarray((1, NI), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ids_i, src=ids_f, engine=vec)
            for j in range(1, NJ):
                c = j * nprog + p
                nisa.tensor_copy(dst=aff_sb[0:1, j:j + 1], src=wts[0:1, c:c + 1], engine=vec)
                ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ob, src=ids_i[0:1, c:c + 1])
                offs[j] = ob
            for j in range(1, NB):
                load_item(j, offs[j])

        # ---- the items: item 0's tail (hoisted) or all of it, then the routed items in lock-step groups of G
        todo = list(range(1, NJ)) if HOIST else list(range(NJ))
        if GB:
            routed_batched(list(range(1, NJ)))
            return parts
        if HOIST:
            st_d(0)
        for g0 in range(0, len(todo), G):
            grp = todo[g0:g0 + G]
            for st in stages:
                for j in grp:
                    st(j)
            for j in grp:
                if j + NB < NJ:
                    load_item(j + NB, offs[j + NB])
        nisa.dma_copy(dst=parts.ap(pattern=[[NM * 4 * R, PMAX], [1, NM * 4 * R]], offset=p * PMAX * NM * 4 * R),
                      src=acc_y)
        return parts

    return _name(kern, f"moe_route_slice64_lat_{mode}_tkg")


def _name(f, name: str):
    f.__name__ = f.__qualname__ = name
    return f


# ---------------------------------------------------------------------------------------------------------------------
# Plan 4 of glm-8k1k-c1-mtp: the fused router + packed k-64 slice kernel for R > 1 rows (the MTP verify's 4 rows: R 2..8)
# in ONE launch, replacing the torch router (fp32 logits of the bf16 gate cast in-graph, sigmoid, top-8, gather) + the
# (row, expert) item glue + the generic packed kernel `moe_slice64_tkg` (34 items, one VectorE chain per item).
# Every row is computed exactly as the R-1 latency kernel (`_make_route_lat("shabgo")`) computes its one row:
#   router   the stationary-gate logits (g) with the R rows as R moving columns (each logit the same 128-partition fp32
#            PSUM sums in kb order), the sigmoid per chunk, exact fp32 transposes to [R, 288]: row r on partition r; the
#            routing (bias add, max8, match_replace8, the selection, the weights, the rank scan) per partition.
#   items    program p: item 0 = the static shared (p 0, weight 1) / pad (p 1, weight 0) slice computed for all R rows
#            (moving x^T [128, 2R]), then for every row r its selected experts k = p, p + 2, p + 4, p + 6 (ascending id
#            order, as the R-1 kernel's items 2 + k on program k % 2) as routed items a = 4 r + k // 2 whose gate|up
#            matmuls take row r's 2 x^T columns only (moving [128, 2]: the R-1 kernel's moving) and whose routing weight
#            is row r's; the routed items' chain batched (C1 plan 11 "b") in batches of GB items on partitions 0..GB-1.
#   output   acc_y [q, m, c, r] += item 0's td (all rows), then per row its 4 routed items' td in k order: per row the
#            R-1 kernel's accumulation sequence; the parts [2, 128, 32 R] as `moe_slice64_tkg` (`moe_slice.sum_parts64`).
# No op mixes rows (row r's values never meet row r' != r's), so a row's output does not depend on its mates or its
# position, and (the PE computing each moving column's dot products independently) equals the R-1 kernel's output for
# that row bit for bit (tests/test_moe_route_rows.py; the device self-test l64_moe_rows checks it at startup).
# The ids extraction (s) on 8R partitions: q = (rank + 8 r) x sel as bf16 (exact small integers), broadcast row r -> its
# 8 partitions 8 r .. 8 r + 7 by a block-diagonal ones matmul (one nonzero product per output), onehot = (q == p + 1);
# the ids by one multiply-reduce, one fp32 transpose to partition 0; the weights by the R-1 kernel's per-k multiply-
# reduce on the R row partitions, moved to the item partitions by a masked fp32 transpose + a sum with zeros (exact).
ROWS_MAX = 8


def _make_route_rows(GB: int = 8):
    """The R > 1 fused kernel with routed batches of GB items (a distinct __qualname__ per GB)."""

    def kern(x, gate_kp, bias, tab):
        R, H = x.shape
        KB = H // PMAX
        E = bias.shape[1]
        kernel_assert(1 < R <= ROWS_MAX and H == 4096 and E == ROUTE_E and tuple(gate_kp.shape) == (PMAX, KB * E),
                      f"moe_route_slice64_rows: 1 < R <= {ROWS_MAX}, H 4096, E {ROUTE_E}: {tuple(x.shape)} "
                      f"{tuple(gate_kp.shape)}")
        ES = tab.shape[0]
        kernel_assert(ES == E + 2 and tab.shape[1] == PMAX * ROWB, f"tab {tuple(tab.shape)}: rows E + 2")
        nprog = nl.num_programs(0) if nl.program_ndim() else 1
        p = nl.program_id(0) if nl.program_ndim() else 0
        kernel_assert(nprog == 2, f"moe_route_slice64_rows runs on the LNC2 grid [2]: {nprog}")
        NA = 4 * R  # routed items per program
        kernel_assert(NA % GB == 0 and GB % 4 == 0 and GB <= 16,
                      f"moe_route_slice64_rows: GB {GB} (a multiple of 4, <= 16) must divide 4R = {NA}")
        NJ = NA + 1
        J = KB // 2
        NM = 8
        NB = NJ  # every item has its own ring slot
        u8, f32, i32, bf16, fp8 = nl.uint8, nl.float32, nl.int32, nl.bfloat16, nl.float8_e4m3
        vec, act, tens, gps = nisa.engine.vector, nisa.engine.scalar, nisa.engine.tensor, nisa.engine.gpsimd
        hw = nisa.dge_mode.hwdge
        sp, aq = nisa.engine.sync, nisa.engine.scalar
        tb = tab if tab.dtype == u8 else tab.view(u8)
        parts = nl.ndarray((nprog, PMAX, NM * 4 * R), dtype=f32, buffer=nl.shared_hbm)

        # ---- static loads: the router weight, the bias on the R row partitions, item 0's slice row
        g_sb = nl.ndarray((PMAX, KB * E), dtype=bf16, buffer=nl.sbuf)
        NGP = 4
        gpc = KB // NGP * E
        for i in range(NGP):
            nisa.dma_copy(dst=g_sb[:, i * gpc:(i + 1) * gpc], src=gate_kp[:, i * gpc:(i + 1) * gpc],
                          dge_mode=hw, engine=aq if i % 2 else sp)
        ring = nl.ndarray((PMAX, NB, ROWB), dtype=u8, buffer=nl.sbuf)

        def load_item(j, off):
            if isinstance(off, tuple):
                nisa.dma_copy(dst=ring[:, j, :], src=tb.ap(pattern=[[ROWB, PMAX], [1, ROWB]],
                                                           offset=off[1] * PMAX * ROWB),
                              dge_mode=hw, engine=sp if j % 2 == 0 else aq)
                return
            nisa.dma_copy(dst=ring[:, j, :], src=tb.ap(pattern=[[ROWB, PMAX], [1, ROWB]], offset=0,
                                                       scalar_offset=off, indirect_dim=0),
                          dge_mode=hw, engine=sp if j % 2 == 0 else aq)

        load_item(0, ("row", E + p))
        b_sb = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
        for r in range(R):
            nisa.dma_copy(dst=b_sb[r:r + 1, :], src=bias)
        xT = _x_transposed(x, R, KB)  # [k, kb, r]
        xT2 = xT.reshape((PMAX, J, 2 * R))  # [k, jj, (h, r)]: item 0's moving (all rows)
        xTr = nl.ndarray((PMAX, R, J, 2), dtype=bf16, buffer=nl.sbuf)  # row r's columns (h = 0, 1) side by side
        nisa.tensor_copy(dst=xTr, src=xT.reshape((PMAX, J, 2, R)).permute((0, 3, 1, 2)), engine=vec)

        # ---- constants (GpSimd, off the critical path)
        ones = nl.ndarray((PMAX, 4), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0, engine=gps)
        qm = nl.ndarray((PMAX, 4), dtype=bf16, buffer=nl.sbuf)
        nisa.affine_select(dst=qm, pattern=[[-SL_IS, 4]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0,
                           cmp_op=nl.greater_equal, offset=0)
        qm2 = nl.ndarray((PMAX, 4), dtype=bf16, buffer=nl.sbuf)
        nisa.affine_select(dst=qm2, pattern=[[-SL_IS, 4]], channel_multiplier=1, on_true_tile=ones, on_false_value=0.0,
                           cmp_op=nl.greater_equal, offset=-SL_IS)
        nisa.tensor_tensor(dst=qm, data1=qm, data2=qm2, op=nl.subtract, engine=vec)
        acc_y = nl.ndarray((PMAX, NM, 4, R), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=acc_y, value=0.0, engine=gps)
        w01 = nl.ndarray((R, 2), dtype=f32, buffer=nl.sbuf)  # item 0's weight on every row: 1 (p 0) / 0 (p 1)
        nisa.memset(dst=w01[:, 0:1], value=1.0, engine=gps)
        nisa.memset(dst=w01[:, 1:2], value=0.0, engine=gps)
        aff0 = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=aff0, src=w01[:, p:p + 1], engine=vec)
        zero = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=zero, value=0.0, engine=gps)
        ones_e = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=ones_e, value=1.0, engine=gps)
        R8 = 8 * R
        kcol = nl.ndarray((R8, 1), dtype=f32, buffer=nl.sbuf)  # p + 1 on partition p
        nisa.iota(dst=kcol, pattern=[[0, 1]], offset=1, channel_multiplier=1)
        ioE = nl.ndarray((R8, E), dtype=f32, buffer=nl.sbuf)
        nisa.iota(dst=ioE, pattern=[[1, E]], offset=0, channel_multiplier=0)
        roff = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)  # 8 r on partition r
        nisa.iota(dst=roff, pattern=[[0, 1]], offset=0, channel_multiplier=8)
        kv = nl.ndarray((R, 8), dtype=f32, buffer=nl.sbuf)  # k + 1
        nisa.iota(dst=kv, pattern=[[1, 8]], offset=1, channel_multiplier=0)
        onesR = nl.ndarray((R, R8), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=onesR, value=1.0, engine=gps)
        blk = nl.ndarray((R, R8), dtype=bf16, buffer=nl.sbuf)  # blk[r, j] = (j // 8 == r)
        blk2 = nl.ndarray((R, R8), dtype=bf16, buffer=nl.sbuf)
        nisa.affine_select(dst=blk, pattern=[[1, R8]], channel_multiplier=-8, on_true_tile=onesR, on_false_value=0.0,
                           cmp_op=nl.greater_equal, offset=0)
        nisa.affine_select(dst=blk2, pattern=[[1, R8]], channel_multiplier=-8, on_true_tile=onesR,
                           on_false_value=0.0, cmp_op=nl.greater_equal, offset=-8)
        nisa.tensor_tensor(dst=blk, data1=blk, data2=blk2, op=nl.subtract, engine=vec)
        onesM = nl.ndarray((R, R * 4), dtype=f32, buffer=nl.sbuf)
        nisa.memset(dst=onesM, value=1.0, engine=gps)
        msk = nl.ndarray((R, R * 4), dtype=f32, buffer=nl.sbuf)  # msk[r, (r', kk)] = (r' == r)
        msk2 = nl.ndarray((R, R * 4), dtype=f32, buffer=nl.sbuf)
        nisa.affine_select(dst=msk, pattern=[[1, R * 4]], channel_multiplier=-4, on_true_tile=onesM,
                           on_false_value=0.0, cmp_op=nl.greater_equal, offset=0)
        nisa.affine_select(dst=msk2, pattern=[[1, R * 4]], channel_multiplier=-4, on_true_tile=onesM,
                           on_false_value=0.0, cmp_op=nl.greater_equal, offset=-4)
        nisa.tensor_tensor(dst=msk, data1=msk, data2=msk2, op=nl.subtract, engine=vec)

        # ---- item 0 (all R rows; the R-1 kernel's per-item stages)
        ps_gu = nl.ndarray((PMAX, J * 2 * R), dtype=f32, buffer=nl.psum)
        ps_tr = nl.ndarray((R, PMAX), dtype=f32, buffer=nl.psum)
        ps_h = nl.ndarray((PMAX, R + R % 2), dtype=bf16, buffer=nl.psum)
        ps_d = nl.ndarray((PMAX, NM * 4 * R), dtype=f32, buffer=nl.psum)
        tgu = nl.ndarray((PMAX, J, 2 * R), dtype=f32, buffer=nl.sbuf)
        red = nl.ndarray((PMAX, 2 * R), dtype=f32, buffer=nl.sbuf)
        acc2 = nl.ndarray((PMAX, R), dtype=f32, buffer=nl.sbuf)
        rows = nl.ndarray((R, PMAX), dtype=f32, buffer=nl.sbuf)
        gg = nl.ndarray((R, SL_IS), dtype=f32, buffer=nl.sbuf)
        uu = nl.ndarray((R, SL_IS), dtype=f32, buffer=nl.sbuf)
        h4 = nl.ndarray((R, 4, SL_IS), dtype=bf16, buffer=nl.sbuf)
        hbd = nl.ndarray((PMAX, 4, R), dtype=bf16, buffer=nl.sbuf)
        td = nl.ndarray((PMAX, NM, 4, R), dtype=f32, buffer=nl.sbuf)
        s0 = ring[:, 0, :]

        def i0_gu():
            for jj in range(J):
                nisa.nc_matmul(dst=ps_gu[:, jj * 2 * R:(jj + 1) * 2 * R], stationary=s0[:, jj * PMAX:(jj + 1) * PMAX].view(fp8),
                               moving=xT2[:, jj, :], accumulate=False)

        def i0_a():
            gs = s0[:, SL_GU + SL_DN:SL_GU + SL_DN + 4 * SL_GS].view(f32)
            nisa.tensor_tensor(dst=tgu, data1=ps_gu.reshape((PMAX, J, 2 * R)),
                               data2=gs.expand_dim(2).broadcast(2, 2 * R), op=nl.multiply, engine=vec)
            nisa.tensor_reduce(dst=red, op=nl.add, data=tgu.permute((0, 2, 1)), axis=2)
            nisa.tensor_copy(dst=acc2[0:64, :], src=red[0:64, 0:R], engine=vec)
            nisa.tensor_copy(dst=acc2[64:PMAX, :], src=red[64:PMAX, R:2 * R], engine=vec)
            nisa.nc_transpose(dst=ps_tr, data=acc2, engine=tens)

        def i0_b():
            nisa.tensor_copy(dst=rows, src=ps_tr, engine=act)
            nisa.tensor_tensor(dst=gg, data1=rows[:, 0:32], data2=rows[:, 64:96], op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=uu, data1=rows[:, 32:64], data2=rows[:, 96:128], op=nl.add, engine=vec)
            nisa.tensor_scalar(dst=gg, data=gg, op0=nl.minimum, operand0=LIMIT, engine=vec)
            nisa.tensor_scalar(dst=uu, data=uu, op0=nl.maximum, operand0=-LIMIT, op1=nl.minimum, operand1=LIMIT,
                               engine=vec)
            nisa.activation(dst=gg, op=nl.silu, data=gg)
            nisa.tensor_tensor(dst=gg, data1=gg, data2=uu, op=nl.multiply, engine=vec)
            nisa.tensor_scalar(dst=h4, data=gg.expand_dim(1).broadcast(1, 4), op0=nl.multiply, operand0=aff0,
                               engine=vec)
            nisa.nc_transpose(dst=ps_h[:, 0:R], data=h4.reshape((R, PMAX)), engine=tens)
            nisa.tensor_tensor(dst=hbd, data1=ps_h[:, 0:R].expand_dim(1).broadcast(1, 4),
                               data2=qm.expand_dim(2).broadcast(2, R), op=nl.multiply, engine=vec)
            for m in range(NM):
                nisa.nc_matmul(dst=ps_d[:, m * 4 * R:(m + 1) * 4 * R],
                               stationary=s0[:, SL_GU + m * PMAX:SL_GU + (m + 1) * PMAX].view(fp8),
                               moving=hbd.reshape((PMAX, 4 * R)), accumulate=False)

        def i0_d():
            ds = s0[:, SL_GU + SL_DN + 4 * SL_GS:ROWB].view(f32)
            nisa.tensor_tensor(dst=td, data1=ps_d.reshape((PMAX, NM, 4, R)),
                               data2=ds.reshape((PMAX, NM, 4)).expand_dim(3).broadcast(3, R), op=nl.multiply,
                               engine=vec)
            nisa.tensor_tensor(dst=acc_y, data1=acc_y, data2=td, op=nl.add, engine=vec)

        # ---- router logits (g: gate stationary, the R rows moving), item 0's gate|up / first stage hoisted around them
        i0_gu()
        CW = [min(PMAX, E - PMAX * c) for c in range((E + PMAX - 1) // PMAX)]
        NC = len(CW)
        ps_lT = [nl.ndarray((PMAX, 512), dtype=f32, buffer=nl.psum) for _ in range(NC)]
        scT = nl.ndarray((PMAX, NC, R), dtype=f32, buffer=nl.sbuf)
        for c, w in enumerate(CW):
            if c == 1:
                i0_a()
            for kb in range(KB):
                e0 = kb * E + PMAX * c
                nisa.nc_matmul(dst=ps_lT[c][0:w, 0:R], stationary=g_sb[:, e0:e0 + w], moving=xT[:, kb, :],
                               accumulate=kb > 0)
            nisa.activation(dst=scT[0:w, c, :], op=nl.sigmoid, data=ps_lT[c][0:w, 0:R])
        pt_sc = nl.ndarray((R, E), dtype=f32, buffer=nl.psum)  # the scores, row r on partition r (exact)
        for c, w in enumerate(CW):
            nisa.nc_transpose(dst=pt_sc[0:R, PMAX * c:PMAX * c + w], data=scT[0:w, c, :], engine=tens)

        # ---- routing per row partition (the R-1 kernel's instructions)
        ch = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ch, data1=pt_sc, data2=b_sb, op=nl.add, engine=vec)
        top8 = nl.ndarray((R, 8), dtype=f32, buffer=nl.sbuf)
        nisa.max8(dst=top8, src=ch)
        mk = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
        nisa.nc_match_replace8(dst=mk, data=ch, vals=top8, imm=MARK)
        sel = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sel, data=mk, op0=nl.equal, operand0=MARK, engine=vec)
        pos = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor_scan(dst=pos, data0=ones_e, data1=sel, initial=zero, op0=nl.multiply, op1=nl.add)

        # ---- ids first: (rank + 8 r) x sel -> the 8R item partitions -> onehot -> ids -> partition 0 -> offsets
        qf = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=qf, data=pos, op0=nl.add, operand0=roff, engine=vec)
        q_bf = nl.ndarray((R, E), dtype=bf16, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=q_bf, data1=qf, data2=sel, op=nl.multiply, engine=vec)
        pq = nl.ndarray((R8, E), dtype=f32, buffer=nl.psum)
        nisa.nc_matmul(dst=pq, stationary=blk, moving=q_bf, accumulate=False)
        oh = nl.ndarray((R8, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=oh, data=pq, op0=nl.equal, operand0=kcol, engine=vec)
        t8 = nl.ndarray((R8, E), dtype=f32, buffer=nl.sbuf)
        iw = nl.ndarray((R8, 1), dtype=f32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(dst=t8, data=oh, op0=nl.multiply, operand0=1.0, op1=nl.multiply, operand1=ioE,
                                  reduce_op=nl.add, reduce_res=iw)
        pt8 = nl.ndarray((1, R8), dtype=f32, buffer=nl.psum)
        nisa.nc_transpose(dst=pt8, data=iw, engine=tens)
        offs = []
        for a in range(NA):  # routed item a = 4 r + kk: row r's expert k = 2 kk + p
            r, kk = a // 4, a % 4
            c = 8 * r + 2 * kk + p
            ob = nl.ndarray((1, 1), dtype=i32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ob, src=pt8[0:1, c:c + 1], engine=vec)  # exact small integers
            offs.append(ob)
        for a in range(NA):
            load_item(1 + a, offs[a])

        # ---- item 0's tail, then the routing weights (as the R-1 kernel's o order)
        i0_b()
        w8 = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
        ssum = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
        sc = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=sc, src=pt_sc, engine=act)
        nisa.scalar_tensor_tensor(dst=w8, data=mk, op0=nl.equal, operand0=MARK, op1=nl.multiply, operand1=sc,
                                  reduce_op=nl.add, reduce_res=ssum)
        den = nl.ndarray((R, 1), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=den, data=ssum, op0=nl.add, operand0=1e-20, engine=vec)
        nisa.reciprocal(dst=den, data=den)
        aff_e = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=aff_e, data=w8, op0=nl.multiply, operand0=den, op1=nl.multiply, operand1=ROUTE_SCALE,
                           engine=vec)
        wk = nl.ndarray((R, 4), dtype=f32, buffer=nl.sbuf)  # row r's weight of its expert k = 2 kk + p
        tmp = nl.ndarray((R, E), dtype=f32, buffer=nl.sbuf)
        for kk in range(4):
            k = 2 * kk + p
            nisa.scalar_tensor_tensor(dst=tmp, data=pos, op0=nl.equal, operand0=kv[:, k:k + 1], op1=nl.multiply,
                                      operand1=aff_e, reduce_op=nl.add, reduce_res=wk[:, kk:kk + 1])
        i0_d()
        # the weights on the item partitions: M[r, (r', kk)] = (r' == r) wk[r, kk] -> transpose -> sum over r (exact)
        Mw = nl.ndarray((R, R, 4), dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=Mw, data1=msk.reshape((R, R, 4)), data2=wk.expand_dim(1).broadcast(1, R),
                           op=nl.multiply, engine=vec)
        Mf = Mw.reshape((R, NA))

        # ---- the routed items in batches of GB (C1 plan 11 "b"), every batch's gate|up matmuls first
        NG = NA // GB
        ps_gub = [nl.ndarray((PMAX, GB * J * 2), dtype=f32, buffer=nl.psum) for _ in range(NG)]
        ps_trb = [nl.ndarray((GB, PMAX), dtype=f32, buffer=nl.psum) for _ in range(NG)]
        ps_hb = [nl.ndarray((PMAX, GB), dtype=bf16, buffer=nl.psum) for _ in range(NG)]
        ps_db = [nl.ndarray((PMAX, GB * NM * 4), dtype=f32, buffer=nl.psum) for _ in range(NG)]
        ps_af = [nl.ndarray((GB, R), dtype=f32, buffer=nl.psum) for _ in range(NG)]
        affc = [nl.ndarray((GB, 1), dtype=f32, buffer=nl.sbuf) for _ in range(NG)]
        for g in range(NG):
            nisa.nc_transpose(dst=ps_af[g], data=Mf[:, g * GB:(g + 1) * GB], engine=tens)
            nisa.tensor_reduce(dst=affc[g], op=nl.add, data=ps_af[g], axis=1)

        def bt_gu(g):
            for ai in range(GB):
                a = g * GB + ai
                sl = ring[:, 1 + a, :]
                for jj in range(J):
                    c0 = (ai * J + jj) * 2
                    nisa.nc_matmul(dst=ps_gub[g][:, c0:c0 + 2], stationary=sl[:, jj * PMAX:(jj + 1) * PMAX].view(fp8),
                                   moving=xTr[:, a // 4, jj, :], accumulate=False)

        def bt_chain(g):
            b = 1 + g * GB
            tgub = nl.ndarray((PMAX, GB, J, 2), dtype=f32, buffer=nl.sbuf)
            redb = nl.ndarray((PMAX, GB, 2), dtype=f32, buffer=nl.sbuf)
            acc2b = nl.ndarray((PMAX, GB), dtype=f32, buffer=nl.sbuf)
            rowsb = nl.ndarray((GB, PMAX), dtype=f32, buffer=nl.sbuf)
            ggb = nl.ndarray((GB, SL_IS), dtype=f32, buffer=nl.sbuf)
            uub = nl.ndarray((GB, SL_IS), dtype=f32, buffer=nl.sbuf)
            h4b = nl.ndarray((GB, 4, SL_IS), dtype=bf16, buffer=nl.sbuf)
            hbdb = nl.ndarray((PMAX, GB, 4), dtype=bf16, buffer=nl.sbuf)
            tdb = nl.ndarray((PMAX, GB, NM * 4), dtype=f32, buffer=nl.sbuf)
            gs = ring[:, b:b + GB, SL_GU + SL_DN:SL_GU + SL_DN + 4 * SL_GS].view(f32)  # [128, a, 16]
            nisa.tensor_tensor(dst=tgub, data1=ps_gub[g].reshape((PMAX, GB, J, 2)),
                               data2=gs.expand_dim(3).broadcast(3, 2), op=nl.multiply, engine=vec)
            nisa.tensor_reduce(dst=redb, op=nl.add, data=tgub.permute((0, 1, 3, 2)), axis=3)
            nisa.tensor_copy(dst=acc2b[0:64, :], src=redb[0:64, :, 0], engine=vec)
            nisa.tensor_copy(dst=acc2b[64:PMAX, :], src=redb[64:PMAX, :, 1], engine=vec)
            nisa.nc_transpose(dst=ps_trb[g], data=acc2b, engine=tens)
            nisa.tensor_copy(dst=rowsb, src=ps_trb[g], engine=act)
            nisa.tensor_tensor(dst=ggb, data1=rowsb[:, 0:32], data2=rowsb[:, 64:96], op=nl.add, engine=vec)
            nisa.tensor_tensor(dst=uub, data1=rowsb[:, 32:64], data2=rowsb[:, 96:128], op=nl.add, engine=vec)
            nisa.tensor_scalar(dst=ggb, data=ggb, op0=nl.minimum, operand0=LIMIT, engine=vec)
            nisa.tensor_scalar(dst=uub, data=uub, op0=nl.maximum, operand0=-LIMIT, op1=nl.minimum, operand1=LIMIT,
                               engine=vec)
            nisa.activation(dst=ggb, op=nl.silu, data=ggb)
            nisa.tensor_tensor(dst=ggb, data1=ggb, data2=uub, op=nl.multiply, engine=vec)
            nisa.tensor_scalar(dst=h4b, data=ggb.expand_dim(1).broadcast(1, 4), op0=nl.multiply, operand0=affc[g],
                               engine=vec)
            nisa.nc_transpose(dst=ps_hb[g], data=h4b.reshape((GB, PMAX)), engine=tens)
            nisa.tensor_tensor(dst=hbdb, data1=ps_hb[g].expand_dim(2).broadcast(2, 4),
                               data2=qm.expand_dim(1).broadcast(1, GB), op=nl.multiply, engine=vec)
            for ai in range(GB):
                sl = ring[:, b + ai, :]
                for m in range(NM):
                    c0 = (ai * NM + m) * 4
                    nisa.nc_matmul(dst=ps_db[g][:, c0:c0 + 4],
                                   stationary=sl[:, SL_GU + m * PMAX:SL_GU + (m + 1) * PMAX].view(fp8),
                                   moving=hbdb[:, ai, :], accumulate=False)
            ds = ring[:, b:b + GB, SL_GU + SL_DN + 4 * SL_GS:ROWB].view(f32)  # [128, a, (m, c)]
            nisa.tensor_tensor(dst=tdb, data1=ps_db[g].reshape((PMAX, GB, NM * 4)), data2=ds, op=nl.multiply,
                               engine=vec)
            # per row of the batch its items in k order: acc_y[:, :, :, r] += td of item 4 r + kk
            nr = GB // 4
            r0 = g * GB // 4
            tv = tdb.reshape((PMAX, nr, 4, NM * 4))
            for kk in range(4):
                nisa.tensor_tensor(dst=acc_y.reshape((PMAX, NM * 4, R))[:, :, r0:r0 + nr],
                                   data1=acc_y.reshape((PMAX, NM * 4, R))[:, :, r0:r0 + nr],
                                   data2=tv[:, :, kk, :].permute((0, 2, 1)), op=nl.add, engine=vec)

        for g in range(NG):
            bt_gu(g)
        for g in range(NG):
            bt_chain(g)
        nisa.dma_copy(dst=parts.ap(pattern=[[NM * 4 * R, PMAX], [1, NM * 4 * R]], offset=p * PMAX * NM * 4 * R),
                      src=acc_y)
        return parts

    return _name(kern, f"moe_route_slice64_rows_g{GB}_tkg")

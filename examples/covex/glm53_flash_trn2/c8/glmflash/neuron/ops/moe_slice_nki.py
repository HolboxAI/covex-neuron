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

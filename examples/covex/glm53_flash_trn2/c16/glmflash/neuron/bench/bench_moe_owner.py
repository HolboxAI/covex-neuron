"""Plan 4 of glm-8k1k-i15-gpu, step 1, device job 2 (probe only; the served kernels are unchanged): what does a per-step
load-aware owner choice cost inside the decode routing kernel, and what do 3 extra decode slots cost the routed-row
kernel?

(a) Ownership stage. A copy of `moe_route_nki` (source-patched into a temp module; the served file is untouched) with
    the stage inserted after the affinities: per-expert counts from the kernel's own transposed marks (selT), cost
    c = A [n > 0] + B (ceil(n / Tb) - 1) (exact small integers), the 32 ranks' loads and the 3 copy groups' source
    costs replicated on the M row partitions (3 TensorE matmuls against a load-time one-hot hs [288, 128] = home rank |
    group-0/1/2 source rank), then 3 DEPENDENT passes (sigma 16 / 8 / 4) of "move the group's source expert of rank s
    to rank s + sigma if load[s] - c >= load[s + sigma]", then this rank's owner mask own[E_L] (a TensorE transpose of
    the 96 move flags and one matmul against a rank-specific [97, E_L] map, row 96 the base) and aff *= own. Every
    value is the same integer math on every rank.
    Timed on device (NRT device time of the one-kernel NEFF, medians of --iters calls): the served kernel (E_L 9) vs the
    same kernel + stage (reps 1, and reps 3 = the stage 3x in a dependent chain, for the slope), at M 64 and 32; plus
    the served kernel at E_L 10 (table growth per slot). The simulator mode checks the stage bit for bit against a
    plain-Python reference of the same owner rule (`owner_reference`), on random routings and copy tables.
(b) Routed-row kernel (`moe_fp8_nki.moe_fp8_rows_tkg`, served) at E_L 12 vs 9 on the same item list (aff with the 3 extra
    slots empty: identical items, W 48 vs 36), and its cost per active expert / per overflow item (E_L 9, k active
    experts of <= Tb rows, and one expert with 3 items).

  python -m glmflash.neuron.bench.bench_moe_owner --mode sim            (CPU, NKI_SIMULATOR=1)
  python -m glmflash.neuron.bench.bench_moe_owner --mode device --out DIR
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path

SIG = (16, 8, 4)
R32 = 32
E288 = 288
H, I = 4096, 2048
COST_A, COST_B = 45.0, 12.0

_LOADS = '''    keep_sb = nl.ndarray((M, 1), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=keep_sb, src=keep, dge_mode=hw, engine=nisa.engine.scalar)
'''
_LOADS_NEW = _LOADS + '''    if hs_kp is not None:  # plan 4 probe: ownership constants
        hs_sb = nl.ndarray((PMAX, NBE * PMAX), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=hs_sb, src=hs_kp, dge_mode=hw, engine=nisa.engine.sync)
        NOW = p_own.shape[0]
        po_sb = nl.ndarray((NOW, EL), dtype=bf16, buffer=nl.sbuf)
        nisa.dma_copy(dst=po_sb, src=p_own, dge_mode=hw, engine=nisa.engine.scalar)
'''
_AFF = '''    nisa.tensor_scalar(dst=aff, data=aff, op0=nl.multiply, operand0=keep_sb, engine=vec)
'''
_STAGE = _AFF + '''    if hs_kp is not None:  # plan 4 probe: the ownership stage (reps dependent copies)
        NG = len(OWN_SIG)
        cnt = nl.ndarray((PMAX, NBE), dtype=f32, buffer=nl.sbuf)
        cst = nl.ndarray((PMAX, NBE), dtype=f32, buffer=nl.sbuf)
        ovf = nl.ndarray((PMAX, NBE), dtype=f32, buffer=nl.sbuf)
        cb = nl.ndarray((PMAX, NBE * M), dtype=bf16, buffer=nl.sbuf)
        lo = nl.ndarray((M, PMAX), dtype=f32, buffer=nl.sbuf)
        dd = nl.ndarray((M, OWN_R), dtype=f32, buffer=nl.sbuf)
        dl = nl.ndarray((M, OWN_R), dtype=f32, buffer=nl.sbuf)
        mv = nl.ndarray((M, NG * OWN_R + 1), dtype=f32, buffer=nl.sbuf)
        mvb = nl.ndarray((M, NG * OWN_R + 1), dtype=bf16, buffer=nl.sbuf)
        mvT = nl.ndarray((PMAX, M), dtype=bf16, buffer=nl.sbuf)
        nisa.memset(dst=mv[:, NG * OWN_R:NG * OWN_R + 1], value=1.0, engine=pool)
        nisa.memset(dst=cnt, value=0.0, engine=pool)
        for rep in range(own_reps):
            nfe_o = E // PMAX  # full expert blocks, then the tail block's valid partitions (the rest stays 0)
            if nfe_o:
                nisa.tensor_reduce(dst=cnt[:, 0:nfe_o], op=nl.add, data=selT[:, 0:nfe_o * M].reshape((PMAX, nfe_o, M)),
                                   axis=2)
            if E > nfe_o * PMAX:
                tr = E - nfe_o * PMAX
                nisa.tensor_reduce(dst=cnt[0:tr, nfe_o:nfe_o + 1], op=nl.add, data=selT[0:tr, nfe_o * M:(nfe_o + 1) * M],
                                   axis=1)
            nisa.tensor_scalar(dst=cst, data=cnt, op0=nl.greater, operand0=0.0, op1=nl.multiply, operand1=own_a,
                               engine=vec)
            if C > 1:
                nisa.tensor_scalar(dst=ovf, data=cnt, op0=nl.greater, operand0=float(Tb), engine=vec)
                for c in range(2, C):
                    nisa.scalar_tensor_tensor(dst=ovf, data=cnt, op0=nl.greater, operand0=float(c * Tb), op1=nl.add,
                                              operand1=ovf)
                nisa.scalar_tensor_tensor(dst=cst, data=ovf, op0=nl.multiply, operand0=own_b, op1=nl.add,
                                          operand1=cst)
            nisa.tensor_copy(dst=cb.reshape((PMAX, NBE, M)), src=cst.expand_dim(2).broadcast(2, M), engine=vec)
            ps_o = nl.ndarray((M, PMAX), dtype=f32, buffer=nl.psum)  # load | c_g0 | c_g1 | c_g2 on every row
            for b in range(NBE):
                rows = min(PMAX, E - b * PMAX)
                nisa.nc_matmul(dst=ps_o, stationary=cb[0:rows, b * M:(b + 1) * M],
                               moving=hs_sb[0:rows, b * PMAX:(b + 1) * PMAX], accumulate=b > 0)
            nisa.tensor_copy(dst=lo, src=ps_o, engine=vec)
            ld = lo[:, 0:OWN_R]
            for g in range(NG):
                sg = OWN_SIG[g]
                cg = lo[:, OWN_R * (g + 1):OWN_R * (g + 2)]
                mg = mv[:, OWN_R * g:OWN_R * (g + 1)]
                nisa.tensor_tensor(dst=dd, data1=ld, data2=cg, op=nl.subtract, engine=vec)
                nisa.tensor_tensor(dst=mg[:, 0:OWN_R - sg], data1=dd[:, 0:OWN_R - sg], data2=ld[:, sg:OWN_R],
                                   op=nl.greater_equal, engine=vec)
                nisa.tensor_tensor(dst=mg[:, OWN_R - sg:OWN_R], data1=dd[:, OWN_R - sg:OWN_R], data2=ld[:, 0:sg],
                                   op=nl.greater_equal, engine=vec)
                nisa.tensor_tensor(dst=dl, data1=mg, data2=cg, op=nl.multiply, engine=vec)
                nisa.tensor_tensor(dst=ld, data1=ld, data2=dl, op=nl.subtract, engine=vec)
                nisa.tensor_tensor(dst=ld[:, sg:OWN_R], data1=ld[:, sg:OWN_R], data2=dl[:, 0:OWN_R - sg], op=nl.add,
                                   engine=vec)
                nisa.tensor_tensor(dst=ld[:, 0:sg], data1=ld[:, 0:sg], data2=dl[:, OWN_R - sg:OWN_R], op=nl.add,
                                   engine=vec)
            nisa.tensor_copy(dst=mvb, src=mv, engine=vec)
            ps_t = nl.ndarray((PMAX, M), dtype=bf16, buffer=nl.psum)
            nisa.nc_transpose(dst=ps_t[0:NOW, :], data=mvb, engine=nisa.engine.tensor)
            nisa.tensor_copy(dst=mvT[0:NOW, :], src=ps_t[0:NOW, :], engine=act)
            ps_w = nl.ndarray((M, EL), dtype=f32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps_w, stationary=mvT[0:NOW, :], moving=po_sb, accumulate=False)
            nisa.tensor_tensor(dst=aff, data1=aff, data2=ps_w, op=nl.multiply, engine=vec)
'''
_SIG_OLD = "def _route(x, gate_kpx, oh_kp, bias_r, keep, debug):"
_SIG_NEW = ("def _route(x, gate_kpx, oh_kp, bias_r, keep, debug, hs_kp=None, p_own=None, own_reps=1, own_a=45.0, "
            "own_b=12.0):")
_ENTRIES = '''

OWN_SIG = (16, 8, 4)
OWN_R = 32


def moe_route_own1(x, gate_kpx, oh_kp, bias_r, keep, hs_kp, p_own):
    return _route(x, gate_kpx, oh_kp, bias_r, keep, False, hs_kp, p_own, 1)


def moe_route_own3(x, gate_kpx, oh_kp, bias_r, keep, hs_kp, p_own):
    return _route(x, gate_kpx, oh_kp, bias_r, keep, False, hs_kp, p_own, 3)


def moe_route_own1_debug(x, gate_kpx, oh_kp, bias_r, keep, hs_kp, p_own):
    return _route(x, gate_kpx, oh_kp, bias_r, keep, True, hs_kp, p_own, 1)
'''


def own_module():
    """The served routing kernel's source with the ownership stage patched in, imported from a temp file (nki.jit
    reads the source)."""
    src = (Path(__file__).resolve().parents[1] / "ops" / "moe_route_nki.py").read_text()
    for old, new in ((_SIG_OLD, _SIG_NEW), (_LOADS, _LOADS_NEW), (_AFF, _STAGE)):
        assert src.count(old) == 1, old[:60]
        src = src.replace(old, new)
    src += _ENTRIES
    d = tempfile.mkdtemp(prefix="p4own_")
    path = os.path.join(d, "moe_route_own_nki.py")
    Path(path).write_text(src)
    spec = importlib.util.spec_from_file_location("moe_route_own_nki", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["moe_route_own_nki"] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------------------------- constants / reference
def copy_table(home_lists, seed):
    """A random but valid decode copy table: per group g and rank s, src_g[s] = an unused expert of rank s (the real
    builder picks the hottest; the stage's cost does not depend on which)."""
    import numpy as np

    rng = np.random.RandomState(seed)
    used, srcs = set(), []
    for _ in SIG:
        g = []
        for s in range(R32):
            e = int(rng.choice([e for e in home_lists[s] if e not in used]))
            used.add(e)
            g.append(e)
        srcs.append(g)
    return srcs


def hs_kp(home_of, srcs, parts=128):
    """[128, NBE*128] bf16: expert e = b*128 + q on partition q of block b; column c of block b: c < 32 home rank
    one-hot, 32 + 32g + s: [e == src_g[s]]."""
    import torch

    NBE = -(-E288 // parts)
    m = torch.zeros(NBE * parts, parts)
    for e in range(E288):
        m[e, home_of[e]] = 1
    for g, src in enumerate(srcs):
        for s, e in enumerate(src):
            m[e, R32 * (g + 1) + s] = 1
    return m.view(NBE, parts, parts).permute(1, 0, 2).reshape(parts, NBE * parts).to(torch.bfloat16).contiguous()


def p_own(slot_experts, n_home, r, srcs):
    """[97, E_L] bf16: own = sum_j mv_j P[j] + P[96]. Home slot j (expert e): 1 - [e == src_g[r] and group g moved];
    copy slot n_home + g: [group g's source of rank r - sigma_g moved]."""
    import torch

    EL = len(slot_experts)
    P = torch.zeros(len(SIG) * R32 + 1, EL)
    for j, e in enumerate(slot_experts):
        if j < n_home:
            P[-1, j] = 1
            for g, src in enumerate(srcs):
                if src[r] == e:
                    P[R32 * g + r, j] = -1
        else:
            g = j - n_home
            P[R32 * g + (r - SIG[g]) % R32, j] = 1
    return P.to(torch.bfloat16).contiguous()


def owner_reference(sel, home_of, srcs, Tb, a=COST_A, b=COST_B):
    """Plain-Python owner rule on the marks sel [M, 288] (0/1): -> (moved [3][32] bools, final loads)."""
    M = len(sel)
    C = -(-M // Tb)
    n = [sum(int(sel[t][e]) for t in range(M)) for e in range(E288)]
    c = [(a if n[e] > 0 else 0.0) + b * sum(1 for k in range(1, C) if n[e] > k * Tb) for e in range(E288)]
    load = [0.0] * R32
    for e in range(E288):
        load[home_of[e]] += c[e]
    moved = []
    for g, sg in enumerate(SIG):
        cg = [c[srcs[g][s]] for s in range(R32)]
        tgt = [load[(s + sg) % R32] for s in range(R32)]
        mv = [load[s] - cg[s] >= tgt[s] for s in range(R32)]
        dl = [cg[s] if mv[s] else 0.0 for s in range(R32)]
        new = [load[s] - dl[s] for s in range(R32)]
        for s in range(R32):
            new[(s + sg) % R32] += dl[s]
        load = new
        moved.append(mv)
    return moved, load


def setup(M, EL, r, seed, device=None):
    """Random router / rows for M rows (realistic-ish: real-scale gate), the r13-style placement of the repo
    (moe_placement layer 3), a random copy table; this rank r's slots: 9 home (+ group-0 copy when EL 10)."""
    import torch

    from glmflash.neuron.ops import moe
    from glmflash.neuron.ops import moe_placement as PL

    g = torch.Generator().manual_seed(seed)
    home_lists = [PL.experts(3, s) for s in range(R32)]
    home_of = {e: s for s in range(R32) for e in home_lists[s]}
    srcs = copy_table(home_lists, seed)
    slots = list(home_lists[r])
    if EL == 10:
        slots.append(srcs[0][(r - SIG[0]) % R32])
    x = (torch.randn(M, H, generator=g) * 1.0).to(torch.bfloat16)
    gate = (torch.randn(E288, H, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(E288, generator=g) * 0.01
    consts = moe.route_consts(gate, bias, torch.tensor(slots, dtype=torch.float32))
    keep = torch.ones(M, 1)
    hs = hs_kp(home_of, srcs)
    po = p_own(slots, 9, r, srcs)
    args = dict(x=x, gate_kpx=consts["gate_kpx"], oh_kp=consts["oh_kp"], bias_r=consts["bias_r"], keep=keep, hs=hs,
                po=po)
    if device is not None:
        args = {k: v.to(device) for k, v in args.items()}
    return args, dict(home_of=home_of, srcs=srcs, slots=slots, gate=gate, bias=bias)


def kernels():
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from glmflash.neuron.ops import moe_route_nki as RN

    om = own_module()
    j = lambda f: wrap_nki(nki.jit(f))  # noqa: E731
    return dict(base=j(RN.moe_route_tkg), base_debug=j(RN.moe_route_tkg_debug), own1=j(om.moe_route_own1),
                own3=j(om.moe_route_own3), own1_debug=j(om.moe_route_own1_debug))


def call(K, name, a):
    base = (a["x"], a["gate_kpx"], a["oh_kp"], a["bias_r"], a["keep"])
    if name.startswith("own"):
        base = base + (a["hs"], a["po"])
    return K[name][2](*base)


# --------------------------------------------------------------------------------------------- simulator check
def simulate(args) -> int:
    import torch

    from glmflash.neuron.ops import moe

    K = kernels()
    ok = True
    for M, EL, r, seed in ((64, 9, 0, 1), (64, 9, 17, 2), (64, 10, 5, 3), (32, 9, 30, 4), (32, 10, 9, 5)):
        a, meta = setup(M, EL, r, seed)
        t = time.time()
        ob = call(K, "base_debug", a)
        oo = call(K, "own1_debug", a)
        aff_b, mk = ob[6], ob[8]
        aff_o = oo[6]
        sel = (mk == moe.ROUTE_MARK).to(torch.int32).tolist()
        Tb = moe.item_rows(M)
        moved, load = owner_reference(sel, meta["home_of"], meta["srcs"], Tb)
        own = []
        for j, e in enumerate(meta["slots"]):
            if j < 9:
                own.append(0.0 if any(meta["srcs"][g][r] == e and moved[g][r] for g in range(3)) else 1.0)
            else:
                own.append(1.0 if moved[0][(r - SIG[0]) % R32] else 0.0)
        ref = aff_b * torch.tensor(own).view(1, EL)
        eq = bool(torch.equal(aff_o, ref))
        # the item tables of the own kernel equal row_items of its own (owned) affinities
        tabs = moe.row_items(aff_o, Tb) + (moe.first_item_expert(aff_o, Tb),)
        teq = all(torch.equal(x_, y_) for x_, y_ in zip(oo[:6], tabs))
        nmv = [sum(m) for m in moved]
        print(f"SIM M{M} EL{EL} r{r}: aff_own == aff * own_ref bitwise {eq}; tables == row_items(aff_own) {teq}; "
              f"moves per group {nmv}; own {own}; max load {max(load):.0f} ({time.time() - t:.0f} s)", flush=True)
        ok &= eq and teq
    print("SIM", "ALL PASS" if ok else "FAILED", flush=True)
    return 0 if ok else 1


# --------------------------------------------------------------------------------------------- device timing
def rows_weights(EL, seed=7):
    import torch

    from glmflash.neuron.ops import moe

    g = torch.Generator().manual_seed(seed)
    f8 = lambda *s: (torch.randn(*s, generator=g) * 40).clamp(-224, 224).to(torch.float8_e4m3fn)  # noqa: E731
    gs = torch.rand(EL, H // 128, 2 * I // 128, generator=g) * 2e-3 + 1e-4
    ds = torch.rand(EL, I // 128, H // 128, generator=g) * 2e-3 + 1e-4
    w = dict(w_gu=f8(EL, H, 2 * I), w_gu_s=gs, w_dn=f8(EL, I, H), w_dn_s=ds,
             w_gu_sc=moe.gu_scale_cols(gs), w_dn_sc=moe.dn_scale_cols(ds))
    return moe.tile_gu(w)


def aff_of(M, EL, counts, seed):
    """[M, EL] fp32 affinities: slot j gets counts[j] distinct rows (weights in [0.1, 1.1))."""
    import torch

    g = torch.Generator().manual_seed(seed)
    aff = torch.zeros(M, EL)
    for j, n in enumerate(counts):
        if n:
            rows = torch.randperm(M, generator=g)[:n]
            aff[rows, j] = torch.rand(n, generator=g) + 0.1
    return aff


def device(args) -> int:
    import torch

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import moe

    dev = rt.device(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"route": {}, "rows": {}, "args": vars(args)}

    def dump():
        (out / "p4_owner_bench.json").write_text(json.dumps(res, indent=1))

    def bench(fn, *a):
        r = rt.device_bench(fn, *a, iters=args.iters, warm=5)
        ts = [v for v in r["neffs"].values()]
        return dict(total_median_ms=r["total_median_ms"], p90_ms=r["p90_ms"],
                    min_ms=sum(v["min_ms"] for v in ts), k=len(ts))

    # ---- (a) routing kernel: served vs + ownership stage, E_L 9 / 10, M 64 / 32
    K = kernels()
    for M in (64, 32):
        for EL in (9, 10):
            a, _ = setup(M, EL, 5, 11 + M + EL, device=dev)
            for name in (("base", "own1", "own3") if EL == 9 else ("base", "own1")):
                key = f"M{M}_EL{EL}_{name}"
                try:
                    f = rt.compile(lambda *z, _n=name: call(K, _n, dict(zip(("x", "gate_kpx", "oh_kp", "bias_r",
                                                                              "keep", "hs", "po"), z))))
                    z = (a["x"], a["gate_kpx"], a["oh_kp"], a["bias_r"], a["keep"], a["hs"], a["po"])
                    res["route"][key] = bench(f, *z)
                except Exception:  # noqa: BLE001
                    res["route"][key] = {"error": traceback.format_exc()[-1500:]}
                print("ROUTE", key, json.dumps(res["route"][key])[:300], flush=True)
                dump()
    # ---- (b) routed-row kernel: E_L 12 vs 9 on the same items; cost per active expert / overflow item (E_L 9)
    w12 = rows_weights(12)
    w9 = {k: (v[:9].contiguous() if isinstance(v, torch.Tensor) and v.dim() and v.shape[0] == 12 else v)
          for k, v in w12.items()}
    kern = moe._FP8_ACTIVE[moe.KERNEL_PROGS]
    fk = rt.compile(lambda *z: kern(*z))
    cases = [("same_items", 64, [9, 0, 12, 5, 0, 16, 7, 0, 3]), ("same_items", 32, [5, 0, 8, 3, 0, 9, 2, 0, 1]),
             ("k1", 64, [8, 0, 0, 0, 0, 0, 0, 0, 0]), ("k3", 64, [8, 0, 8, 0, 8, 0, 0, 0, 0]),
             ("k5", 64, [8, 0, 8, 0, 8, 0, 8, 0, 8]), ("k7", 64, [8, 8, 8, 8, 8, 0, 8, 8, 0]),
             ("k9", 64, [8] * 9), ("k5_ovf2", 64, [40, 0, 8, 0, 8, 0, 8, 0, 8]),
             ("k5_ovf3", 64, [56, 0, 8, 0, 8, 0, 8, 0, 8]), ("k5_16", 64, [16, 0, 16, 0, 16, 0, 16, 0, 16]),
             ("k5_2", 64, [2, 0, 2, 0, 2, 0, 2, 0, 2])]
    for tag, M, counts in cases:
        x = (torch.randn(M, H, generator=torch.Generator().manual_seed(M)) * 0.5).to(torch.bfloat16)
        a9 = aff_of(M, 9, counts, seed=len(tag) + M)
        for EL in ((9, 12) if tag == "same_items" else (9,)):
            key = f"{tag}_M{M}_EL{EL}"
            try:
                aff = torch.cat([a9, torch.zeros(M, EL - 9)], 1) if EL > 9 else a9
                ka = moe.kernel_args(x, aff, w12 if EL == 12 else w9)
                n_items = int(ka[-2])
                z = tuple(t.contiguous().to(dev) for t in ka)
                r = bench(fk, *z)
                r.update(n_items=n_items, active=sum(1 for c in counts if c), counts=counts, W=int(ka[5].shape[0]))
                if EL == 12 and "same_items_M%d_EL9" % M in res["rows"]:  # equal outputs on the same items
                    y9 = fk(*res["rows"]["_z9_%d" % M]).cpu()
                    y12 = fk(*z).cpu()
                    r["out_bitwise_vs_EL9"] = bool(torch.equal(y9, y12))
                if EL == 9 and tag == "same_items":
                    res["rows"]["_z9_%d" % M] = z
                res["rows"][key] = r
            except Exception:  # noqa: BLE001
                res["rows"][key] = {"error": traceback.format_exc()[-1500:]}
            print("ROWS", key, json.dumps({k: v for k, v in res["rows"][key].items()})[:300], flush=True)
            dump_rows = {k: v for k, v in res["rows"].items() if not k.startswith("_z")}
            (out / "p4_owner_bench.json").write_text(json.dumps(dict(res, rows=dump_rows), indent=1))
    res["rows"] = {k: v for k, v in res["rows"].items() if not k.startswith("_z")}
    dump()
    # plain, unprofiled calls after profiling (profile memory rule)
    fk(*z).cpu()
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("sim", "device"), default="sim")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out", default="logs/bench/p4_owner")
    args = ap.parse_args()
    if args.mode == "sim":
        os.environ.setdefault("NKI_SIMULATOR", "1")
        os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
        os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
        return simulate(args)
    return device(args)


if __name__ == "__main__":
    sys.exit(main())

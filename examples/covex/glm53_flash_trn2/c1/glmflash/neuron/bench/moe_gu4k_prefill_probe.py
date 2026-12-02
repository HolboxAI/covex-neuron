"""Plan 19 step 2 (probe): would one load-time relayout of the local experts' FP8 gate|up into [128 x 4 KiB] runs
(`moe_gu_stream_probe.relayout_gu(w, 2)`, a bijection of whole 1 KiB runs) hold for EVERY reader of w_gu?

  decode   the decode dispatch (`moe.routed_fp8_decode`: plan 13's slot kernel for 16 <= M <= 64, "stt" to 32 rows,
           "hyb" above; the retained `routed_fp8_active` below 16) vs its 4 KiB twin "g4s": plan 24's form gu4s (the
           slot kernel reading [128 x 4 KiB] gate|up tiles, every weight DMA on SP) and, below 16 rows, the retained
           kernel's twin generated here (`active_source`: its gate|up DMAs read the same tiles, every weight DMA on SP).
           Layer 3's critical EP32 rank, M 8 / 16 / 32 / 48 / 64, router routing and a hot expert routed from every row
           (overflow items above 16 rows); outputs BITWISE p13's (each run twice); region device time, 3 interleaved
           repeats, both routings.
  prefill  the prefill FP8 MoE kernels of plans 4 / 16 (`moe_fp8_prefill_p16_nki.py`: a verbatim copy of
           ops/moe_fp8_prefill_nki.py at ec8af6e0 = the integration head's; ipx, ipz for M <= 8192, ipq above) vs
           their twins "_g4" (`prefill_source`: ONLY the gate|up weight DMA reads the relaid tiles; same ring layout,
           same 256 B runs, same queues, so every value-producing instruction is unchanged). The kernel alone on device
           (as bench_moe_prefill_kernel): layer 3, the critical rank of the real routing, M 4096 and 16384, E_L 9 (the
           shard) and E_L 10 (plan 14's prefill copy slot, emulated: the hottest slot's expert appended as slot 9 and
           every other one of its rows moved there); each kernel on a fresh copy of the shared partial (they consume
           it), outputs BITWISE the current layout's; device time, 3 interleaved repeats.
  simulate the NKI CPU simulator: the decode active twin bitwise the retained kernel (M 8, router-like + hot), the
           prefill twins bitwise their originals at small M (synthetic experts), the relayout DMA forms traced.

Results -> --out-dir (default $VIBESYS_ARTIFACTS_DIR or ./logs/moe_gu4k_prefill): decode.json, prefill.json.

    python -m glmflash.neuron.bench.moe_gu4k_prefill_probe simulate
    python -m glmflash.neuron.bench.moe_gu4k_prefill_probe all --reps 3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

from glmflash.neuron.bench import moe_gu_act_probe as P24
from glmflash.neuron.bench import moe_gu_stream_probe as P19

R = 2  # kb rows per [128 x 4 KiB] gate|up tile
HERE = Path(__file__).resolve().parent
ACTIVE_SRC = HERE.parents[0] / "ops" / "moe_fp8_nki.py"
PREFILL_SRC = HERE / "moe_fp8_prefill_p16_nki.py"
PREFILL_IMPLS = ("ipx", "ipz", "ipq")

# --------------------------------------------------------------------------------------------- decode M < 16 twin

OLD_ACT_Q = "    queues = (nisa.engine.sync, nisa.engine.scalar)\n"
NEW_ACT_Q = "    queues = (nisa.engine.sync, nisa.engine.sync)  # plan 19 probe: every weight DMA on SP\n"
OLD_ACT_GU = """    def load_gate_up_block(kb):
        \"\"\"Block row kb of expert `enx`'s gate|up weights: HWDGE gathers from the 2-D [E_L, row] view.\"\"\"
        for g in range(2):
            nisa.dma_copy(dst=gu_w[:, kb, g, :],
                          src=wg.ap(pattern=[[I2, PMAX], [1, Ih]], offset=kb * PMAX * I2 + g * I + p * Ih,
                                    scalar_offset=enx, indirect_dim=0),
                          dge_mode=hw, engine=queues[(2 * kb + g) % 2])
"""
NEW_ACT_GU = """    GU_RUN = GU_R * 2 * Ih  # plan 19 probe: bytes per partition of one relaid gate|up tile (GU_R kb rows)
    kernel_assert(KB % GU_R == 0, f"KB {KB} % GU_R {GU_R}")

    def load_gate_up_block(kb):
        \"\"\"plan 19 probe: tile kb // GU_R (kb rows kb+1-GU_R .. kb) of expert `enx`, once its last row is consumed.\"\"\"
        if (kb + 1) % GU_R == 0:
            j = kb // GU_R
            nisa.dma_copy(dst=gu_w.ap(pattern=[[KB * 2 * Ih, PMAX], [1, GU_RUN]], offset=j * GU_RUN),
                          src=wg.ap(pattern=[[GU_RUN, PMAX], [1, GU_RUN]], offset=p * (H * I2 // nprog) + j * PMAX * GU_RUN,
                                    scalar_offset=enx, indirect_dim=0),
                          dge_mode=hw, engine=queues[j % 2])
"""


def active_source() -> str:
    src = ACTIVE_SRC.read_text()
    for old, new in ((OLD_ACT_Q, NEW_ACT_Q), (OLD_ACT_GU, NEW_ACT_GU),
                     ("def moe_fp8_rows_tkg(", "def moe_fp8_rows_g4s_tkg(")):
        n = src.count(old)
        if n != 1:
            raise RuntimeError(f"active_source: expected one match, found {n}: {old[:80]!r}")
        src = src.replace(old, new)
    return src.replace("PMAX = 128  #", f"GU_R = {R}  # plan 19 probe\nPMAX = 128  #", 1)


def _load(src: str, stem: str):
    d = Path(tempfile.mkdtemp(prefix=stem + "_"))
    path = d / f"{stem}.py"
    path.write_text(src)
    spec = importlib.util.spec_from_file_location(stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[stem] = mod
    spec.loader.exec_module(mod)
    return mod


_K = {}


def active_twin():
    if "active" not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        mod = _load(active_source(), "moe_fp8_nki_g4s_probe")
        _K["active"] = wrap_nki(nki.jit(mod.moe_fp8_rows_g4s_tkg))
    return _K["active"]


def decode_fn(form: str, M: int):
    """fn(x, aff, w) -> fp32 [M, H]: the production decode dispatch (p13) or its 4 KiB twin (g4s; w relaid)."""
    from glmflash.neuron.ops import moe

    if form == "p13":
        return moe.routed_fp8_decode
    if M >= moe.SLOTS_MIN_M:
        return P24.routed("gu4s", "hyb" if M >= moe.SLOTS_HYB_MIN_M else "stt")
    kern = active_twin()
    return lambda x, aff, w: kern[moe.KERNEL_PROGS](*moe.kernel_args(x, aff, w)).sum(0).t()


def decode_weights(w: dict, form: str) -> dict:
    keys = ("w_gu", "w_gu_sc", "w_dn", "w_dn_sc")
    out = {k: w[k].contiguous() for k in keys}
    if form != "p13":
        out["w_gu"] = P19.relayout_gu(out["w_gu"], R)
    return out


# --------------------------------------------------------------------------------------------- prefill twins

OLD_PF = """            nisa.dma_copy(dst=ring.ap(pattern=[[RING * RW, PMAX], [GW, KBD], [SG, 2], [1, SG]], offset=r * RW),
                          src=wg.ap(pattern=[[I2, PMAX], [PMAX * I2, KBD], [I, 2], [1, SG]],
                                    offset=e * H * I2 + kb0 * PMAX * I2 + p * Ih + k * SG), **wq(u))
"""
NEW_PF = """            # plan 19 probe: w_gu relaid into [128 x 4 KiB] tiles (per expert [p, j, k, kk, g, Ih]: kb = 2 j + kk);
            # (kk, g) merge into one stride-Ih dimension, so the ring gets the same bytes in the same order
            nisa.dma_copy(dst=ring.ap(pattern=[[RING * RW, PMAX], [2 * GW, KBD // 2], [SG, 4], [1, SG]], offset=r * RW),
                          src=wg.ap(pattern=[[4 * Ih, PMAX], [PMAX * 4 * Ih, KBD // 2], [Ih, 4], [1, SG]],
                                    offset=e * H * I2 + p * (H * I2 // 2) + (kb0 // 2) * PMAX * 4 * Ih + k * SG),
                          **wq(u))
"""


def prefill_source() -> str:
    src = PREFILL_SRC.read_text()
    n = src.count(OLD_PF)
    if n != 1:
        raise RuntimeError(f"prefill_source: expected one gate|up weight DMA, found {n}")
    src = src.replace(OLD_PF, NEW_PF)
    anchor = "    NTr = tok.shape[0]\n"
    if src.count(anchor) != 1:
        raise RuntimeError("prefill_source: anchor")
    src = src.replace(anchor, anchor + "    kernel_assert(KBD % 2 == 0 and KB % 2 == 0 and I2 == 4 * Ih, "
                                       "f'plan 19 probe: 4 KiB tiles need KBD, KB even: {KBD}, {KB}')\n")
    src = src.replace("moe_fp8_prefill(", "moe_fp8_prefill_g4core(")  # the core, its def and the wrappers' calls
    return src.replace("def moe_fp8_prefill_ip", "def moe_fp8_prefill_g4_ip")


def prefill_kernels() -> dict:
    """{"ipx": k, "ipx_g4": k, ...} (wrap_nki(nki.jit(..)), built before any trace)."""
    if "prefill" not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        base = _load(PREFILL_SRC.read_text(), "moe_fp8_prefill_p16_probe")
        g4 = _load(prefill_source(), "moe_fp8_prefill_p16_g4_probe")
        ks = {}
        for n in PREFILL_IMPLS:
            ks[n] = wrap_nki(nki.jit(getattr(base, f"moe_fp8_prefill_{n}")))
            ks[n + "_g4"] = wrap_nki(nki.jit(getattr(g4, f"moe_fp8_prefill_g4_{n}")))
        _K["prefill"] = ks
    return _K["prefill"]


def prefill_call(k):
    from glmflash.neuron.ops import moe

    def fn(x, w, sh, aff, tok, trips):
        return k[moe.KERNEL_PROGS](*moe.prefill_kernel_args(x, aff, w, sh, tok, trips))[0]

    return fn


def prefill_weights(w: dict, g4: bool) -> dict:
    out = {k: w[k].contiguous() for k in ("w_gu", "w_gu_s", "w_dn", "w_dn_s")}
    if g4:
        out["w_gu"] = P19.relayout_gu(out["w_gu"], R)
    return out


def copy_slot(w: dict, aff: torch.Tensor):
    """Plan 14's prefill copy slot, emulated: slot E_L (= 9) holds the hottest slot's expert; every other one of its
    rows (in row order) moves there. -> (w10, aff10)."""
    hot = int((aff != 0).sum(0).argmax())
    w10 = {k: torch.cat([w[k], w[k][hot:hot + 1]]).contiguous() for k in ("w_gu", "w_gu_s", "w_dn", "w_dn_s")}
    rows = (aff[:, hot] != 0).nonzero().view(-1)[1::2]
    aff10 = torch.cat([aff, torch.zeros(aff.shape[0], 1)], 1)
    aff10[rows, -1] = aff10[rows, hot]
    aff10[rows, hot] = 0
    return w10, aff10


# --------------------------------------------------------------------------------------------- device: decode


def decode(a, out: Path) -> bool:
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.bench.moe_slots_device import _region, _setup, _summ
    from glmflash.neuron.ops.common import to_device
    from glmflash.service import selftest as ST

    d = rt.device()
    Ms = [int(m) for m in a.M.split(",")]
    forms = ("p13", "g4s")
    res = dict(iters=a.iters, reps=a.reps, env=rt.env_summary(), checks=[], runs={}, ranks={})
    ok_all = True
    data, fns = {}, {}
    for M in Ms:
        x, w, aff, rank = _setup(M)
        EL = w["w_gu"].shape[0]
        hot = ST.hot_affinities(M, EL, seed=M + 4)
        data[M] = dict(x=x.to(d), aff={"router": aff.to(d), "hot": hot.to(d)},
                       w={f: to_device(decode_weights(w, f), d) for f in forms})
        res["ranks"][M] = dict(rank=rank, max_rows=int((aff != 0).sum(0).max()), active=int((aff != 0).any(0).sum()),
                               hot_max_rows=int((hot != 0).sum(0).max()))
        del w
        for f in forms:
            t = time.time()
            try:
                fns[(M, f)] = rt.compile(_region(decode_fn(f, M)))
                rt.wait(fns[(M, f)](data[M]["x"], data[M]["aff"]["router"], data[M]["w"][f]))
                print(f"DECODE compiled M{M} {f} in {time.time() - t:.0f} s", flush=True)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                ok_all = False
                res["checks"].append(dict(M=M, form=f, ok=False, stage="compile", error=f"{type(e).__name__}: {e}"[:1500]))
    for M in Ms:
        D = data[M]
        for case in ("router", "hot"):
            ys = {}
            for f in forms:
                if (M, f) not in fns:
                    continue
                try:
                    fn = fns[(M, f)]
                    ys[f] = (fn(D["x"], D["aff"][case], D["w"][f]).cpu(), fn(D["x"], D["aff"][case], D["w"][f]).cpu())
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    ok_all = False
                    res["checks"].append(dict(M=M, case=case, form=f, ok=False, error=f"{type(e).__name__}: {e}"[:800]))
            if "p13" in ys and "g4s" in ys:
                b, y = ys["p13"], ys["g4s"]
                rec = dict(M=M, case=case, overflow=bool(int((D["aff"][case] != 0).sum(0).max()) > 16),
                           bitwise=bool(torch.equal(y[0].view(torch.int32), b[0].view(torch.int32))),
                           n_bits_differ=int((y[0].view(torch.int32) != b[0].view(torch.int32)).sum()),
                           deterministic=bool(torch.equal(y[0], y[1]) and torch.equal(b[0], b[1])),
                           nonzero=bool(torch.count_nonzero(b[0]) > 0))
                rec["ok"] = rec["bitwise"] and rec["deterministic"] and rec["nonzero"]
                if not rec["ok"]:
                    rec.update(y=_summ(y[0]), p13=_summ(b[0]))
                ok_all &= rec["ok"]
                res["checks"].append(rec)
                print("DECODE_CHECK", "PASS" if rec["ok"] else "FAIL", json.dumps(rec), flush=True)
    res["checks_ok"] = ok_all
    P19._dump(out, "decode.json", res)
    for rep in range(a.reps):
        for M in Ms:
            for case in ("router", "hot"):
                for f in forms:
                    if (M, f) not in fns:
                        continue
                    key = f"M{M}_{case}_{f}"
                    D = data[M]
                    try:
                        ms, p90 = P19._bench(fns[(M, f)], (D["x"], D["aff"][case], D["w"][f]), a.iters)
                    except Exception as e:  # noqa: BLE001
                        traceback.print_exc()
                        ms, p90 = None, None
                        res.setdefault("errors", []).append(f"{key} rep {rep}: {type(e).__name__}: {str(e)[:300]}")
                    res["runs"].setdefault(key, []).append(dict(rep=rep, ms=ms, p90_ms=p90))
                    print("DECODE", key, rep, ms, p90, flush=True)
        P19._dump(out, "decode.json", res)
    summ = {k: P19._stats([r["ms"] for r in v]) for k, v in res["runs"].items()}
    table = {}
    for M in Ms:
        for case in ("router", "hot"):
            b, g = summ.get(f"M{M}_{case}_p13"), summ.get(f"M{M}_{case}_g4s")
            if b and g:
                table[f"M{M}_{case}"] = dict(p13=b["median"], g4s=g["median"], spread_pct=(b["spread_pct"], g["spread_pct"]),
                                             g4s_vs_p13_pct=round(100 * (g["median"] / b["median"] - 1), 2))
    res["summary"], res["table"] = summ, table
    P19._dump(out, "decode.json", res)
    print("DECODE_TABLE", json.dumps(table), flush=True)
    return ok_all


# --------------------------------------------------------------------------------------------- device: prefill


def prefill(a, out: Path) -> bool:
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import moe
    from glmflash.neuron.ops import moe_placement as PL
    from glmflash.neuron.ops.common import to_device
    from glmflash.neuron.tests.test_moe import ffn_input
    from glmflash.reference import ops as RO
    from glmflash.reference.config import TextConfig
    from glmflash.reference.weights import Checkpoint

    ks = prefill_kernels()
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    d = rt.device()
    L = 3
    gate = ck.get(f"layers.{L}.mlp.gate.weight")
    bias = ck.get(f"layers.{L}.mlp.gate.e_score_correction_bias")
    res = dict(iters=a.pf_iters, reps=a.reps, env=rt.env_summary(), checks=[], runs={}, cases={})
    ok_all = True
    cases = []  # (M, EL, impl)
    for M in [int(m) for m in a.pf_M.split(",")]:
        impls = ["ipx", "ipz" if M <= 8192 else "ipq"]
        cases += [(M, 9, i) for i in impls] + [(M, 10, impls[1])]
    prep = {}
    fns = {}
    for M in sorted({c[0] for c in cases}):
        x = ffn_input(ck, cfg, L, M)
        _, idx = RO.router(x.float(), gate, bias, top_k=cfg.top_k, scaling=cfg.routed_scaling_factor, norm=True)
        owner = PL.owner(L)
        rank = int(torch.bincount(torch.tensor([owner[int(e)] for e in idx.reshape(-1)]), minlength=32).argmax())
        wc = moe.shard_ffn(ck, L, rank, 32, cfg)
        xd = x.to(d)
        wd = to_device(wc, d)

        def route(xx, ww):
            sh = moe.shared_partial(xx, ww)
            wts, ids = moe.router(xx, ww)
            aff, _ = moe.local_affinities(wts, ids, ww["slot_ids"])
            return sh, aff

        sh, aff = rt.compile(route)(xd, wd)
        rt.wait(aff)
        sh_cpu, aff_cpu = sh.cpu().clone(), aff.cpu().clone()
        tiles = rt.compile(lambda af: moe.prefill_tiles(af))
        for EL in sorted({c[1] for c in cases if c[0] == M}):
            if EL == 9:
                wsrc, afc = wc, aff_cpu
            else:
                wsrc, afc = copy_slot(wc, aff_cpu)
            afd = afc.to(d)
            tok, trips = tiles(afd)
            rt.wait(trips)
            tr = trips.cpu().view(-1)
            info = dict(M=M, EL=EL, rank=rank, tiles=int(tr[EL:2 * EL].sum()), active=int(tr[:EL].sum()),
                        nt=tr[EL:2 * EL].tolist())
            res["cases"][f"M{M}_EL{EL}"] = info
            print("PREFILL_CASE", json.dumps(info), flush=True)
            prep[(M, EL)] = dict(x=xd, sh=sh_cpu, aff=afd, tok=tok, trips=trips,
                                 w={g4: to_device(prefill_weights(wsrc, g4), d) for g4 in (False, True)})
        del wd
    for M, EL, impl in cases:
        P = prep[(M, EL)]
        outs = {}
        for g4 in (False, True):
            name = impl + ("_g4" if g4 else "")
            t = time.time()
            try:
                f = rt.compile(prefill_call(ks[name]))
                o = f(P["x"], P["w"][g4], P["sh"].to(d), P["aff"], P["tok"], P["trips"])
                rt.wait(o)
                outs[g4] = o.cpu().clone()
                o2 = f(P["x"], P["w"][g4], P["sh"].to(d), P["aff"], P["tok"], P["trips"]).cpu()
                fns[(M, EL, name)] = (f, g4)
                print(f"PREFILL compiled+ran M{M} EL{EL} {name} in {time.time() - t:.0f} s", flush=True)
                if not torch.equal(o2.view(torch.int32), outs[g4].view(torch.int32)):
                    ok_all = False
                    res["checks"].append(dict(M=M, EL=EL, impl=name, ok=False, error="not deterministic"))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                ok_all = False
                res["checks"].append(dict(M=M, EL=EL, impl=name, ok=False, error=f"{type(e).__name__}: {e}"[:1500]))
        if len(outs) == 2:
            b, y = outs[False], outs[True]
            rec = dict(M=M, EL=EL, impl=impl, bitwise=bool(torch.equal(y.view(torch.int32), b.view(torch.int32))),
                       n_bits_differ=int((y.view(torch.int32) != b.view(torch.int32)).sum()),
                       finite=bool(b.isfinite().all()), routed_nonzero=bool((b != P["sh"]).any()))
            rec["ok"] = rec["bitwise"] and rec["finite"] and rec["routed_nonzero"]
            ok_all &= rec["ok"]
            res["checks"].append(rec)
            print("PREFILL_CHECK", "PASS" if rec["ok"] else "FAIL", json.dumps(rec), flush=True)
    res["checks_ok"] = ok_all
    P19._dump(out, "prefill.json", res)
    shd = {k: P["sh"].to(d) for k, P in prep.items()}  # timing reuses one buffer per case (values accumulate)
    for rep in range(a.reps):
        for (M, EL, name), (f, g4) in fns.items():
            P = prep[(M, EL)]
            key = f"M{M}_EL{EL}_{name}"
            try:
                db = rt.device_bench(f, P["x"], P["w"][g4], shd[(M, EL)], P["aff"], P["tok"], P["trips"],
                                     iters=a.pf_iters, warm=2)
                ms, p90 = db["total_median_ms"], db["p90_ms"]
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                ms, p90 = None, None
                res.setdefault("errors", []).append(f"{key} rep {rep}: {type(e).__name__}: {str(e)[:300]}")
            res["runs"].setdefault(key, []).append(dict(rep=rep, ms=ms, p90_ms=p90))
            print("PREFILL", key, rep, ms, p90, flush=True)
        P19._dump(out, "prefill.json", res)
    summ = {k: P19._stats([r["ms"] for r in v]) for k, v in res["runs"].items()}
    table = {}
    for M, EL, impl in cases:
        b, g = summ.get(f"M{M}_EL{EL}_{impl}"), summ.get(f"M{M}_EL{EL}_{impl}_g4")
        if b and g:
            table[f"M{M}_EL{EL}_{impl}"] = dict(cur=b["median"], g4=g["median"], spread_pct=(b["spread_pct"], g["spread_pct"]),
                                                g4_vs_cur_pct=round(100 * (g["median"] / b["median"] - 1), 2))
    res["summary"], res["table"] = summ, table
    P19._dump(out, "prefill.json", res)
    print("PREFILL_TABLE", json.dumps(table), flush=True)
    return ok_all


# --------------------------------------------------------------------------------------------- simulator


def simulate(a) -> int:
    os.environ.setdefault("NKI_SIMULATOR", "1")
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    from glmflash.neuron.ops import moe
    from glmflash.neuron.tests.test_moe_fp8 import synthetic

    ok = True
    active_source()
    prefill_source()
    # decode below 16 rows: the retained kernel's twin
    for M, kind in ((8, "all9"), (8, "hot"), (12, "partial")):
        x, w, aff = synthetic(M, kind, seed=M * 10 + len(kind))
        base = decode_fn("p13", M)(x, aff, decode_weights(w, "p13"))
        try:
            y = decode_fn("g4s", M)(x, aff, decode_weights(w, "g4s"))
            eq = bool(torch.equal(y.view(torch.int32), base.view(torch.int32)))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            eq = False
            print("SIM decode FAIL", type(e).__name__, str(e)[:800], flush=True)
        print("SIM decode", f"M{M}", kind, "bitwise_vs_p13", eq, "nonzero", bool(torch.count_nonzero(base) > 0), flush=True)
        ok &= eq
    # prefill twins at small M (synthetic experts, production shapes)
    ks = prefill_kernels()
    g = torch.Generator().manual_seed(5)
    for M, el in ((a.sim_pf_M, 9), (a.sim_pf_M, 10)):
        x, w, _ = synthetic(16, "all9", seed=3)
        if el == 10:
            w = dict(w)
            for k in ("w_gu", "w_gu_s", "w_dn", "w_dn_s"):
                w[k] = torch.cat([w[k], w[k][4:5]])
        x = (torch.randn(M, 4096, generator=g) * 0.5).to(torch.bfloat16)
        aff = torch.zeros(M, el)
        for e in range(el):
            rows = torch.rand(M, generator=g) < (0.6 if e == 2 else 0.2)
            aff[rows, e] = torch.rand(int(rows.sum()), generator=g) + 0.1
        sh = torch.randn(M, 4096, generator=g) * 0.05
        tok, trips = moe.prefill_tiles(aff)
        for impl in PREFILL_IMPLS:
            t = time.time()
            try:
                b = prefill_call(ks[impl])(x, prefill_weights(w, False), sh.clone(), aff, tok, trips)
                y = prefill_call(ks[impl + "_g4"])(x, prefill_weights(w, True), sh.clone(), aff, tok, trips)
                eq = bool(torch.equal(y.view(torch.int32), b.view(torch.int32)))
                print("SIM prefill", f"M{M}", f"EL{el}", impl, "bitwise_vs_cur", eq, "routed",
                      bool((b != sh).any()), f"{time.time() - t:.0f} s", flush=True)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                eq = False
                print("SIM prefill", M, el, impl, "FAIL", type(e).__name__, str(e)[:800], flush=True)
            ok &= eq
    print("SIM", "ALL PASS" if ok else "FAILED", flush=True)
    return 0 if ok else 1


# --------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("simulate", "decode", "prefill", "all"))
    ap.add_argument("--M", default="8,16,32,48,64")
    ap.add_argument("--pf-M", default="4096,16384")
    ap.add_argument("--sim-pf-M", type=int, default=300)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--pf-iters", type=int, default=10)
    ap.add_argument("--out-dir", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/moe_gu4k_prefill"))
    a = ap.parse_args()
    torch.set_num_threads(8)
    import torch._dynamo as _dyn

    _dyn.config.cache_size_limit = max(_dyn.config.cache_size_limit, 64)
    if hasattr(_dyn.config, "accumulated_cache_size_limit"):
        _dyn.config.accumulated_cache_size_limit = max(_dyn.config.accumulated_cache_size_limit, 512)
    if a.what == "simulate":
        rc = simulate(a)
        sys.stdout.flush()
        os._exit(rc)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rc = 0
    for what, fn, bit in (("prefill", prefill, 4), ("decode", decode, 2)):
        if a.what in (what, "all"):
            try:
                rc |= 0 if fn(a, out) else bit
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                rc |= bit | 8
    print("PROBE_DONE rc", rc, flush=True)
    sys.stdout.flush()
    os._exit(rc)


if __name__ == "__main__":
    main()

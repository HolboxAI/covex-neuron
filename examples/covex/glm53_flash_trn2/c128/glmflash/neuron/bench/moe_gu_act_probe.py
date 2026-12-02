"""Plan 24 step 1 (kill-first probe): does moving the decode-MoE gate|up block-scale multiply from VectorE to ScalarE
(on plan 19's [128 x 4 KiB] gate|up tiles, every weight DMA on SP) shorten plan 13's slot period? Probe only: no
production kernel, layout, moe.py, engine or self-test change.

Today (plan 13 `_slots2`, gate_up_stt) every (kb, g) gate|up PSUM tile [128, 8 t, Tb] is evacuated by one VectorE
op: kb 0 `tensor_scalar` (acc = pk * col), else the fused `scalar_tensor_tensor` (acc = pk * col + acc), 64 per slot
and program, ~0.35-0.39 us each (plan 12 j23), ~22 us of VectorE per slot. Variant R here: ScalarE
`activation(copy, data=pk[:, g], scale=col)` (fp32 math, no bias) writes the scaled tile to an SBUF staging ring
(kb 0: straight into acc), then ONE VectorE fp32 add per kb over both windows, acc = acc + stg[kb] ([128, 2, 8, Tb],
SBUF only): the same IEEE products, the same adds in the same kb order (x + y == y + x), so bitwise plan 13.

  micro    (a) per-instruction cost on one LNC2 core (slope of the region time between two repeat counts, launch
           overhead cancels): ScalarE activation(copy, scale column) PSUM [128, 8, 16] fp32 -> SBUF fp32, back to back
           into a 4-deep ring (independent), into one tile (WAW), and an in-place SBUF dependent chain; the VectorE
           ops it replaces (fused STT from PSUM, tensor_scalar from PSUM) and the add it adds ([128, 256] SBUF); one
           variant-R kb step (2 ScalarE scales + 1 VectorE add, engines overlapping); ScalarE copy interleaved with
           the SwiGLU's silu (activation-table switches). Kill line: ScalarE > 0.40 us per op back to back.
  insitu   (b) plan 13's production kernel (p13) vs plan 19's 4 KiB-tile twin (gu4k, `moe_gu_stream_probe`) vs the
           twins generated from gu4k's source here (`act_source`): a24 (variant R on every kb, all weight DMAs on
           SP), a24h (R on even kb, fused STT on odd kb), a24q (R on every kb, weight DMAs alternating SP / ACT as
           today), gu4s (no ScalarE scaling, all weight DMAs on SP). Layer 3's critical EP32 rank, M 64 hyb E_L 9 and
           1 (per-slot slope (T9 - T1) / 8) and M 32 stt E_L 9; 3 interleaved repeats; every output BITWISE p13
           (router and hot-expert routing with overflow items, each run twice). Then (--profile) one NTFF device
           profile per form of --prof-forms at M 64 hyb E_L 9 and 1 (per-engine busy per slot = (busy9 - busy1) / 8
           from neuron-explorer's summary), the profiler stopped, and plain timing runs of the profiled forms last.
  simulate the NKI CPU simulator: the variants bitwise p13 on full-size synthetic experts (M 16 / 32 / 64, overflow).

Results -> --out-dir (default $VIBESYS_ARTIFACTS_DIR or ./logs/moe_gu_act): micro.json, insitu.json, profile_*.json.

    python -m glmflash.neuron.bench.moe_gu_act_probe simulate
    python -m glmflash.neuron.bench.moe_gu_act_probe all --reps 3 --profile
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

from glmflash.neuron.bench import moe_gu_stream_probe as P19

# form -> (ACT_NUM, ACT_DEN, weight DMAs on SP only); None: plan 19's forms (p13 production, gu4k tile twin)
# (a24g: variant R with the per-kb add on GpSimd instead of VectorE; GpSimd is ~idle at M <= 32 "stt")
VARIANTS = {"p13": None, "gu4k": None,
            "a24": (1, 1, True), "a24h": (1, 2, True), "a24q": (1, 1, False), "gu4s": (0, 1, True),
            "a24g": (1, 1, True, True)}
FORMS_DEFAULT = ("p13", "gu4k", "a24", "a24h", "a24q", "gu4s")
FORMS = tuple(VARIANTS)  # every form; --forms defaults to FORMS_DEFAULT
NSTG = 4  # staging ring depth ([128, 2, 8, Tb] fp32 each: 1 KiB per partition at Tb 16)

OLD_QUEUES = "    queues = (nisa.engine.sync, nisa.engine.scalar)\n"
NEW_QUEUES = "    queues = (nisa.engine.sync, nisa.engine.sync)  # plan 24 probe: every weight DMA on SP\n"
OLD_ACC = "    acc_gu = [nl.ndarray((PMAX, 2, IL, Tb), dtype=f32, buffer=nl.sbuf) for _ in range(2)]\n"
NEW_ACC = OLD_ACC + "    stg = [nl.ndarray((PMAX, 2, IL, Tb), dtype=f32, buffer=nl.sbuf) for _ in range(NSTG)]  # plan 24\n"
OLD_EVAC = """            refill(kb)
            for g in range(2):
                col = gsc[:, s * GUC + kb * 2 + g:s * GUC + kb * 2 + g + 1]
                if kb == 0:
                    nisa.tensor_scalar(dst=acc[:, g], data=pk[:, g], op0=nl.multiply, operand0=col, engine=vec)
                else:
                    nisa.scalar_tensor_tensor(dst=acc[:, g], data=pk[:, g], op0=nl.multiply, operand0=col,
                                              op1=nl.add, operand1=acc[:, g])
            k += 1
        return k
"""
NEW_EVAC = """            refill(kb)
            if kb % ACT_DEN < ACT_NUM:
                # plan 24 probe, variant R: ScalarE scales each window (fp32 math, no bias) into the staging ring
                # (kb 0: into acc), then one VectorE add over both windows: acc + pk * col, the STT's IEEE ops
                for g in range(2):
                    col = gsc[:, s * GUC + kb * 2 + g:s * GUC + kb * 2 + g + 1]
                    nisa.activation(dst=acc[:, g] if kb == 0 else stg[kb % NSTG][:, g], op=nl.copy, data=pk[:, g],
                                    scale=col)
                if kb > 0:
                    nisa.tensor_tensor(dst=acc.reshape((PMAX, 2 * IL * Tb)), data1=acc.reshape((PMAX, 2 * IL * Tb)),
                                       data2=stg[kb % NSTG].reshape((PMAX, 2 * IL * Tb)), op=nl.add,
                                       engine=gpe if ACT_ADD_GP else vec)
            else:
                for g in range(2):
                    col = gsc[:, s * GUC + kb * 2 + g:s * GUC + kb * 2 + g + 1]
                    if kb == 0:
                        nisa.tensor_scalar(dst=acc[:, g], data=pk[:, g], op0=nl.multiply, operand0=col, engine=vec)
                    else:
                        nisa.scalar_tensor_tensor(dst=acc[:, g], data=pk[:, g], op0=nl.multiply, operand0=col,
                                                  op1=nl.add, operand1=acc[:, g])
            k += 1
        return k
"""


def weight_form(form: str) -> str:
    return form if VARIANTS[form] is None else "gu4k"


def act_source(form: str) -> str:
    """Plan 19's gu4k twin source (`P19.variant_source(2)`) with, inside `_slots2`: the weight DMA queues SP-only (if
    the form says so), the staging ring, and gate_up_stt's evacuation as variant R on the selected kb; the entry
    points renamed `moe_fp8_slots3{,h}_<form>_tkg`. Every replacement must match exactly once."""
    num, den, sp, add_gp = (tuple(VARIANTS[form]) + (False,))[:4]
    src = P19.variant_source(2)
    cut = src.index("def _slots2(")
    head, body = src[:cut], src[cut:]
    reps = [(OLD_ACC, NEW_ACC)]
    if sp:
        reps.append((OLD_QUEUES, NEW_QUEUES))
    if num > 0:
        reps.append((OLD_EVAC, NEW_EVAC))
    for old, new in reps:
        n = body.count(old)
        if n != 1:
            raise RuntimeError(f"act_source({form}): expected one match in _slots2, found {n}: {old[:80]!r}")
        body = body.replace(old, new)
    for name in ("moe_fp8_slots3_gu2_tkg", "moe_fp8_slots3h_gu2_tkg"):
        old = f"def {name}("
        if body.count(old) != 1:
            raise RuntimeError(f"act_source: {old} not found once")
        body = body.replace(old, f"def {name[:-8]}_{form}_tkg(")
    return head + f"\nACT_NUM, ACT_DEN, NSTG, ACT_ADD_GP = {num}, {den}, {NSTG}, {add_gp}  # plan 24 probe ({form})\n\n" + body


_VAR = {}


def act_kernels(form: str) -> dict:
    if form in _VAR:
        return _VAR[form]
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    d = Path(tempfile.mkdtemp(prefix=f"{form}_"))
    path = d / f"moe_fp8_slots_{form}_probe.py"
    path.write_text(act_source(form))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    _VAR[form] = {"stt": wrap_nki(nki.jit(getattr(mod, f"moe_fp8_slots3_{form}_tkg"))),
                  "hyb": wrap_nki(nki.jit(getattr(mod, f"moe_fp8_slots3h_{form}_tkg")))}
    return _VAR[form]


def routed(form: str, variant: str):
    """fn(x, aff, w) -> fp32 [M, H]; w["w_gu"] must hold `P19.relayout_gu(.., 2)` for every form but p13."""
    if VARIANTS[form] is None:
        return P19.routed(form, variant)
    from glmflash.neuron.ops import moe

    kern = act_kernels(form)[variant]

    def f(x, aff, w):
        return kern[moe.KERNEL_PROGS](*moe.slot3_kernel_args(x, aff, w)).sum(0)

    return f


def kernel_weights(w: dict, form: str, el: int | None = None) -> dict:
    return P19.kernel_weights(w, weight_form(form), el)


# --------------------------------------------------------------------------------------------- (a) micro

MOPS = ("act_ring", "act_waw", "act_sbuf_dep", "ve_stt", "ve_ts", "ve_add256", "r_step", "act_silu_mix", "act_silu")


def micro_kernel(x, reps, opsel):
    """x [128, 512] fp32; R = reps.shape[0] repetitions of MOPS[opsel.shape[0] - 1] on [128, 8, 16] fp32 tiles."""
    import nki.isa as nisa
    import nki.language as nl

    R = reps.shape[0]
    op = MOPS[opsel.shape[0] - 1]
    P, F, T = 128, 512, 128
    f32, bf16 = nl.float32, nl.bfloat16
    vec, gpe = nisa.engine.vector, nisa.engine.gpsimd
    out = nl.ndarray((P, F), dtype=f32, buffer=nl.shared_hbm)
    a = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    b = nl.ndarray((P, F), dtype=f32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=x)
    nisa.dma_copy(dst=b, src=x)
    zst = nl.ndarray((P, P), dtype=bf16, buffer=nl.sbuf)
    zmv = nl.ndarray((P, F), dtype=bf16, buffer=nl.sbuf)
    nisa.memset(dst=zst, value=0.0, engine=gpe)
    nisa.memset(dst=zmv, value=0.0, engine=gpe)
    pt = nl.ndarray((P, F), dtype=f32, buffer=nl.psum)
    nisa.nc_matmul(dst=pt, stationary=zst, moving=zmv, accumulate=False)
    ring = [nl.ndarray((P, 2, 8, 16), dtype=f32, buffer=nl.sbuf) for _ in range(4)]
    acc = nl.ndarray((P, 2, 8, 16), dtype=f32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0, engine=gpe)
    for t_ in ring:
        nisa.memset(dst=t_, value=0.0, engine=gpe)
    col = b[:, 0:1]

    def pin(j):  # one [128, 8, 16] window of the PSUM tile
        return pt[:, (j % 4) * T:(j % 4 + 1) * T].reshape((P, 8, 16))

    for r in range(R):
        if op == "act_ring":
            nisa.activation(dst=ring[r % 4][:, r % 2], op=nl.copy, data=pin(r), scale=col)
        elif op == "act_waw":
            nisa.activation(dst=ring[0][:, 0], op=nl.copy, data=pin(0), scale=col)
        elif op == "act_sbuf_dep":
            nisa.activation(dst=ring[0][:, 0], op=nl.copy, data=ring[0][:, 0], scale=col)
        elif op == "ve_stt":
            nisa.scalar_tensor_tensor(dst=acc[:, r % 2], data=pin(r), op0=nl.multiply, operand0=col, op1=nl.add,
                                      operand1=acc[:, r % 2])
        elif op == "ve_ts":
            nisa.tensor_scalar(dst=ring[r % 4][:, r % 2], data=pin(r), op0=nl.multiply, operand0=col, engine=vec)
        elif op == "ve_add256":
            nisa.tensor_tensor(dst=acc.reshape((P, 256)), data1=acc.reshape((P, 256)),
                               data2=ring[r % 4].reshape((P, 256)), op=nl.add, engine=vec)
        elif op == "r_step":  # one variant-R kb: 2 ScalarE scales into the ring + 1 VectorE add of both windows
            for g in range(2):
                nisa.activation(dst=ring[r % 4][:, g], op=nl.copy, data=pin(2 * r + g), scale=col)
            nisa.tensor_tensor(dst=acc.reshape((P, 256)), data1=acc.reshape((P, 256)),
                               data2=ring[r % 4].reshape((P, 256)), op=nl.add, engine=vec)
        elif op == "act_silu_mix":  # copy (scale) then silu on ScalarE: table switches, if any
            nisa.activation(dst=ring[r % 4][:, 0], op=nl.copy, data=pin(r), scale=col)
            nisa.activation(dst=ring[r % 4][:, 1], op=nl.silu, data=ring[(r + 3) % 4][:, 1])
        elif op == "act_silu":
            nisa.activation(dst=ring[r % 4][:, 1], op=nl.silu, data=ring[(r + 3) % 4][:, 1])
    nisa.tensor_tensor(dst=a[:, 0:256], data1=a[:, 0:256], data2=acc.reshape((P, 256)), op=nl.add, engine=vec)
    for j in range(4):
        nisa.tensor_tensor(dst=a[:, 256:512], data1=a[:, 256:512], data2=ring[j].reshape((P, 256)), op=nl.add,
                           engine=vec)
    nisa.dma_copy(dst=out, src=a)
    return out


def micro(a, out: Path) -> int:
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from glmflash.neuron import runtime as rt

    kern = wrap_nki(nki.jit(micro_kernel))
    d = rt.device()
    x = (torch.randn(128, 512, generator=torch.Generator().manual_seed(0)) * 0.01).to(d)
    r1, r2 = 16, 144
    res = dict(r1=r1, r2=r2, iters=a.iters, reps=a.reps, env=rt.env_summary(), ops={})
    fns = {}
    for op in MOPS:
        sel = torch.zeros(MOPS.index(op) + 1, 1).to(d)
        for R in (r1, r2):
            try:
                f = rt.compile(lambda xx, rr, ss: kern(xx, rr, ss))
                rr = torch.zeros(R, 1).to(d)
                rt.wait(f(x, rr, sel))
                fns[(op, R)] = (f, rr, sel)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                res["ops"].setdefault(op, {})["error"] = f"{type(e).__name__}: {str(e)[:800]}"
    for rep in range(a.reps):  # interleaved: every op once per repeat
        for op in MOPS:
            if (op, r1) not in fns or (op, r2) not in fns:
                continue
            ts = {}
            for R in (r1, r2):
                f, rr, sel = fns[(op, R)]
                ts[R] = rt.device_bench(f, x, rr, sel, iters=a.iters, warm=3)["total_median_ms"]
            per = (ts[r2] - ts[r1]) * 1e3 / (r2 - r1)
            res["ops"].setdefault(op, {}).setdefault("per_op_us", []).append(round(per, 4))
            print("MICRO", op, rep, ts[r1], ts[r2], round(per, 4), flush=True)
    for op, v in res["ops"].items():
        if v.get("per_op_us"):
            v["stats"] = P19._stats(v["per_op_us"])
    res["kill_act_back_to_back_gt_0p40us"] = bool(
        res["ops"].get("act_ring", {}).get("stats") and res["ops"]["act_ring"]["stats"]["median"] > 0.40)
    P19._dump(out, "micro.json", res)
    print("MICRO_SUMMARY", json.dumps({op: (v.get("stats") or {}).get("median", v.get("error"))
                                      for op, v in res["ops"].items()}), flush=True)
    return 0


# --------------------------------------------------------------------------------------------- (b) in situ

_NEFFS = []


def _hook_neffs():
    import libtorch_neuronx_lite.compile.native_backend as nb

    orig = nb._resolve_neff

    def rec(artifact):
        r = orig(artifact)
        _NEFFS.append(r[0])
        return r

    nb._resolve_neff = rec


def _profile_one(fn, args, label: str, out: Path, neffs) -> dict:
    """One NTFF device profile of one call (after warm-up) -> neuron-explorer summary-json (per-engine active time),
    plus a parquet ingest for later analysis. The caller stops nothing: start/stop are paired here."""
    from glmflash.neuron import runtime as rt

    for _ in range(3):
        rt.wait(fn(*args))
    pdir = out / f"prof_{label}"
    pdir.mkdir(parents=True, exist_ok=True)
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(pdir), ["system_profile", "device_profile"], [0], None, None)
    try:
        rt.wait(fn(*args))
    finally:
        runtime.stop_profiling()
    sessions = sorted(p for p in pdir.glob("*/*") if p.is_dir())
    for n in dict.fromkeys(neffs):
        shutil.copy(n, sessions[0] / os.path.basename(n))
    r = subprocess.run([rt.EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "summary-json",
                        "--disable-ui", "--force"], capture_output=True, text=True, timeout=1200, cwd=tempfile.mkdtemp())
    (out / f"summary_{label}.json").write_text(r.stdout)
    pq = out / f"parquet_{label}"
    r2 = subprocess.run([rt.EXPLORER, "view", "-d", str(sessions[0]), "--ingest-only", "--data-path", str(pq),
                         "--display-name", label, "--force"], capture_output=True, text=True, timeout=1800,
                        cwd=tempfile.mkdtemp())
    print(f"PROFILE {label} summary rc {r.returncode} ingest rc {r2.returncode} {r.stderr[-300:]} {r2.stderr[-300:]}",
          flush=True)
    shutil.rmtree(pdir, ignore_errors=True)  # keep the outputs small: summary + parquet stay
    eng = {}
    try:
        s = json.loads(r.stdout)
        dp = next(v for k, v in s.items() if k.startswith("device_profile"))
        for e in ("tensor", "vector", "scalar", "gpsimd", "sync"):
            eng[e] = dict(active_us=round(dp[f"{e}_engine_active_time"] * 1e6, 1),
                          n=dp.get(f"{e}_engine_instruction_count"))
        eng["dma_active_us"] = round(dp["dma_active_time"] * 1e6, 1)
        eng["total_us"] = round(dp["total_time"] * 1e6, 1)
    except Exception as e:  # noqa: BLE001
        eng["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    print("PROFILE_ENGINES", label, json.dumps(eng), flush=True)
    return eng


def insitu(a, out: Path) -> int:
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.bench.moe_slots_device import _region, _setup, _summ
    from glmflash.neuron.ops.common import to_device
    from glmflash.service import selftest as ST

    if a.profile:
        _hook_neffs()
    forms = a.forms.split(",")
    assert forms[0] == "p13", "p13 (the production kernel) must be first: every form is checked against it"
    d = rt.device()
    res = dict(iters=a.iters, reps=a.reps, forms=forms, env=rt.env_summary(), checks=[], runs={})
    ok_all = True
    cfgs = [(64, "hyb", 9), (64, "hyb", 1), (32, "stt", 9)]
    data, fns, neffs = {}, {}, {}
    for M in sorted({c[0] for c in cfgs}, reverse=True):
        x, w, aff, rank = _setup(M)
        EL = w["w_gu"].shape[0]
        hot = ST.hot_affinities(M, EL, seed=M + 4)
        els = sorted({c[2] for c in cfgs if c[0] == M})
        data[M] = dict(x=x.to(d), rank=rank, w={},
                       aff={el: aff[:, :el].contiguous().to(d) for el in els},
                       hot={el: hot[:, :el].contiguous().to(d) for el in els})
        for wf in sorted({weight_form(f) for f in forms}):
            for el in els:
                data[M]["w"][(wf, el)] = to_device(kernel_weights(w, wf, el), d)
        res.setdefault("ranks", {})[M] = dict(rank=rank, max_rows=int((aff != 0).sum(0).max()),
                                             active=int((aff != 0).any(0).sum()))
        del w

    def W(M, f, el):
        return data[M]["w"][(weight_form(f), el)]

    for M, v, el in cfgs:
        for f in forms:
            t = time.time()
            n0 = len(_NEFFS)
            try:
                fns[(M, v, el, f)] = rt.compile(_region(routed(f, v)))
                rt.wait(fns[(M, v, el, f)](data[M]["x"], data[M]["aff"][el], W(M, f, el)))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                res["checks"].append(dict(M=M, variant=v, EL=el, form=f, ok=False, stage="compile",
                                          error=f"{type(e).__name__}: {str(e)[:1500]}"))
                ok_all = False
                fns.pop((M, v, el, f), None)
                print(f"INSITU compile FAIL M{M} {v} EL{el} {f}: {type(e).__name__}: {str(e)[:600]}", flush=True)
                continue
            neffs[(M, v, el, f)] = list(_NEFFS[n0:])
            print(f"INSITU compiled M{M} {v} EL{el} {f} in {time.time() - t:.0f} s", flush=True)
    # correctness: every form bitwise the production kernel (router; hot expert with overflow items), each twice
    for M, v, el in cfgs:
        D = data[M]
        for case in ("router", "hot"):
            aff = (D["aff"] if case == "router" else D["hot"])[el]
            ys = {}
            for f in forms:
                fn = fns.get((M, v, el, f))
                if fn is None:
                    continue
                try:
                    ys[f] = (fn(D["x"], aff, W(M, f, el)).cpu(), fn(D["x"], aff, W(M, f, el)).cpu())
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    res["checks"].append(dict(M=M, variant=v, EL=el, case=case, form=f, ok=False,
                                              error=f"{type(e).__name__}: {str(e)[:600]}"))
                    ok_all = False
            for f in forms[1:]:
                if f not in ys or "p13" not in ys:
                    continue
                base, y = ys["p13"], ys[f]
                diff = (y[0].double() - base[0].double()).abs()
                rec = dict(M=M, variant=v, EL=el, case=case, form=f,
                           overflow=bool(int((aff != 0).sum(0).max()) > 16),
                           bitwise_vs_p13=bool(torch.equal(y[0].view(torch.int32), base[0].view(torch.int32))),
                           n_bits_differ=int((y[0].view(torch.int32) != base[0].view(torch.int32)).sum()),
                           max_rel_vs_p13=float(diff.max() / base[0].double().abs().max().clamp_min(1e-30)),
                           deterministic=bool(torch.equal(y[0], y[1]) and torch.equal(base[0], base[1])),
                           nonzero=bool(torch.count_nonzero(base[0]) > 0))
                rec["ok"] = rec["bitwise_vs_p13"] and rec["deterministic"] and rec["nonzero"]
                if not rec["ok"]:
                    rec.update(y=_summ(y[0]), p13=_summ(base[0]))
                ok_all &= rec["ok"]
                res["checks"].append(rec)
                print("INSITU_CHECK", "PASS" if rec["ok"] else "FAIL", json.dumps(rec), flush=True)
    res["checks_ok"] = ok_all
    P19._dump(out, "insitu.json", res)

    def bench_all(rep, tag="runs"):
        for M, v, el in cfgs:
            D = data[M]
            for f in forms:
                if (M, v, el, f) not in fns:
                    continue
                key = f"M{M}_{v}_EL{el}_{f}"
                try:
                    ms, p90 = P19._bench(fns[(M, v, el, f)], (D["x"], D["aff"][el], W(M, f, el)), a.iters)
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    ms, p90 = None, None
                    res.setdefault("errors", []).append(f"{key} rep {rep}: {type(e).__name__}: {str(e)[:400]}")
                res.setdefault(tag, {}).setdefault(key, []).append(dict(rep=rep, ms=ms, p90_ms=p90))
                print("INSITU" if tag == "runs" else "INSITU_AFTER_PROFILE", key, rep, ms, p90, flush=True)

    for rep in range(a.reps):  # interleaved repeats, router routing
        bench_all(rep)
        P19._dump(out, "insitu.json", res)

    def summarize(tag):
        runs = res.get(tag, {})
        calls = {k: P19._stats([r["ms"] for r in v]) for k, v in runs.items()}
        per_slot = {}
        for f in forms:
            r9, r1 = runs.get(f"M64_hyb_EL9_{f}"), runs.get(f"M64_hyb_EL1_{f}")
            if r9 and r1:
                per_slot[f] = P19._stats([None if b["ms"] is None or c["ms"] is None else (b["ms"] - c["ms"]) / 8 * 1e3
                                          for b, c in zip(r9, r1)])
        for f in forms[1:]:
            for base in ("p13", "gu4k"):
                if per_slot.get(f) and per_slot.get(base) and f != base:
                    per_slot[f][f"vs_{base}_pct"] = round(100 * (per_slot[f]["median"] / per_slot[base]["median"] - 1), 2)
                for M, v in ((64, "hyb"), (32, "stt")):
                    a9, b9 = calls.get(f"M{M}_{v}_EL9_{f}"), calls.get(f"M{M}_{v}_EL9_{base}")
                    if a9 and b9 and f != base:
                        a9[f"vs_{base}_pct"] = round(100 * (a9["median"] / b9["median"] - 1), 2)
        return calls, per_slot

    calls, per_slot = summarize("runs")
    res["summary"], res["per_slot_us_M64_hyb"] = calls, per_slot
    P19._dump(out, "insitu.json", res)
    print("INSITU_SUMMARY", json.dumps(dict(calls=calls, per_slot_us_M64_hyb=per_slot)), flush=True)

    if a.profile:
        prof = {}
        for f in a.prof_forms.split(","):
            for el in (9, 1):
                key = (64, "hyb", el, f)
                if key not in fns:
                    continue
                D = data[64]
                try:
                    prof[f"{f}_EL{el}"] = _profile_one(fns[key], (D["x"], D["aff"][el], W(64, f, el)),
                                                       f"M64_hyb_EL{el}_{f}", out, neffs.get(key, []))
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    prof[f"{f}_EL{el}"] = dict(error=f"{type(e).__name__}: {str(e)[:600]}")
            p9, p1 = prof.get(f"{f}_EL9", {}), prof.get(f"{f}_EL1", {})
            try:
                prof[f"{f}_per_slot_busy_us"] = {e: round((p9[e]["active_us"] - p1[e]["active_us"]) / 8, 2)
                                                 for e in ("tensor", "vector", "scalar", "gpsimd", "sync")}
                prof[f"{f}_per_slot_busy_us"]["dma_active"] = round((p9["dma_active_us"] - p1["dma_active_us"]) / 8, 2)
                prof[f"{f}_per_slot_busy_us"]["total"] = round((p9["total_us"] - p1["total_us"]) / 8, 2)
            except Exception as e:  # noqa: BLE001
                prof[f"{f}_per_slot_busy_us"] = dict(error=f"{type(e).__name__}: {e}")
            print("PROFILE_PER_SLOT", f, json.dumps(prof[f"{f}_per_slot_busy_us"]), flush=True)
        res["profile"] = prof
        # profiler stopped (each start is paired with a stop): plain, unprofiled runs on the profiled core last
        for rep in range(2):
            bench_all(rep, tag="after_profile")
        res["after_profile_summary"] = summarize("after_profile")
        P19._dump(out, "insitu.json", res)
        print("AFTER_PROFILE_SUMMARY", json.dumps(res["after_profile_summary"]), flush=True)
    return 0 if ok_all else 1


# --------------------------------------------------------------------------------------------- simulator


def simulate(a) -> int:
    os.environ.setdefault("NKI_SIMULATOR", "1")
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    from glmflash.neuron.ops import moe
    from glmflash.neuron.tests.test_moe_fp8 import synthetic

    ok = True
    for f in FORMS:
        if VARIANTS[f] is not None:
            act_source(f)  # every replacement matches once
    forms = [f for f in a.forms.split(",") if f != "p13"]
    for c in a.sim_cases.split(","):
        M, kind, el = c.split(":")
        M, el = int(M), int(el)
        x, w, aff = synthetic(M, kind, seed=M * 10 + len(kind))
        aff = aff[:, :el].contiguous()
        v = "hyb" if M > 32 else "stt"
        t = time.time()
        base = routed("p13", v)(x, aff, kernel_weights(w, "p13", el))
        t_base = time.time() - t
        for f in forms:
            t = time.time()
            try:
                y = routed(f, v)(x, aff, kernel_weights(w, f, el))
                eq = bool(torch.equal(y.view(torch.int32), base.view(torch.int32)))
                rel = float((y.double() - base.double()).abs().max() / base.double().abs().max().clamp_min(1e-30))
                print("SIM insitu", f"M{M}", kind, f"EL{el}", v, f, "bitwise_vs_p13", eq, "max_rel", f"{rel:.3g}",
                      "overflow", bool(int((aff != 0).sum(0).max()) > moe.item_rows(M)),
                      "nonzero", bool(torch.count_nonzero(base) > 0), f"{t_base:.0f}+{time.time() - t:.0f} s",
                      flush=True)
                ok &= eq
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                print("SIM insitu", M, kind, el, f, "FAIL", type(e).__name__, str(e)[:800], flush=True)
                ok = False
    print("SIM", "ALL PASS" if ok else "FAILED", flush=True)
    return 0 if ok else 1


def sim_micro(a) -> int:
    """The micro kernel's ops traced in the NKI simulator (API / shapes only)."""
    os.environ.setdefault("NKI_SIMULATOR", "1")
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    kern = wrap_nki(nki.jit(micro_kernel))
    ok = True
    x = torch.randn(128, 512) * 0.01
    for op in MOPS:
        try:
            o = kern(x, torch.zeros(3, 1), torch.zeros(MOPS.index(op) + 1, 1))
            print("SIM micro", op, tuple(o.shape), "finite", bool(torch.isfinite(o).all()), flush=True)
            ok &= bool(torch.isfinite(o).all())
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            print("SIM micro", op, "FAIL", type(e).__name__, str(e)[:800], flush=True)
            ok = False
    return 0 if ok else 1


# --------------------------------------------------------------------------------------------- neuronx-cc + BIRSim


def birsim_child(M: int, kind: str, form: str, outdir: str) -> int:
    """neuronx-cc NEFF + BIRSim (+ perf-sim) of `form` on the synthetic inputs (seed 7), as plan 19's birsim_child."""
    import glob
    import inspect
    from dataclasses import replace

    import ml_dtypes
    import numpy as np
    from nki.compiler.driver import _compile_bir_to_neff
    from nki.framework.compiled import CompileKernel, compile_kernel_to_nir

    from glmflash.neuron.ops import moe
    from glmflash.neuron.ops import moe_fp8_slots_nki as K
    from glmflash.neuron.tests.test_moe_fp8 import synthetic

    x, w, aff = synthetic(M, kind, seed=7)
    v = "hyb" if M > 32 else "stt"
    args = moe.slot3_kernel_args(x, aff, kernel_weights(w, form))
    h = "h" if v == "hyb" else ""
    if form == "p13":
        fn = getattr(K, f"moe_fp8_slots3{h}_tkg")
    elif form == "gu4k":
        P19.variant_kernels(2)
        fn = getattr(sys.modules["moe_fp8_slots_gu2_probe"], f"moe_fp8_slots3{h}_gu2_tkg")
    else:
        act_kernels(form)
        fn = getattr(sys.modules[f"moe_fp8_slots_{form}_probe"], f"moe_fp8_slots3{h}_{form}_tkg")

    def conv(t):
        if t.dtype == torch.bfloat16:
            return t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if t.dtype == torch.float8_e4m3fn:
            return t.contiguous().view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3)
        return t.contiguous().numpy()

    ins = {nm: conv(t) for nm, t in zip(inspect.signature(fn).parameters, args)}
    art = tempfile.mkdtemp(prefix=f"neff_{form}_M{M}_")
    os.chdir(art)
    k = CompileKernel(func=fn, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
    opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"),
                   neuronx_cc_backend_opts=("--enable-perf-sim",))
    t0 = time.time()
    nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                                enable_cache=False)
    compiled = _compile_bir_to_neff(nir, opts, ins)
    parts = torch.from_numpy(np.asarray(compiled.birsim_outputs[0], dtype=np.float32))
    y = parts.reshape(-1, M, P19.H).sum(0)
    np.save(os.path.join(outdir, f"y_{form}_M{M}_{kind}.npy"), y.contiguous().numpy())
    perf = {}
    for f in sorted(glob.glob(os.path.join(art, "perf_sim.nc00_*.json"))):
        ev = json.load(open(f))["engine_events"]
        ts = [(e["start_ts"], e["start_ts"] + e["duration_ns"]) for vv in ev.values() for e in vv]
        if ts:
            perf[os.path.basename(f)] = dict(span_us=round((max(b for _, b in ts) - min(a for a, _ in ts)) / 1e3, 1),
                                             busy_us={n: round(sum(e["duration_ns"] for e in vv) / 1e3, 1)
                                                      for n, vv in ev.items()})
    print("RESULT", json.dumps(dict(M=M, routing=kind, form=form, compile_s=round(time.time() - t0, 1),
                                    perf_sim=perf, neff_bytes=os.path.getsize(opts.output_path))), flush=True)
    return 0


def birsim(a) -> int:
    """Every form of --forms through neuronx-cc + BIRSim at a.birsim_cases; each must equal p13 bitwise."""
    import numpy as np

    out = Path(tempfile.mkdtemp(prefix="act_birsim_"))
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(out))
    env.pop("NKI_SIMULATOR", None)
    forms = a.forms.split(",")
    ok = True
    for case in a.birsim_cases.split(","):
        M, kind = int(case.split(":")[0]), case.split(":")[1]
        procs = {f: subprocess.Popen([sys.executable, "-m", "glmflash.neuron.bench.moe_gu_act_probe", "birsim-child",
                                      "--child", f"{M}:{kind}:{f}:{out}"], env=env, cwd=str(out),
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for f in forms}
        for f, p in procs.items():
            o, e = p.communicate(timeout=3000)
            res = [ln for ln in o.splitlines() if ln.startswith("RESULT")]
            print("BIRSIM", f"M{M}", kind, f, res[-1] if res else f"FAIL rc {p.returncode}\n{o[-2000:]}\n{e[-4000:]}",
                  flush=True)
            ok &= p.returncode == 0 and bool(res)
        ys = {f: np.load(out / f"y_{f}_M{M}_{kind}.npy") for f in forms if (out / f"y_{f}_M{M}_{kind}.npy").exists()}
        for f in forms[1:]:
            eq = f in ys and "p13" in ys and np.array_equal(ys[f].view(np.int32), ys["p13"].view(np.int32))
            print("BIRSIM", f"M{M}", kind, f, "bitwise_vs_p13", eq, flush=True)
            ok &= eq
    print("BIRSIM", "ALL PASS" if ok else "FAILED", flush=True)
    return 0 if ok else 1


# --------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("simulate", "sim-micro", "birsim", "birsim-child", "micro", "insitu", "all"))
    ap.add_argument("--birsim-cases", default="64:all9,32:hot")
    ap.add_argument("--child", default="")
    ap.add_argument("--forms", default=",".join(FORMS_DEFAULT))
    ap.add_argument("--prof-forms", default="gu4k,a24")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--sim-cases", default="64:all9:9,64:hot:9,32:partial:9,16:all9:9,64:all9:1")
    ap.add_argument("--out-dir", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/moe_gu_act"))
    a = ap.parse_args()
    torch.set_num_threads(8)
    import torch._dynamo as _dyn  # noqa: F401
    # many regions share one wrapper code object (18 in situ, 18 micro): keep dynamo from falling back to eager
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = max(torch._dynamo.config.accumulated_cache_size_limit, 512)
    if a.what in ("simulate", "sim-micro", "birsim", "birsim-child"):
        if a.what == "birsim-child":
            M, kind, form, outdir = a.child.split(":", 3)
            rc = birsim_child(int(M), kind, form, outdir)
        else:
            rc = dict(simulate=simulate, birsim=birsim)[a.what](a) if a.what != "sim-micro" else sim_micro(a)
        sys.stdout.flush()
        os._exit(rc)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rc = 0
    if a.what in ("micro", "all"):
        try:
            rc |= micro(a, out)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            rc |= 2
    if a.what in ("insitu", "all"):
        try:
            rc |= insitu(a, out)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            rc |= 4
    print("PROBE_DONE rc", rc, flush=True)
    sys.stdout.flush()
    os._exit(rc)


if __name__ == "__main__":
    main()

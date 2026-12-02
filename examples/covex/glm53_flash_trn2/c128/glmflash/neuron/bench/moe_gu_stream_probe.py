"""Plan 19 step 1 (kill-first probe): would a load-time relayout of the local experts' FP8 gate|up into contiguous
[128 x 4 KiB] runs make plan 13's decode-MoE weight stream >= 10% faster per slot, and is there HBM room for a
decode-only copy? Probe only: no production kernel, layout, moe.py, engine or self-test change.

Today (plan 13, `moe_fp8_slots_nki._slots2`, glue=True) every slot and LNC program streams 12.58 MB: gate|up as 64
DMAs [128 partitions x 1 KiB] (partition stride 4 KiB: the input-major [H, 2I] rows, this program's I-half of gate,
then of up), down as 8 DMAs [128 x 4 KiB] (already contiguous), alternating the SP / ACT HWDGE queues, the gate|up
buffer refilled block row by block row with the next slot's as soon as the current slot's matmuls of that row are
issued, the down double-buffered by slot parity.

Forms (`RUNS`: kb rows per gate|up tile; the down DMAs are the same in every form):
  p13   today's form: [128 x 1 KiB] per (kb, gate|up), 64 per slot and program.
  gu2k  a relayout to [128 x 2 KiB] tiles: one kb row of this program (gate | up) per partition, 32 per slot.
  gu4k  a relayout to [128 x 4 KiB] tiles: two kb rows per partition, 16 per slot (the plan's form).
`relayout_gu(w_gu, R)` is the bijection (same FP8 bytes, the block scales unchanged): program p's tile j holds, on
partition k, the bytes of kb rows j R .. j R + R - 1, row k of the block, gate then up, this program's I-half.

  stream   (A) pure-DMA kernels that issue exactly the slot kernel's weight DMAs (same buffers, queues, refill order
           and WAR dependencies; one [128 x 128] x [128 x 1] matmul consumes each 1 KiB unit, so every form has the
           same compute) over 1 and 9 static slots; per-slot time = (t9 - t1) / 8.
  insitu   (B) plan 13's production kernel (`moe.routed_fp8_slots3`) vs the same kernel source with ONLY its gate|up
           DMAs replaced by the tile form (static slots and the overflow loop; generated at runtime from
           ops/moe_fp8_slots_nki.py by exact text replacement, `variant_source`), on layer 3's critical EP32 rank
           (real FP8 experts, real router routing), at M 64 ("hyb", the dispatch above 32 rows) with E_L 9 and E_L 1
           (per-slot time in situ = (T9 - T1) / 8: the kernel's own queue depth, compute coupling and tail) and at
           M 32 ("stt") with E_L 9. Every variant output must equal the production kernel's BITWISE (router routing
           and a hot expert with overflow items, each run twice).
  hbm      (C) the per-rank device memory of the service: the driver's per-core sysfs counters
           (/sys/devices/virtual/neuron_device/neuron*/neuron_core*/stats/memory_usage/device_mem, peak since the
           driver load, per category), per LNC2 rank (two physical cores); plus, last, a capacity probe in a
           subprocess that allocates 256 MiB device tensors on this job's core until the runtime refuses.
  simulate the NKI CPU simulator: relayout bijection; the stream kernels at small shapes; the in-situ variants
           bitwise the production kernel on full-size synthetic experts (M 16 / 32 / 64, E_L 9 and 1, overflow).

Results -> --out-dir (default $VIBESYS_ARTIFACTS_DIR or ./logs/moe_gu_probe): stream.json, insitu.json, hbm.json.
Interleaved repeats: every repeat times every configuration once, in a fixed order, before the next repeat.

    python -m glmflash.neuron.bench.moe_gu_stream_probe simulate
    python -m glmflash.neuron.bench.moe_gu_stream_probe all --reps 3
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch

P = 128
H, I = 4096, 2048
NPROG = 2
RUNS = {"p13": 0, "gu2k": 1, "gu4k": 2}  # kb rows per gate|up tile (0: today's per-(kb, g) 1 KiB DMAs)
FORMS = tuple(RUNS)
SRC = Path(__file__).resolve().parents[1] / "ops" / "moe_fp8_slots_nki.py"


# --------------------------------------------------------------------------------------------- the relayout


def relayout_gu(w_gu: torch.Tensor, R: int, nprog: int = NPROG) -> torch.Tensor:
    """[E, H, 2I] input-major gate|up (cols 0..I-1 gate^T, I..2I-1 up^T) -> the same shape with the bytes permuted:
    flat per expert [p, j, k, kk, g, i] = old[(j R + kk) 128 + k, g I + p Ih + i] (Ih = I / nprog). A pure
    permutation of whole 1 KiB runs: the FP8 bytes and the 128x128 block scales are unchanged."""
    if R == 0:
        return w_gu
    E, h, i2 = w_gu.shape
    i = i2 // 2
    ih, kb = i // nprog, h // P
    assert kb % R == 0 and i % (P * nprog) == 0, (h, i2, R, nprog)
    u = w_gu.view(torch.uint8)
    v = u.reshape(E, kb // R, R, P, 2, nprog, ih).permute(0, 5, 1, 3, 2, 4, 6).contiguous()
    return v.reshape(E, h, i2).view(w_gu.dtype)


def unrelayout_gu(w_new: torch.Tensor, R: int, nprog: int = NPROG) -> torch.Tensor:
    if R == 0:
        return w_new
    E, h, i2 = w_new.shape
    i = i2 // 2
    ih, kb = i // nprog, h // P
    u = w_new.view(torch.uint8)
    v = u.reshape(E, nprog, kb // R, P, R, 2, ih).permute(0, 2, 4, 3, 5, 1, 6).contiguous()
    return v.reshape(E, h, i2).view(w_new.dtype)


# --------------------------------------------------------------------------------------------- (B) kernel variants

# plan 13's static gate|up DMAs (in `_slots2`) and the overflow loop's runtime-offset gate|up DMAs, verbatim
OLD_STATIC = """    def load_gu_row_static(s, kb):
        for g in range(2):
            nisa.dma_copy(dst=gu_w[:, kb, g, :],
                          src=wg.ap(pattern=[[I2, PMAX], [1, Ih]], offset=s * H * I2 + kb * PMAX * I2 + g * I + p * Ih),
                          dge_mode=hw, engine=queues[(2 * kb + g) % 2])
"""
NEW_STATIC = """    GU_RUN = GU_R * 2 * Ih  # plan 19 probe: bytes per partition of one gate|up tile (GU_R kb rows, gate | up)
    kernel_assert(KB % GU_R == 0, f"KB {KB} % GU_R {GU_R}")

    def load_gu_row_static(s, kb):
        if (kb + 1) % GU_R == 0:  # tile j = kb rows kb+1-GU_R .. kb, issued once the last of them is consumed
            j = kb // GU_R
            nisa.dma_copy(dst=gu_w.ap(pattern=[[KB * 2 * Ih, PMAX], [1, GU_RUN]], offset=j * GU_RUN),
                          src=wg.ap(pattern=[[GU_RUN, PMAX], [1, GU_RUN]],
                                    offset=s * H * I2 + p * (H * I2 // nprog) + j * PMAX * GU_RUN),
                          dge_mode=hw, engine=queues[j % 2])
"""
OLD_OVF = """            for kb in range(KB):
                for g in range(2):
                    nisa.dma_copy(dst=gu_w[:, kb, g, :],
                                  src=wg.ap(pattern=[[I2, PMAX], [1, Ih]], offset=kb * PMAX * I2 + g * I + p * Ih,
                                            scalar_offset=eid, indirect_dim=0),
                                  dge_mode=hw, engine=queues[(2 * kb + g) % 2])
"""
NEW_OVF = """            for j in range(KB // GU_R):
                nisa.dma_copy(dst=gu_w.ap(pattern=[[KB * 2 * Ih, PMAX], [1, GU_RUN]], offset=j * GU_RUN),
                              src=wg.ap(pattern=[[GU_RUN, PMAX], [1, GU_RUN]],
                                        offset=p * (H * I2 // nprog) + j * PMAX * GU_RUN,
                                        scalar_offset=eid, indirect_dim=0),
                              dge_mode=hw, engine=queues[j % 2])
"""


def variant_source(R: int) -> str:
    """ops/moe_fp8_slots_nki.py with `_slots2`'s gate|up DMAs (static and overflow) reading R-row tiles of the
    relaid w_gu, and the plan-13 entry points renamed (nki.jit caches kernels by function name). Every replacement
    must match exactly once inside `_slots2`; nothing else changes."""
    src = SRC.read_text()
    cut = src.index("def _slots2(")
    head, body = src[:cut], src[cut:]
    for old, new in ((OLD_STATIC, NEW_STATIC), (OLD_OVF, NEW_OVF)):
        n = body.count(old)
        if n != 1:
            raise RuntimeError(f"variant_source: expected one match in _slots2, found {n}: {old[:80]!r}")
        body = body.replace(old, new)
    for name in ("moe_fp8_slots3_tkg", "moe_fp8_slots3h_tkg"):
        old = f"def {name}("
        if body.count(old) != 1:
            raise RuntimeError(f"variant_source: {old} not found once")
        body = body.replace(old, f"def {name[:-4]}_gu{R}_tkg(")
    return head + f"\nGU_R = {R}  # plan 19 probe: kb rows per gate|up tile\n\n" + body


_VAR = {}


def variant_kernels(R: int) -> dict:
    """{"stt": kernel, "hyb": kernel} of the R-row tile form, generated into a temp module (so nki.jit can read its
    source) and wrapped as moe.py wraps the production kernels."""
    if R in _VAR:
        return _VAR[R]
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    d = Path(tempfile.mkdtemp(prefix=f"gu{R}_"))
    path = d / f"moe_fp8_slots_gu{R}_probe.py"
    path.write_text(variant_source(R))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    _VAR[R] = {"stt": wrap_nki(nki.jit(getattr(mod, f"moe_fp8_slots3_gu{R}_tkg"))),
               "hyb": wrap_nki(nki.jit(getattr(mod, f"moe_fp8_slots3h_gu{R}_tkg")))}
    return _VAR[R]


def routed(form: str, variant: str):
    """fn(x, aff, w) -> fp32 [M, H]: the production plan-13 call for p13, else the tile-form twin (w["w_gu"] must
    then hold `relayout_gu(.., RUNS[form])`)."""
    from glmflash.neuron.ops import moe

    if RUNS[form] == 0:
        return lambda x, aff, w: moe.routed_fp8_slots3(x, aff, w, variant)
    kern = variant_kernels(RUNS[form])[variant]

    def f(x, aff, w):
        return kern[moe.KERNEL_PROGS](*moe.slot3_kernel_args(x, aff, w)).sum(0)

    return f


def kernel_weights(w: dict, form: str, el: int | None = None) -> dict:
    """The four tensors the slot kernel reads, for `form` (gate|up relaid) and the first `el` slots."""
    keys = ("w_gu", "w_gu_sc", "w_dn", "w_dn_sc")
    out = {k: (w[k] if el is None else w[k][:el]).contiguous() for k in keys}
    out["w_gu"] = relayout_gu(out["w_gu"], RUNS[form])
    return out


# --------------------------------------------------------------------------------------------- (A) stream kernels


def make_stream_kernel(name: str, form: str, nslots: int, h: int = H, i: int = I):
    """A pure-DMA kernel that streams `nslots` static slots of [E, H*2I] / [E, I*H] FP8 tables exactly as the slot
    kernel issues them (gate|up in `form`), one tiny matmul per 1 KiB unit keeping every DMA alive."""
    import nki.isa as nisa
    import nki.language as nl

    R = RUNS[form]
    ih = i // NPROG
    kb_n, ibh, i2 = h // P, ih // P, 2 * i
    run = R * 2 * ih
    gu_half = h * i2 // NPROG
    assert R == 0 or kb_n % R == 0

    def kern(wg_in, wd_in):
        p = nl.program_id(0) if nl.program_ndim() else 0
        fp8 = nl.float8_e4m3
        wg = wg_in if wg_in.dtype == fp8 else wg_in.view(fp8)
        wd = wd_in if wd_in.dtype == fp8 else wd_in.view(fp8)
        hw = nisa.dge_mode.hwdge
        queues = (nisa.engine.sync, nisa.engine.scalar)
        gu_w = nl.ndarray((P, kb_n, 2, ih), dtype=fp8, buffer=nl.sbuf)
        dn_w = [nl.ndarray((P, ibh, h), dtype=fp8, buffer=nl.sbuf) for _ in range(2)]
        ones = nl.ndarray((P, 1), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.memset(dst=ones, value=1.0)
        ncol = 2 * kb_n + ibh
        ps = nl.ndarray((P, ncol), dtype=nl.float32, buffer=nl.psum)
        out = nl.ndarray((NPROG * P, ncol), dtype=nl.float32, buffer=nl.shared_hbm)

        def load_gu(s, kb):
            if R == 0:
                for g in range(2):
                    nisa.dma_copy(dst=gu_w[:, kb, g, :],
                                  src=wg.ap(pattern=[[i2, P], [1, ih]], offset=s * h * i2 + kb * P * i2 + g * i + p * ih),
                                  dge_mode=hw, engine=queues[(2 * kb + g) % 2])
            elif (kb + 1) % R == 0:
                j = kb // R
                nisa.dma_copy(dst=gu_w.ap(pattern=[[kb_n * 2 * ih, P], [1, run]], offset=j * run),
                              src=wg.ap(pattern=[[run, P], [1, run]], offset=s * h * i2 + p * gu_half + j * P * run),
                              dge_mode=hw, engine=queues[j % 2])

        def load_dn(s):
            for ib in range(ibh):
                nisa.dma_copy(dst=dn_w[s % 2][:, ib, :],
                              src=wd.ap(pattern=[[h, P], [1, h]], offset=s * i * h + (p * ih + ib * P) * h),
                              dge_mode=hw, engine=queues[ib % 2])

        def use(col, stat, s):
            nisa.nc_matmul(dst=ps[:, col:col + 1], stationary=stat, moving=ones, accumulate=(s > 0))

        for kb in range(kb_n):
            load_gu(0, kb)
        load_dn(0)
        for s in range(nslots + 1):  # the slot kernel's order: gate|up(s) + refill s+1, down(s-1), down weights s+1
            if s < nslots:
                for kb in range(kb_n):
                    for g in range(2):
                        use(2 * kb + g, gu_w[:, kb, g, 0:P], s)
                    if s + 1 < nslots:
                        load_gu(s + 1, kb)
            if s >= 1:
                for ib in range(ibh):
                    use(2 * kb_n + ib, dn_w[(s - 1) % 2][:, ib, 0:P], s - 1)
            if s + 1 < nslots:
                load_dn(s + 1)
        res = nl.ndarray((P, ncol), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=res, src=ps, engine=nisa.engine.vector)
        nisa.dma_copy(dst=out.ap(pattern=[[ncol, P], [1, ncol]], offset=p * P * ncol), src=res)
        return out

    kern.__name__ = kern.__qualname__ = name  # nki.jit caches by function name
    return kern


# --------------------------------------------------------------------------------------------- helpers


def _stats(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    med = statistics.median(v)
    return dict(values=[round(x, 5) for x in v], median=round(med, 5), min=round(min(v), 5), max=round(max(v), 5),
                spread_pct=round(100 * (max(v) - min(v)) / med, 2) if med else None)


def _bench(fn, args, iters):
    from glmflash.neuron import runtime as rt

    b = rt.device_bench(fn, *args, iters=iters, warm=5)
    return b["total_median_ms"], b["p90_ms"]


def _dump(out: Path, name: str, obj):
    (out / name).write_text(json.dumps(obj, indent=1, default=str))


# --------------------------------------------------------------------------------------------- (A) stream


def stream(a, out: Path) -> int:
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from glmflash.neuron import runtime as rt

    d = rt.device()
    E = 9
    wg = (torch.arange(E * H * 2 * I, dtype=torch.int64) % 113).to(torch.uint8).view(torch.float8_e4m3fn)
    wg = wg.reshape(E, H * 2 * I).to(d)
    wd = (torch.arange(E * I * H, dtype=torch.int64) % 109).to(torch.uint8).view(torch.float8_e4m3fn)
    wd = wd.reshape(E, I * H).to(d)
    cfg = [(f, n) for f in FORMS for n in (1, 9)]
    fns = {}
    for f, n in cfg:
        k = wrap_nki(nki.jit(make_stream_kernel(f"gu_stream_{f}_s{n}", f, n)))
        fns[(f, n)] = rt.compile(lambda a_, b_, k=k: k[NPROG](a_, b_))
        t = time.time()
        rt.wait(fns[(f, n)](wg, wd))
        print(f"STREAM compiled {f} s{n} in {time.time() - t:.0f} s", flush=True)
    res = dict(bytes_per_slot_and_program=H * 2 * I // NPROG + I * H // NPROG, iters=a.iters, reps=a.reps,
               env=rt.env_summary(), runs={})
    for rep in range(a.reps):
        for f, n in cfg:
            try:
                ms, p90 = _bench(fns[(f, n)], (wg, wd), a.iters)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                ms, p90 = None, None
                res.setdefault("errors", []).append(f"{f} s{n} rep {rep}: {type(e).__name__}: {str(e)[:400]}")
            res["runs"].setdefault(f"{f}_s{n}", []).append(dict(rep=rep, ms=ms, p90_ms=p90))
            print("STREAM", f, n, rep, ms, p90, flush=True)
        _dump(out, "stream.json", res)
    summ = {}
    for f in FORMS:
        per = []
        for r1, r9 in zip(res["runs"][f"{f}_s1"], res["runs"][f"{f}_s9"]):
            per.append(None if r1["ms"] is None or r9["ms"] is None else (r9["ms"] - r1["ms"]) / 8 * 1e3)
        s = _stats(per)
        summ[f] = dict(per_slot_us=s, s9_ms=_stats([r["ms"] for r in res["runs"][f"{f}_s9"]]),
                       s1_ms=_stats([r["ms"] for r in res["runs"][f"{f}_s1"]]))
        if s:
            summ[f]["gbps_per_physical_core"] = round(res["bytes_per_slot_and_program"] / (s["median"] * 1e-6) / 1e9, 1)
    for f in FORMS[1:]:
        if summ[f]["per_slot_us"] and summ["p13"]["per_slot_us"]:
            summ[f]["faster_than_p13_pct"] = round(
                100 * (1 - summ[f]["per_slot_us"]["median"] / summ["p13"]["per_slot_us"]["median"]), 2)
    res["summary"] = summ
    _dump(out, "stream.json", res)
    print("STREAM_SUMMARY", json.dumps(summ), flush=True)
    return 0


# --------------------------------------------------------------------------------------------- (B) in situ


def insitu(a, out: Path) -> int:
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.bench.moe_slots_device import _region, _setup, _summ
    from glmflash.neuron.ops.common import to_device
    from glmflash.service import selftest as ST

    d = rt.device()
    res = dict(iters=a.iters, reps=a.reps, env=rt.env_summary(), checks=[], runs={})
    ok_all = True
    # configurations: (M, variant, E_L); E_L 1 only where the per-slot slope is wanted
    cfgs = [(64, "hyb", 9), (64, "hyb", 1), (32, "stt", 9)]
    data, fns = {}, {}
    for M in sorted({c[0] for c in cfgs}, reverse=True):
        x, w, aff, rank = _setup(M)
        EL = w["w_gu"].shape[0]
        hot = ST.hot_affinities(M, EL, seed=M + 4)
        # slice the slot columns on the CPU (a strided slice of a device tensor cannot be made contiguous there)
        els = sorted({c[2] for c in cfgs if c[0] == M})
        data[M] = dict(x=x.to(d), rank=rank, w={},
                       aff={el: aff[:, :el].contiguous().to(d) for el in els},
                       hot={el: hot[:, :el].contiguous().to(d) for el in els})
        for f in FORMS:
            for el in sorted({c[2] for c in cfgs if c[0] == M}):
                data[M]["w"][(f, el)] = to_device(kernel_weights(w, f, el), d)
        res.setdefault("ranks", {})[M] = dict(rank=rank, max_rows=int((aff != 0).sum(0).max()),
                                             active=int((aff != 0).any(0).sum()))
        del w
    for M, v, el in cfgs:
        for f in FORMS:
            t = time.time()
            fns[(M, v, el, f)] = rt.compile(_region(routed(f, v)))
            D = data[M]
            aff = D["aff"][el]
            y = fns[(M, v, el, f)](D["x"], aff, D["w"][(f, el)]).cpu()
            print(f"INSITU compiled M{M} {v} EL{el} {f} in {time.time() - t:.0f} s", flush=True)
            D.setdefault("y", {})[(el, f, "router")] = y
    # correctness: every tile form bitwise the production kernel (router routing; hot expert with overflow items),
    # each run twice (deterministic)
    for M, v, el in cfgs:
        D = data[M]
        for case in ("router", "hot"):
            aff = (D["aff"] if case == "router" else D["hot"])[el]
            ys = {}
            for f in FORMS:
                fn = fns[(M, v, el, f)]
                try:
                    ys[f] = (fn(D["x"], aff, D["w"][(f, el)]).cpu(), fn(D["x"], aff, D["w"][(f, el)]).cpu())
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    ys[f] = None
                    res["checks"].append(dict(M=M, variant=v, EL=el, case=case, form=f, ok=False,
                                              error=f"{type(e).__name__}: {str(e)[:600]}"))
                    ok_all = False
            for f in FORMS[1:]:
                if ys.get(f) is None or ys.get("p13") is None:
                    continue
                base, y = ys["p13"], ys[f]
                rec = dict(M=M, variant=v, EL=el, case=case, form=f,
                           overflow=bool(int((aff != 0).sum(0).max()) > 16),
                           bitwise_vs_p13=bool(torch.equal(y[0].view(torch.int32), base[0].view(torch.int32))),
                           deterministic=bool(torch.equal(y[0], y[1]) and torch.equal(base[0], base[1])),
                           nonzero=bool(torch.count_nonzero(base[0]) > 0))
                rec["ok"] = rec["bitwise_vs_p13"] and rec["deterministic"] and rec["nonzero"]
                if not rec["ok"]:
                    rec.update(y=_summ(y[0]), p13=_summ(base[0]))
                ok_all &= rec["ok"]
                res["checks"].append(rec)
                print("INSITU_CHECK", "PASS" if rec["ok"] else "FAIL", json.dumps(rec), flush=True)
    res["checks_ok"] = ok_all
    _dump(out, "insitu.json", res)
    # timing: interleaved repeats, router routing
    for rep in range(a.reps):
        for M, v, el in cfgs:
            D = data[M]
            aff = D["aff"][el]
            for f in FORMS:
                key = f"M{M}_{v}_EL{el}_{f}"
                try:
                    ms, p90 = _bench(fns[(M, v, el, f)], (D["x"], aff, D["w"][(f, el)]), a.iters)
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    ms, p90 = None, None
                    res.setdefault("errors", []).append(f"{key} rep {rep}: {type(e).__name__}: {str(e)[:400]}")
                res["runs"].setdefault(key, []).append(dict(rep=rep, ms=ms, p90_ms=p90))
                print("INSITU", key, rep, ms, p90, flush=True)
        _dump(out, "insitu.json", res)
    summ = {}
    for M, v, el in cfgs:
        for f in FORMS:
            key = f"M{M}_{v}_EL{el}_{f}"
            summ[key] = _stats([r["ms"] for r in res["runs"][key]])
    per_slot = {}
    for f in FORMS:  # in-situ per-slot time at M 64 hyb: (T(E_L 9) - T(E_L 1)) / 8, per repeat
        r9, r1 = res["runs"][f"M64_hyb_EL9_{f}"], res["runs"][f"M64_hyb_EL1_{f}"]
        per_slot[f] = _stats([None if b["ms"] is None or c["ms"] is None else (b["ms"] - c["ms"]) / 8 * 1e3
                              for b, c in zip(r9, r1)])
    for f in FORMS[1:]:
        if per_slot[f] and per_slot["p13"]:
            per_slot[f]["faster_than_p13_pct"] = round(100 * (1 - per_slot[f]["median"] / per_slot["p13"]["median"]), 2)
        for M, v in ((64, "hyb"), (32, "stt")):
            a9, b9 = summ.get(f"M{M}_{v}_EL9_{f}"), summ.get(f"M{M}_{v}_EL9_p13")
            if a9 and b9:
                summ[f"M{M}_{v}_EL9_{f}"]["call_faster_than_p13_pct"] = round(100 * (1 - a9["median"] / b9["median"]), 2)
    res["summary"] = summ
    res["per_slot_us_M64_hyb"] = per_slot
    _dump(out, "insitu.json", res)
    print("INSITU_SUMMARY", json.dumps(dict(calls=summ, per_slot_us_M64_hyb=per_slot)), flush=True)
    return 0 if ok_all else 1


# --------------------------------------------------------------------------------------------- (C) HBM


def _read_int(p: Path):
    try:
        return int(p.read_text().strip())
    except Exception:  # noqa: BLE001
        return None


def hbm_sysfs() -> dict:
    root = Path("/sys/devices/virtual/neuron_device")
    if not root.is_dir():
        return dict(available=False, reason=f"{root} not visible")
    cats = ("tensors", "model_shared_scratchpad", "nonshared_scratchpad", "model_code", "collectives", "dma_rings",
            "runtime_memory", "constants", "notifications", "driver_memory", "uncategorized")
    ranks = {}
    for dev in sorted(root.glob("neuron[0-9]*"), key=lambda p: int(p.name[6:])):
        di = int(dev.name[6:])
        for pc in range(8):
            base = dev / f"neuron_core{pc}" / "stats" / "memory_usage" / "device_mem"
            if not base.is_dir():
                continue
            r = di * 4 + pc // 2  # LNC2 logical core = EP / TP rank slot of the 64-core service
            ent = ranks.setdefault(r, dict(device=di, physical=[], peak=0, present=0, peak_by_cat={}))
            ent["physical"].append(pc)
            ent["peak"] += _read_int(base / "peak") or 0
            ent["present"] += _read_int(base / "present") or 0
            for c in cats:
                v = _read_int(base / c / "peak")
                if v:
                    ent["peak_by_cat"][c] = ent["peak_by_cat"].get(c, 0) + v
    peaks = [e["peak"] for e in ranks.values()]
    return dict(available=True, ranks=ranks, n_ranks=len(ranks),
                peak_bytes=dict(min=min(peaks), median=statistics.median(peaks), max=max(peaks)) if peaks else None,
                note="peak = the driver's high-water mark per physical core since the driver was loaded, summed over "
                     "the LNC2 rank's two physical cores (every job that ran on those cores since then)")


CAP_CHILD = r"""
import json, sys, time, torch
from glmflash.neuron import runtime as rt
d = rt.device()
chunk = 256 * 2**20
held, n = [], 0
t0 = time.time()
try:
    while n < 40 * 2**30 and time.time() - t0 < 300:
        t = torch.zeros(chunk, dtype=torch.uint8, device=d)
        rt.wait(t)
        held.append(t)
        n += chunk
        if len(held) % 8 == 0:
            print("CAP", n, flush=True)
    stop = "limit"
except Exception as e:
    stop = f"{type(e).__name__}: {str(e)[:300]}"
print("CAP_RESULT", json.dumps(dict(allocated_bytes=n, stop=stop)), flush=True)
"""


def hbm(a, out: Path, capacity: bool) -> dict:
    res = dict(sysfs_before=hbm_sysfs(), visible_cores=os.environ.get("NEURON_RT_VISIBLE_CORES"))
    s = res["sysfs_before"]
    if s.get("available"):
        print("HBM_SYSFS", json.dumps(dict(n_ranks=s["n_ranks"], peak_bytes=s["peak_bytes"])), flush=True)
        for r in sorted(s["ranks"]):
            e = s["ranks"][r]
            print(f"HBM_RANK {r} dev {e['device']} phys {e['physical']} peak {e['peak']} present {e['present']} "
                  f"{json.dumps(e['peak_by_cat'])}", flush=True)
    else:
        print("HBM_SYSFS unavailable", s.get("reason"), flush=True)
    if capacity:
        try:
            p = subprocess.run([sys.executable, "-c", CAP_CHILD], capture_output=True, text=True, timeout=600,
                               cwd=tempfile.mkdtemp(), env=os.environ.copy())
            lines = [ln for ln in p.stdout.splitlines() if ln.startswith("CAP_RESULT")]
            res["capacity"] = json.loads(lines[-1].split(" ", 1)[1]) if lines else None
            res["capacity_rc"] = p.returncode
            res["capacity_tail"] = (p.stdout[-1500:], p.stderr[-2500:])
        except Exception as e:  # noqa: BLE001
            res["capacity"] = None
            res["capacity_error"] = f"{type(e).__name__}: {e}"
        print("HBM_CAPACITY", json.dumps(dict(capacity=res.get("capacity"), rc=res.get("capacity_rc"))), flush=True)
        vis = os.environ.get("NEURON_RT_VISIBLE_CORES", "")
        after = hbm_sysfs()
        try:
            mine = int(vis.split(",")[0].split("-")[0])
            res["own_rank_after_capacity"] = after["ranks"].get(mine) if after.get("available") else None
            print("HBM_OWN_RANK_AFTER_CAPACITY", mine, json.dumps(res["own_rank_after_capacity"]), flush=True)
        except Exception:  # noqa: BLE001
            pass
    _dump(out, "hbm.json", res)
    return res


# --------------------------------------------------------------------------------------------- simulator


def simulate(a) -> int:
    os.environ.setdefault("NKI_SIMULATOR", "1")
    os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
    os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from glmflash.neuron.ops import moe
    from glmflash.neuron.tests.test_moe_fp8 import synthetic

    ok = True
    # relayout: a bijection of whole 1 KiB runs, inverse exact, the documented element map
    w = (torch.arange(2 * H * 2 * I, dtype=torch.int64) * 7919 % 251).to(torch.uint8).view(torch.float8_e4m3fn)
    w = w.reshape(2, H, 2 * I)
    for f, R in RUNS.items():
        if R == 0:
            continue
        n = relayout_gu(w, R)
        inv = torch.equal(unrelayout_gu(n, R).view(torch.uint8), w.view(torch.uint8))
        flat, old = n.view(torch.uint8).reshape(2, -1), w.view(torch.uint8)
        ih, run = I // NPROG, R * 2 * (I // NPROG)
        spot = True
        for (e, p_, j, k, kk, g, i) in [(0, 0, 0, 0, 0, 0, 0), (1, 1, 3, 127, R - 1, 1, ih - 1), (0, 1, 5, 64, 0, 0, 9)]:
            fi = p_ * (H * 2 * I // NPROG) + j * P * run + k * run + kk * 2 * ih + g * ih + i
            spot &= int(flat[e, fi]) == int(old[e, (j * R + kk) * P + k, g * I + p_ * ih + i])
        print("SIM relayout", f, "inverse", inv, "element map", spot, flush=True)
        ok &= inv and spot
    # stream kernels at small shapes (API / semantics)
    h, i = 512, 1024
    wg = (torch.arange(9 * h * 2 * i, dtype=torch.int64) % 113).to(torch.uint8).view(torch.float8_e4m3fn)
    wd = (torch.arange(9 * i * h, dtype=torch.int64) % 109).to(torch.uint8).view(torch.float8_e4m3fn)
    for f in FORMS:
        for n in (1, 3):
            try:
                k = wrap_nki(nki.jit(make_stream_kernel(f"sim_stream_{f}_{n}", f, n, h, i)))
                o = k[NPROG](wg.reshape(9, -1), wd.reshape(9, -1))
                print("SIM stream", f, n, tuple(o.shape), "finite", bool(torch.isfinite(o).all()), flush=True)
                ok &= bool(torch.isfinite(o).all())
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                print("SIM stream", f, n, "FAIL", type(e).__name__, str(e)[:800], flush=True)
                ok = False
    # in-situ variants bitwise the production plan-13 kernel (full-size synthetic experts)
    cases = [(int(m), kind, el) for m, kind, el in (c.split(":") for c in a.sim_cases.split(","))]
    for M, kind, el in [(m, k, int(e)) for m, k, e in cases]:
        x, w, aff = synthetic(M, kind, seed=M * 10 + len(kind))
        aff = aff[:, :el].contiguous()
        v = "hyb" if M > 32 else "stt"
        t = time.time()
        base = routed("p13", v)(x, aff, kernel_weights(w, "p13", el))
        t_base = time.time() - t
        for f in FORMS[1:]:
            t = time.time()
            try:
                y = routed(f, v)(x, aff, kernel_weights(w, f, el))
                eq = bool(torch.equal(y.view(torch.int32), base.view(torch.int32)))
                print("SIM insitu", f"M{M}", kind, f"EL{el}", v, f, "bitwise_vs_p13", eq,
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


# --------------------------------------------------------------------------------------------- neuronx-cc + BIRSim


def birsim_child(M: int, kind: str, form: str, outdir: str) -> int:
    """neuronx-cc NEFF + BIRSim (+ perf-sim) of the plan-13 kernel in `form` on the synthetic inputs (seed 7), as
    tests/moe_slots2_neff.py does for the production kernels. Writes y_<form>_M<M>_<kind>.npy, prints RESULT."""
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
    kw = kernel_weights(w, form)
    args = moe.slot3_kernel_args(x, aff, kw)
    if RUNS[form] == 0:
        fn = K.moe_fp8_slots3h_tkg if v == "hyb" else K.moe_fp8_slots3_tkg
    else:
        variant_kernels(RUNS[form])
        mod = sys.modules[f"moe_fp8_slots_gu{RUNS[form]}_probe"]
        fn = getattr(mod, f"moe_fp8_slots3{'h' if v == 'hyb' else ''}_gu{RUNS[form]}_tkg")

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
    y = parts.reshape(-1, M, H).sum(0)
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
    """Every form of a.birsim_cases through neuronx-cc + BIRSim; the tile forms must equal p13 bitwise."""
    import numpy as np

    out = Path(tempfile.mkdtemp(prefix="gu_birsim_"))
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(out))
    env.pop("NKI_SIMULATOR", None)
    ok = True
    for case in a.birsim_cases.split(","):
        M, kind = int(case.split(":")[0]), case.split(":")[1]
        procs = {f: subprocess.Popen([sys.executable, "-m", "glmflash.neuron.bench.moe_gu_stream_probe", "birsim-child",
                                      "--child", f"{M}:{kind}:{f}:{out}"], env=env, cwd=str(out),
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for f in FORMS}
        for f, p in procs.items():
            o, e = p.communicate(timeout=3000)
            res = [ln for ln in o.splitlines() if ln.startswith("RESULT")]
            print("BIRSIM", f"M{M}", kind, f, res[-1] if res else f"FAIL rc {p.returncode}\n{o[-2000:]}\n{e[-4000:]}",
                  flush=True)
            ok &= p.returncode == 0 and bool(res)
        ys = {f: np.load(out / f"y_{f}_M{M}_{kind}.npy") for f in FORMS if (out / f"y_{f}_M{M}_{kind}.npy").exists()}
        for f in FORMS[1:]:
            eq = f in ys and "p13" in ys and np.array_equal(ys[f].view(np.int32), ys["p13"].view(np.int32))
            print("BIRSIM", f"M{M}", kind, f, "bitwise_vs_p13", eq, "nonzero",
                  bool("p13" in ys and np.count_nonzero(ys["p13"])), flush=True)
            ok &= eq
    print("BIRSIM", "ALL PASS" if ok else "FAILED", flush=True)
    return 0 if ok else 1


# --------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("simulate", "birsim", "birsim-child", "stream", "insitu", "hbm", "all"))
    ap.add_argument("--birsim-cases", default="64:all9,64:hot")
    ap.add_argument("--child", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--no-capacity", action="store_true")
    ap.add_argument("--sim-cases", default="64:all9:9,64:hot:9,32:partial:9,16:all9:9,64:all9:1")
    ap.add_argument("--out-dir", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/moe_gu_probe"))
    a = ap.parse_args()
    torch.set_num_threads(8)
    if a.what in ("simulate", "birsim", "birsim-child"):
        if a.what == "birsim-child":
            M, kind, form, outdir = a.child.split(":", 3)
            rc = birsim_child(int(M), kind, form, outdir)
        else:
            rc = simulate(a) if a.what == "simulate" else birsim(a)
        sys.stdout.flush()
        os._exit(rc)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rc = 0
    if a.what in ("hbm", "all"):
        hbm(a, out, capacity=False)
    if a.what in ("stream", "all"):
        try:
            rc |= stream(a, out)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            rc |= 2
    if a.what in ("insitu", "all"):
        try:
            rc |= insitu(a, out)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            rc |= 4
    # the capacity probe needs a process that has not opened the runtime on this core: only `hbm` runs it
    # (in the job, as a separate invocation after `all`)
    if a.what == "hbm" and not a.no_capacity:
        res = hbm(a, out, capacity=True)
        _dump(out, "hbm.json", res)
    print("PROBE_DONE rc", rc, flush=True)
    sys.stdout.flush()
    os._exit(rc)


if __name__ == "__main__":
    main()

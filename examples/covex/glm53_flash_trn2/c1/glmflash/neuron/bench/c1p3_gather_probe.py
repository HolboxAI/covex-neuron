"""C1 plan 3, device job 1 (kill-first): can an l64 site's AG(world 64) + fp32 sum run INSIDE an NKI kernel
(`nki.collectives.all_gather` through the libtorch-lite NKI custom call, LNC2), what does it cost, and does a
VectorE Sinkhorn in the same kernel overlap it? One spawn of 64 ranks per phase (a hang or failure in one phase leaves
the others' results):

  a  correctness: `mhc_l64_nki.gsum` (in-kernel AG + fixed-order sum of ranks 0..n-1; modes sbuf / hbm; n 1 / 32 / 64)
     against the XLA form `l64._gsum` (fc.all_gather_tensor + torch sum): exactly-representable partials (any order
     sums them exactly) must give bitwise the XLA result (the gather put each rank's rows in rank order); random fp32
     partials: n 1 bitwise (rank 0's row), every rank bitwise equal (sha over ranks), max rel vs the XLA sum.
  b  chained cost: one region = 6 chained sites (x -> part = x / 64 -> AG + sum -> x), arms xla / k_sbuf / k_hbm /
     local (no collective); rank-0 device ms per region (NRT system profile) and pipelined wall ms per region.
  c  overlap: `make_ag_sink_kernel` (AG + sum and comb20's Sinkhorn in ONE kernel, the gather issued first), 6 chained
     per region, arms (gather, sink) = 11 / 10 / 01 / 00 (+ hbm 11 / 10); + one NTFF of arm 11 (core 0).
  d  (--phase d) one 64-rank D K K K block (layers 3-6, real weights, zero caches at pos ~8700) A = the fold vs
     B = fold + MHC_GATHER (mode): B vs A max rel, B equal on all ranks, deterministic; block device ms; NTFF of B.
  s  (--phase s) the startup self-test's l64_mhc cases with MHC_GATHER on all 64 ranks (<= selftest.TOL).
  m  (--phase m, C1 plan 10) the self-test's l64_moe latency-variant arm (`selftest.l64_moe_lat_cases`: each --lat mode
     bitwise today's fused R-1 MoE kernel on the rank's layer-3 slice table, 3 seeds + the zero row) on every rank,
     and the isolated device ms of 6 chained kernel calls per region (rank-0 system profile) per mode and "0".

Kill lines (plan 3): collectives unavailable / not compiling / not loading / not bitwise (a) / rank-divergent; chained
in-kernel AG + sum > 40 us per site (b); AG + Sinkhorn > Sinkhorn alone + 10 us (c).

    python -m glmflash.neuron.bench.c1p3_gather_probe --phase a --cores 0-63 --port 29810 --out $VIBESYS_ARTIFACTS_DIR
-> <out>/gather_<phase>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

EXPLORER = "/opt/aws/neuron/bin/neuron-explorer"
SITES = 6


def _bits(a, b) -> bool:
    import torch

    a, b = a.detach().cpu(), b.detach().cpu()
    v = torch.int16 if a.element_size() == 2 else torch.int32
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a.contiguous().view(v), b.contiguous().view(v)))


def _sha(t) -> str:
    import torch

    t = t.detach().cpu().contiguous()
    return hashlib.sha256(t.view(torch.int16 if t.element_size() == 2 else torch.int32).numpy().tobytes()).hexdigest()


class Ctx:
    def __init__(self, rank, world, a):
        import torch.distributed as dist

        from glmflash.neuron import runtime as rt
        from glmflash.neuron.engine.launch import logger

        self.rank, self.world, self.a, self.dist, self.rt = rank, world, a, dist, rt
        self.log = logger(rank)
        self.neffs = []
        import libtorch_neuronx_lite.compile.native_backend as nb

        resolve = nb._resolve_neff

        def record(artifact):
            r = resolve(artifact)
            self.neffs.append(r[0])
            return r

        nb._resolve_neff = record

    def barrier(self):
        import torch

        self.dist.all_reduce(torch.zeros(1))

    def gather_obj(self, x):
        out = [None] * self.world
        self.dist.all_gather_object(out, x)
        return out

    def wall_ms(self, f, x0, iters):
        """Pipelined (<= 8 in flight) chained calls x = f(x): ms per call (rank 0's clock; every rank in step)."""
        rt = self.rt
        self.barrier()
        t0 = time.perf_counter()
        x, pend = x0, deque()
        for _ in range(iters):
            x = f(x)
            pend.append(x)
            while len(pend) > 8:
                rt.wait(pend.popleft())
        while pend:
            rt.wait(pend.popleft())
        ms = (time.perf_counter() - t0) * 1e3 / iters
        self.barrier()
        return ms

    def device_ms(self, f, x0, iters, tag):
        """Rank-0 NRT system profile of `iters` chained calls (every rank calls): median / min device ms per call."""
        import torch

        rt = self.rt
        root = Path(self.a.out, f"sys_{tag}")
        if self.rank == 0:
            root.mkdir(parents=True, exist_ok=True)
            rtm = torch.classes.neuron.Runtime()
            rtm.start_profiling(str(root), ["system_profile"], [0], None, None)
        self.barrier()
        x = x0
        for _ in range(iters):
            x = f(x)
            rt.wait(x)
        if self.rank == 0:
            rtm.stop_profiling()
        self.barrier()
        res = None
        if self.rank == 0:
            try:
                sess = sorted(q for q in root.glob("*/*") if q.is_dir())
                exp = root / "trace.json"
                subprocess.run([EXPLORER, "view", "-d", str(sess[0]), "--output-format", "json",
                                "--ignore-device-profile", "--system-trace-filter-event-type", "nc_exec_running",
                                "--output-file", str(exp), "--disable-ui", "--force"], check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=900)
                v = [ms for _, ms, _ in rt.device_executions(exp)]
                res = dict(median=statistics.median(v), min=min(v), n=len(v)) if v else None
                shutil.rmtree(root, ignore_errors=True)
            except Exception as e:  # noqa: BLE001
                self.log(f"system profile {tag}: {type(e).__name__}: {e}")
        self.barrier()
        return res

    def ntff(self, f, x0, tag):
        """One NTFF (system + device profile, core 0) of 2 chained calls; the NEFFs copied into the session."""
        import torch

        rt = self.rt
        root = Path(self.a.out, f"ntff_{tag}")
        if self.rank == 0:
            root.mkdir(parents=True, exist_ok=True)
            rtm = torch.classes.neuron.Runtime()
            rtm.start_profiling(str(root), ["system_profile", "device_profile"], [0], None, None)
        self.barrier()
        x = x0
        for _ in range(2):
            x = f(x)
            rt.wait(x)
        if self.rank == 0:
            rtm.stop_profiling()
        self.barrier()
        for _ in range(3):  # plain calls after the session (the profiler's memory)
            x = f(x)
            rt.wait(x)
        self.barrier()
        if self.rank == 0:
            sess = sorted(q for q in root.glob("*/*") if q.is_dir())
            for nf in dict.fromkeys(self.neffs):
                for sd in sess:
                    shutil.copy(nf, sd / os.path.basename(nf))
            try:
                r = subprocess.run([EXPLORER, "view", "-d", str(sess[0]), "--output-format", "summary-json",
                                    "--disable-ui", "--force"], capture_output=True, text=True, timeout=900,
                                   cwd=str(root))
                (root / "summary.json").write_text(r.stdout)
                self.log(f"NTFF {tag}: {sorted(str(q) for q in root.rglob('*.ntff'))[:2]} summary rc {r.returncode}")
            except Exception as e:  # noqa: BLE001
                self.log(f"NTFF {tag} summary failed: {e}")
        self.barrier()


def phase_a(c: Ctx) -> dict:
    """Correctness of the in-kernel gather + sum against the XLA form."""
    import torch

    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import mhc_l64_nki as ML

    rt, rank, dev = c.rt, c.rank, c.rt.device(0)
    L._W["world"] = c.dist.group.WORLD
    ns = (1, 32, 64)
    for m in ML.GATHER_MODES:
        for n in ns:
            ML.gather_kernels(n, m)
    d = torch.arange(4096)
    # partials depend on rank % 32 (as the l64 attention partials: rank r holds TP32 rank r % 32's heads), so the "ar"
    # mode's per-half all_reduce at n 32 is comparable; any summation order is exact on `ints`
    ints = (((d % 7) + 1) * (rank % 32 + 1)).float().view(1, 4096)
    rnd = torch.randn(1, 4096, generator=torch.Generator().manual_seed(1000 + rank % 32))
    xla = {n: rt.compile(lambda p, n=n: L._gsum(p, n)) for n in ns}
    res = {}
    for m in ML.GATHER_MODES:
        for n in ns:
            if m == "ar" and n == 1:  # j24: "ar" at n 1 is 64 one-rank groups (each rank's own partial), by design not
                continue  # rank 0's row; the engine never runs it (sites sum 32 or 64 ranks)
            k = rt.compile(lambda p, n=n, m=m: ML.gsum(p, n, m))
            row = {}
            for name, p in (("ints", ints), ("rnd", rnd)):
                pd = p.to(dev)
                t0 = time.time()
                yk = k(pd)
                rt.wait(yk)
                yx = xla[n](pd)
                rt.wait(yx)
                yk3 = k(pd)  # determinism
                yk, yx, yk3 = yk.cpu(), yx.cpu(), yk3.cpu()
                shas = c.gather_obj(_sha(yk))
                row[name] = dict(bitwise_xla=_bits(yk, yx), det=_bits(yk, yk3), ranks_equal=len(set(shas)) == 1,
                                 max_rel_vs_xla=float(((yk - yx).abs().max() / yx.abs().max().clamp_min(1e-30))),
                                 first_s=round(time.time() - t0, 2))
                if n == 1 and name == "rnd":  # rank 0's row exactly
                    row[name]["eq_rank0_row"] = len(set(c.gather_obj(_sha(yk)))) == 1 and (
                        rank != 0 or _bits(yk, p))
            allr = c.gather_obj(row)
            agg = {name: {kk: (all(r[name][kk] for r in allr) if isinstance(v, bool) else max(r[name][kk] for r in allr))
                          for kk, v in row[name].items()} for name in row}
            res[f"{m}_n{n}"] = agg
            c.log(f"A {m} n {n}: {json.dumps(agg)}")
    ok = all(r["ints"]["bitwise_xla"] and r["rnd"]["ranks_equal"] and r["rnd"]["det"] and r["ints"]["ranks_equal"]
             for r in res.values()) and all(res[f"{m}_n1"]["rnd"]["bitwise_xla"] for m in ML.GATHER_MODES if m != "ar")
    return dict(cases=res, ok=ok)


def _chain(step):
    def f(x):
        for _ in range(SITES):
            x = step(x)
        return x

    return f


def phase_b(c: Ctx) -> dict:
    """Chained cost of 6 AG + sum sites per region: XLA vs in-kernel (sbuf / hbm) vs local."""
    import torch

    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import mhc_l64_nki as ML

    rt, dev = c.rt, c.rt.device(0)
    L._W["world"] = c.dist.group.WORLD
    for m in ML.GATHER_MODES:
        ML.gather_kernels(64, m)
    inv = 1.0 / 64
    arms = {"xla": _chain(lambda x: L._gsum(x * inv)),
            "k_sbuf": _chain(lambda x: ML.gsum(x * inv, 64, "sbuf")),
            "k_hbm": _chain(lambda x: ML.gsum(x * inv, 64, "hbm")),
            "k_ar": _chain(lambda x: ML.gsum(x * inv, 64, "ar")),
            "local": _chain(lambda x: (x * inv) * 64.0)}
    x0 = torch.randn(1, 4096, generator=torch.Generator().manual_seed(5)).to(dev)
    fs = {}
    for t, fn in arms.items():
        fs[t] = rt.compile(fn)
        for _ in range(3):
            o = fs[t](x0)
        rt.wait(o)
        c.log(f"B arm {t} compiled + warm")
    res = {t: {} for t in arms}
    for rnd in range(c.a.rounds):
        for t in arms:
            res[t].setdefault("wall_ms", []).append(c.wall_ms(fs[t], x0, c.a.iters))
            dm = c.device_ms(fs[t], x0, c.a.iters, f"b_{t}_{rnd}")
            if dm:
                res[t].setdefault("device_ms", []).append(dm["median"])
    out = {}
    for t, r in res.items():
        w = statistics.median(r["wall_ms"])
        dm = statistics.median(r["device_ms"]) if r.get("device_ms") else None
        out[t] = dict(wall_ms=w, device_ms=dm, wall_us_per_site=1e3 * w / SITES,
                      device_us_per_site=1e3 * dm / SITES if dm else None, raw=r)
    if c.rank == 0:
        c.log("B", json.dumps({t: {k: v for k, v in r.items() if k != "raw"} for t, r in out.items()}))
    return dict(arms=out, sites=SITES)


def phase_c(c: Ctx) -> dict:
    """Overlap: AG + sum and the Sinkhorn in one kernel vs each alone."""
    import torch

    from glmflash.neuron.ops import mhc_l64_nki as ML
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    rt, dev = c.rt, c.rt.device(0)
    ML.install_collective_detection()  # j19: else the region runs without collective context (rank 0's chunk only)
    arms = {"sbuf_11": ("sbuf", 1, 1), "sbuf_10": ("sbuf", 1, 0), "sbuf_01": ("sbuf", 0, 1), "sbuf_00": ("sbuf", 0, 0),
            "hbm_11": ("hbm", 1, 1), "hbm_10": ("hbm", 1, 0), "ar_11": ("ar", 1, 1), "ar_10": ("ar", 1, 0)}
    ks = {t: wrap_nki(nki.jit(ML.make_ag_sink_kernel(64, m, bool(g), bool(s)))) for t, (m, g, s) in arms.items()}
    inv = 1.0 / 64
    g = torch.Generator().manual_seed(9)
    cz0 = (torch.randn(128, 1, 24, generator=g)[:1].expand(128, 1, 24) * 0.5).contiguous().to(dev)

    def mk(k):
        def f(xc):
            x, cz = xc
            for _ in range(SITES):
                x, cz = k[ML.PROGS]((x * inv).contiguous(), cz)
            return x, cz

        return f

    x0 = torch.randn(1, 4096, generator=torch.Generator().manual_seed(6)).to(dev)
    fs = {}
    for t, k in ks.items():
        fs[t] = rt.compile(mk(k))
        for _ in range(3):
            o = fs[t]((x0, cz0))
        rt.wait(o)
        c.log(f"C arm {t} compiled + warm")
    res = {t: {} for t in arms}
    for rnd in range(c.a.rounds):
        for t in arms:
            res[t].setdefault("wall_ms", []).append(c.wall_ms(fs[t], (x0, cz0), c.a.iters))
            dm = c.device_ms(fs[t], (x0, cz0), c.a.iters, f"c_{t}_{rnd}")
            if dm:
                res[t].setdefault("device_ms", []).append(dm["median"])
    out = {}
    for t, r in res.items():
        w = statistics.median(r["wall_ms"])
        dm = statistics.median(r["device_ms"]) if r.get("device_ms") else None
        out[t] = dict(wall_us_per_kernel=1e3 * w / SITES, device_us_per_kernel=1e3 * dm / SITES if dm else None,
                      raw=r)
    if c.rank == 0:
        c.log("C", json.dumps({t: {k: v for k, v in r.items() if k != "raw"} for t, r in out.items()}))
    if c.a.ntff:
        for t in ("sbuf_11", "hbm_11", "ar_11"):
            c.ntff(fs[t], (x0, cz0), f"c_{t}")
    return dict(arms=out, sites=SITES)


def phase_d(c: Ctx) -> dict:
    """One 64-rank D K K K block: A (fold) vs B (fold + MHC_GATHER)."""
    import torch
    import torch._dynamo.config as dc

    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import mhc_l64_nki as ML

    for k in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit", "accumulated_recompile_limit"):
        if hasattr(dc, k):
            setattr(dc, k, 64)
    rt, rank = c.rt, c.rank
    L.GATHER_MODE = c.a.mode
    ML.split_kernels()
    for n in (L.TP, L.WORLD):
        ML.gather_kernels(n, c.a.mode)
    eng = L.L64Decode(rank, c.world, slots=4, layers=[3, 4, 5, 6], log=c.log if rank == 0 else (lambda *x: None))
    (pat, Ls), = eng.segs
    ws = [eng.w[l_] for l_ in Ls]
    pools = [eng.pools[l_] for l_ in Ls]
    s = (torch.randn(1, 4, 4096, generator=torch.Generator().manual_seed(77)) * 0.5).to(torch.bfloat16).to(eng.dev)
    start = torch.tensor([8700], dtype=torch.int32).to(eng.dev)
    eps = eng.cfg.rms_norm_eps

    def mk(gather):
        def blk(st, sl):
            return L.r_block(pat, st, ws, pools, sl, start, eng.nv, 8704, "bf16", eps)

        f = rt.compile(blk)

        def call(slot=1):
            L.MHC_GATHER = gather
            return f(s, eng.slot(slot))

        return call

    arms = {"A": mk(False), "B": mk(True)}
    for t, f in arms.items():
        for _ in range(3):
            o = f(1)
        rt.wait(o)
        c.log(f"D arm {t} compiled + warm")
    eq = {}
    for t, sl in (("A", 2), ("B", 3), ("B2", 0)):
        o = arms[t[0]](sl)
        rt.wait(o)
        eq[t] = o.cpu()
    a_, b_ = eq["A"].float(), eq["B"].float()
    row = dict(det_b=_bits(eq["B2"], eq["B"]), b_eq_a=_bits(eq["B"], eq["A"]),
               max_rel=float((a_ - b_).abs().max() / a_.abs().max()))
    allr = c.gather_obj(row)
    shas = c.gather_obj(_sha(eq["B"]))
    res = dict(det_b_all=all(r["det_b"] for r in allr), b_eq_a_all=all(r["b_eq_a"] for r in allr),
               max_rel_b_vs_a=max(r["max_rel"] for r in allr), b_ranks_equal=len(set(shas)) == 1, mode=c.a.mode)
    times = {"A": [], "B": []}
    for rnd in range(c.a.rounds):
        for t in ("A", "B"):
            dm = c.device_ms(lambda _x, t=t: arms[t](), None, c.a.iters, f"d_{t}_{rnd}")
            if dm:
                times[t].append(dm["median"])
            times.setdefault(f"wall_{t}", []).append(c.wall_ms(lambda _x, t=t: arms[t](), None, c.a.iters))
    res["block_device_ms"] = {t: statistics.median(v) if v else None for t, v in times.items()}
    if c.rank == 0:
        c.log("D", json.dumps(res))
    if c.a.ntff:
        c.ntff(lambda _x: arms["B"](), None, "d_B")
    return res


def phase_x(c: Ctx) -> dict:
    """j21 diagnosis: what does each rank's in-kernel collective actually hold? Raw SBUF / HBM gather outputs and an
    in-kernel all_reduce, each in its own region, and the SBUF gather again in a region that also holds an XLA
    all_reduce (full c10d collective context); every slot matched against the XLA all-gather of the partials."""
    import torch
    import torch.distributed._functional_collectives as fc

    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from glmflash.neuron.ops import mhc_l64_nki as ML

    rt, rank, dev, W = c.rt, c.rank, c.rt.device(0), c.world
    ML.install_collective_detection()
    ks = [wrap_nki(nki.jit(k)) for k in ML.make_cc_diag_kernels(W)]
    world = c.dist.group.WORLD
    part = (torch.arange(4096, dtype=torch.float32) % 97 + 1000.0 * (rank + 1)).view(1, 4096)  # rank-tagged
    pd = part.to(dev)
    allp = rt.compile(lambda p: fc.all_gather_tensor(p.contiguous(), 0, world))(pd).cpu()  # [W, 4096]
    Q = 4096 // 128

    def slots(rows):  # rows [W, 4096] -> per slot: the rank whose partial it equals, else "z" (zeros) / "?"
        out = []
        for r in rows:
            m = [j for j in range(W) if torch.equal(r, allp[j])]
            out.append(m[0] if m else ("z" if not r.abs().any() else "?"))
        return out

    res = {}
    regions = {"sbuf": lambda p: ks[0][2](p), "hbm": lambda p: ks[1][2](p), "ar": lambda p: ks[2][2](p),
               "sbuf_xla_ctx": lambda p: (ks[0][2](p), fc.all_reduce(p[:, :8].contiguous(), "sum", world))[0]}
    for t, fn in regions.items():
        try:
            f = rt.compile(fn)
            o = f(pd)
            rt.wait(o)
            o = f(pd).cpu()
            if t == "ar":
                ref = allp.sum(0, keepdim=True)
                row = dict(bitwise_sum=bool(torch.equal(o, ref)), eq_own=bool(torch.equal(o, part)),
                           eq_rank0=bool(torch.equal(o, allp[:1])), max_abs=float((o - ref).abs().max()))
            else:
                rows = o.view(128, W, Q).permute(1, 0, 2).reshape(W, 4096) if t.startswith("sbuf") else o.view(W, 4096)
                sl = slots(rows)
                row = dict(slots=sl, correct=sl == list(range(W)))
        except Exception as e:  # noqa: BLE001
            row = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
        allr = c.gather_obj(row)
        res[t] = dict(rank0=allr[0], rank1=allr[1], rank63=allr[-1],
                      all_correct=all(r.get("correct", r.get("bitwise_sum", False)) for r in allr))
        if rank == 0:
            c.log("X", t, json.dumps(res[t])[:1500])
    res["exec_barrier"] = os.environ.get("NEURON_RT_DISABLE_EXECUTION_BARRIER") != "1"
    return res


def phase_s(c: Ctx) -> dict:
    """The startup self-test's l64_mhc cases with MHC_GATHER (the production gather kernels, 64-rank all-gather; rank 0
    contributes y, the others zeros) on every rank in step: {case: value}, max over ranks (<= selftest.TOL)."""
    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import common, mhc
    from glmflash.reference.config import TextConfig
    from glmflash.reference.weights import Checkpoint
    from glmflash.service import selftest as S

    L.MHC_GATHER, L.GATHER_MODE = True, c.a.mode
    dev = c.rt.device(0)
    w_cpu = mhc.shard_hc(Checkpoint(TextConfig.from_model_dir().model_dir), S.LAYER)
    hcd = common.to_device(w_cpu, dev)
    vals = S.l64_mhc_cases_standalone(w_cpu, hcd, dev, c.log if c.rank == 0 else (lambda *x: None), rank=c.rank)
    allv = c.gather_obj(vals)
    worst = {k: max(v[k] for v in allv) for k in vals}
    res = dict(values_max_over_ranks=worst, ok=all(v <= S.TOL for v in worst.values()), tol=S.TOL, mode=c.a.mode)
    if c.rank == 0:
        c.log("S", json.dumps(res))
    return res


def phase_m(c: Ctx) -> dict:
    """C1 plan 10: the latency variants of the fused R-1 MoE kernel against today's, bitwise (self-test arm), and their
    isolated cost."""
    import torch

    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import common, moe_slice as MS
    from glmflash.reference.config import TextConfig
    from glmflash.reference.weights import Checkpoint
    from glmflash.service import selftest as S

    dev = c.rt.device(0)
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    layer = S.L64_MOE_LAYER
    w = common.to_device(L.shard_ffn64(ck, cfg, layer, c.rank), dev)
    norm_w = ck.get(f"layers.{layer}.post_attention_layernorm.weight")
    modes = [m for m in c.a.lat.split(",") if m]
    for m in ["0"] + modes:
        MS.route_lat_kernel(m)
    log = c.log if c.rank == 0 else (lambda *x: None)
    vals = {}
    for m in modes:
        for case in S.l64_moe_lat_cases(w, dev, m, norm_w, log):
            vals[f"{m}:{case.name}"] = case.fn()
    allv = c.gather_obj(vals)
    worst = {k: max(v[k] for v in allv) for k in vals}
    x0 = S._normed_rows(1, 4096, 11, norm_w).to(dev)
    cost = {}
    for m in ["0"] + modes:
        step = c.rt.compile(lambda x, _m=m: (x.float() + MS.route_slice64_partial(x, w["gkp"], w["bias"], w["tab"],
                                                                                    _m)).to(torch.bfloat16))
        f = _chain(step)
        c.rt.wait(f(x0))
        cost[m] = dict(wall_ms=c.wall_ms(f, x0, 40) / SITES)
        d = c.device_ms(f, x0, 40, f"m_{m}")
        cost[m]["device_us_per_call"] = None if d is None else round(d["median"] * 1e3 / SITES, 2)
        if c.rank == 0:
            c.log(f"M cost {m}: {json.dumps(cost[m])}")
    res = dict(values_max_over_ranks=worst, ok=all(v == 0.0 for v in worst.values()), cost_rank0=cost, modes=modes)
    if c.rank == 0:
        c.log("M", json.dumps(res))
    return res


def main_rank(rank, world, a):
    c = Ctx(rank, world, a)
    res = dict(phase=a.phase)
    t0 = time.time()
    res.update({"a": phase_a, "b": phase_b, "c": phase_c, "d": phase_d, "s": phase_s, "x": phase_x,
                "m": phase_m}[a.phase](c))
    res["seconds"] = round(time.time() - t0, 1)
    if rank == 0:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        p = Path(a.out, f"gather_{a.phase}{os.environ.get('GLM_EXEC_BARRIER', '')}.json")
        p.write_text(json.dumps(res, indent=1))
        c.log(f"RESULT {a.phase} {p.name} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")
    c.barrier()
    if a.phase in "asm" and not res["ok"]:
        raise SystemExit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices="abcdsxm", required=True)
    ap.add_argument("--lat", default="shpa,ehpa,ehqa", help="phase m: the latency variants (GLM_L64_MOE_LAT modes)")
    ap.add_argument("--cores", default="0-63")
    ap.add_argument("--port", type=int, default=29810)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--ntff", type=int, default=1)
    ap.add_argument("--mode", default="sbuf")
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/c1p3"))
    a = ap.parse_args()
    a.out = str(Path(a.out).resolve())
    lo, hi = (int(x) for x in a.cores.split("-"))
    from glmflash.neuron.engine.launch import spawn

    return spawn(main_rank, list(range(lo, hi + 1)), a.port, a)


if __name__ == "__main__":
    sys.exit(main())

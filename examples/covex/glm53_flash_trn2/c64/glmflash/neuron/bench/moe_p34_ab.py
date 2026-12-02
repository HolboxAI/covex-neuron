"""i15 plan 34 device A/B: the routed decode-MoE kernel `moe_fp8_rows_tkg` with the last down window's scale-accumulate
on ScalarE scale + GpSimd add at M 64 (candidate, W1; W2 = windows 2 and 3) vs every window on the fused VectorE
scale-accumulate (the parent tree), same core, interleaved processes, bitwise.

Run once per (tree, rep) in its own process with PYTHONPATH naming the tree (each tree with its own
NEURON_LIBTORCH_CACHE_ROOT: the NKI compile cache keys a kernel by its entry function's source only). Only functions
both trees have: `shard_ffn`, `decode_views`, `routed_fp8_active`, `ffn_fp8_active`, `selftest.hot_affinities`. Layer
3, per M the critical EP32 rank of the layer's real routing, the real shard.

  cases per M (64, 32)  "k9": `routed_fp8_active` on 9 items (every local expert from 8 rows, <= 16: one item each),
                        "k1": one item (expert 4 from 8 rows) -> per-item slope (k9 - k1) / 8;
                        "hot": `selftest.hot_affinities` (overflow items); "router": `ffn_fp8_active` (router + slot
                        mapping + kernel + shared: the engine's FFN partial, real routing)
  timing                `runtime.device_bench` device ms per call
  bitwise               (rep 0) every case's output saved; compare: raw fp32 bits tree vs base
  profile (--profile)   one NTFF device profile per case k9 / k1 at M 64 -> neuron-explorer summary-json per-engine
                        active time; per-item engine busy = (k9 - k1) / 8
  plain (--plain)       unprofiled runs after the profile on the same core

    PYTHONPATH=<tree> python <this file> run --tree parent --rep 0 --out-dir D [--profile | --plain]
    python <this file> compare --out-dir D
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

_NEFFS: list[str] = []
ENGINES = ("tensor", "vector", "scalar", "gpsimd", "sync")


def _hook_neffs():
    import libtorch_neuronx_lite.compile.native_backend as nb

    orig = nb._resolve_neff

    def rec(artifact):
        r = orig(artifact)
        _NEFFS.append(r[0])
        return r

    nb._resolve_neff = rec


def affinities(M: int, kind: str, EL: int):
    import torch

    g = torch.Generator().manual_seed(340 + M)
    aff = torch.zeros(M, EL)
    experts = range(EL) if kind == "k9" else (4,)
    for e in experts:
        rows = torch.randperm(M, generator=g)[:8]
        aff[rows, e] = torch.rand(8, generator=g) + 0.1
    return aff


def _profile(fn, args, label: str, out: Path) -> dict:
    import torch

    from glmflash.neuron import runtime as rt

    for _ in range(3):
        rt.wait(fn(*args))
    pdir = Path(tempfile.mkdtemp(prefix=f"prof_{label}_"))
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(pdir), ["system_profile", "device_profile"], [0], None, None)
    try:
        rt.wait(fn(*args))
    finally:
        runtime.stop_profiling()
    sessions = sorted(p for p in pdir.glob("*/*") if p.is_dir())
    for n in dict.fromkeys(_NEFFS):
        shutil.copy(n, sessions[0] / os.path.basename(n))
    keep = out / f"prof_{label}"  # the raw session (NTFF + NEFFs) for host-side analysis
    shutil.copytree(sessions[0], keep)
    r = subprocess.run([rt.EXPLORER, "view", "-d", str(keep), "--output-format", "summary-json", "--disable-ui",
                        "--force"], capture_output=True, text=True, timeout=1200, cwd=tempfile.mkdtemp())
    (out / f"summary_{label}.json").write_text(r.stdout)
    eng = {}
    try:
        dp = next(v for k, v in json.loads(r.stdout).items() if k.startswith("device_profile"))
        for e in ENGINES:
            eng[e] = dict(active_us=round(dp[f"{e}_engine_active_time"] * 1e6, 1),
                          n=dp.get(f"{e}_engine_instruction_count"))
        eng["dma_active_us"] = round(dp["dma_active_time"] * 1e6, 1)
        eng["total_us"] = round(dp["total_time"] * 1e6, 1)
    except Exception as e:  # noqa: BLE001
        eng["error"] = f"{type(e).__name__}: {str(e)[:300]} rc {r.returncode} {r.stderr[-300:]}"
    print("PROFILE_ENGINES", label, json.dumps(eng), flush=True)
    with (out / "profile.jsonl").open("a") as fh:
        fh.write(json.dumps(dict(label=label, engines=eng)) + "\n")
    shutil.rmtree(pdir, ignore_errors=True)
    return eng


def run(a) -> int:
    import torch

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import moe
    from glmflash.neuron.ops import moe_placement as PL
    from glmflash.neuron.ops.common import to_device
    from glmflash.neuron.tests.test_moe import ffn_input
    from glmflash.reference import ops as RO
    from glmflash.reference.config import TextConfig
    from glmflash.reference.weights import Checkpoint
    from glmflash.service import selftest as ST

    torch.set_num_threads(8)
    import torch._dynamo as _dyn

    _dyn.config.cache_size_limit = max(_dyn.config.cache_size_limit, 64)
    tree = Path(moe.__file__).resolve().parents[3]
    src = (tree / "glmflash/neuron/ops/moe_fp8_nki.py").read_text()
    win = next((ln for ln in src.splitlines() if ln.startswith("DN_ACT_POOL_WINDOWS")), "(none: parent)")
    print(f"tree {a.tree} rep {a.rep} root {tree} {win}", flush=True)
    if a.profile:
        _hook_neffs()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    d = rt.device()
    L = 3
    EL = PL.EXPERTS_PER_RANK
    gate = ck.get(f"layers.{L}.mlp.gate.weight")
    bias = ck.get(f"layers.{L}.mlp.gate.e_score_correction_bias")
    owner = PL.owner(L)
    rc = 0

    def crit(x):
        _, idx = RO.router(x.float(), gate, bias, top_k=cfg.top_k, scaling=cfg.routed_scaling_factor, norm=True)
        return int(torch.bincount(torch.tensor([owner[int(e)] for e in idx.reshape(-1)]), minlength=32).argmax())

    def record(case, fn, args, save):
        rec = dict(tree=a.tree, rep=a.rep, case=case)
        try:
            t = time.time()
            y = fn(*args)
            rt.wait(y)
            rec["first_call_s"] = round(time.time() - t, 1)
            if save:
                y2 = fn(*args)
                yc, yc2 = y.cpu().contiguous(), y2.cpu().contiguous()
                rec["deterministic"] = bool(torch.equal(yc.view(torch.int32), yc2.view(torch.int32)))
                rec["finite"] = bool(yc.isfinite().all())
                torch.save(yc, out / f"y_{a.tree}_{case}.pt")
            db = rt.device_bench(fn, *args, iters=a.iters, warm=3)
            rec.update(device_ms=db["total_median_ms"], p90_ms=db["p90_ms"], n_launch=len(db["neffs"]))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
        print("AB", json.dumps(rec), flush=True)
        with (out / "ab.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return "error" not in rec

    ffn = rt.compile(lambda xx, ww: moe.ffn_fp8_active(xx, ww))
    routed = rt.compile(lambda xx, af, ww: moe.routed_fp8_active(xx, af, ww))
    shard_rank, w = None, None
    for M in [int(m) for m in a.M.split(",") if m]:
        x = ffn_input(ck, cfg, L, M)
        rank = crit(x)
        if rank != shard_rank:
            w = None
            wh = moe.shard_ffn(ck, L, rank, 32, cfg, views=False)
            w = to_device(wh, d)
            moe.decode_views(w)
            shard_rank = rank
            del wh
        xd = x.to(d)
        affs = {k: affinities(M, k, EL).to(d) for k in ("k9", "k1")}
        affs["hot"] = ST.hot_affinities(M, EL, seed=M + 4).to(d)
        if a.profile:
            if M == 64:
                for k in ("k9", "k1"):
                    _profile(routed, (xd, affs[k], w), f"{a.tree}_M{M}_{k}", out)
            continue
        if a.plain:
            for _ in range(5):
                rt.wait(routed(xd, affs["k9"], w))
            print(f"PLAIN M{M} ok", flush=True)
            continue
        save = a.rep == 0
        for k in ("k9", "k1", "hot"):
            rc |= 0 if record(f"M{M}_{k}", routed, (xd, affs[k], w), save) else 1
        rc |= 0 if record(f"M{M}_router_r{rank}", ffn, (xd, w), save) else 1
    print("AB_DONE", a.tree, a.rep, "rc", rc, flush=True)
    return rc


def compare(a) -> int:
    import torch

    out = Path(a.out_dir)
    rows = [json.loads(ln) for ln in (out / "ab.jsonl").read_text().splitlines() if ln.strip()]
    trees = list(dict.fromkeys(r["tree"] for r in rows))
    cases = sorted({r["case"] for r in rows})
    med = {}
    res, ok = {"cases": {}, "slope_us": {}}, True
    for c in cases:
        e = {}
        for tr in trees:
            t = [r["device_ms"] for r in rows if r["case"] == c and r["tree"] == tr and r.get("device_ms")]
            med[(tr, c)] = statistics.median(t) if t else None
            e[tr] = dict(ms=med[(tr, c)], all=t)
            if tr != a.base and med[(tr, c)] and med.get((a.base, c)):
                e[tr]["vs_base_pct"] = round(100 * (med[(tr, c)] / med[(a.base, c)] - 1), 2)
            fb, fc = out / f"y_{a.base}_{c}.pt", out / f"y_{tr}_{c}.pt"
            if tr != a.base and fb.exists() and fc.exists():
                yb, yc = torch.load(fb), torch.load(fc)
                same = bool(yb.shape == yc.shape and torch.equal(yb.view(torch.int32), yc.view(torch.int32)))
                e[tr].update(bitwise=same, n_diff=int((yb.view(torch.int32) != yc.view(torch.int32)).sum())
                             if yb.shape == yc.shape else -1, finite=bool(yc.isfinite().all()))
                ok &= same and e[tr]["finite"]
            elif tr != a.base:
                e[tr]["bitwise"] = None
                ok = False
        if any(r.get("error") for r in rows if r["case"] == c):
            ok = False
        res["cases"][c] = e
        print("AB_CMP", c, json.dumps({tr: {k: v for k, v in x.items() if k != "all"} for tr, x in e.items()}),
              flush=True)
    for M in sorted({int(c.split("_")[0][1:]) for c in cases}):
        for tr in trees:
            k9, k1 = med.get((tr, f"M{M}_k9")), med.get((tr, f"M{M}_k1"))
            if k9 and k1:
                res["slope_us"][f"{tr}_M{M}"] = round(1000 * (k9 - k1) / 8, 2)
    print("AB_SLOPE_US", json.dumps(res["slope_us"]), flush=True)
    pf = out / "profile.jsonl"
    if pf.exists():
        prof = {json.loads(ln)["label"]: json.loads(ln)["engines"] for ln in pf.read_text().splitlines() if ln}
        per_item = {}
        for tr in trees:
            p9, p1 = prof.get(f"{tr}_M64_k9"), prof.get(f"{tr}_M64_k1")
            if p9 and p1 and "error" not in p9 and "error" not in p1:
                per_item[tr] = {e: round((p9[e]["active_us"] - p1[e]["active_us"]) / 8, 2) for e in ENGINES}
                per_item[tr]["dma"] = round((p9["dma_active_us"] - p1["dma_active_us"]) / 8, 2)
                per_item[tr]["total"] = round((p9["total_us"] - p1["total_us"]) / 8, 2)
        res["profile_per_item_us_M64"] = per_item
        print("AB_PROFILE_PER_ITEM_US", json.dumps(per_item), flush=True)
    res["ok"] = ok
    (out / "ab_compare.json").write_text(json.dumps(res, indent=1))
    print("AB_CMP_ALL", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("run", "compare"))
    ap.add_argument("--tree", default="cand")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--M", default="64,32")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--base", default="parent")
    ap.add_argument("--out-dir", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/moe_p34_ab"))
    a = ap.parse_args()
    rc = run(a) if a.what == "run" else compare(a)
    sys.stdout.flush()
    os._exit(rc)


if __name__ == "__main__":
    main()

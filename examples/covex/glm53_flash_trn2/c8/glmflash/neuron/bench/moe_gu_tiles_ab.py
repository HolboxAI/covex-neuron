"""Plan 19 (production step): the MoE decode and prefill paths of two source trees on the same core, A/B, bitwise.

Run once per (tree, repeat) in its own process, alternating trees (the job does parent, candidate, parent, ...), with
PYTHONPATH naming the tree; this file only uses functions both trees have (`shard_ffn`, `ffn_auto`,
`routed_fp8_decode`, `prefill_affinities`, `prefill_weights`, `routed_fp8_prefill`), so it runs unchanged on the
parent (input-major w_gu) and on the candidate (w_gu in [128 x 4 KiB] tiles). Layer 3; per M the critical EP32 rank of
the layer's real routing; the real shard (plan 14's 10 prefill slots).

  decode   M 8 / 16 / 32 / 48 / 64: "router" = `moe.ffn_auto` (router + slot mapping + the decode kernel + the shared
           shard: the engine's FFN partial), "hot" = `moe.routed_fp8_decode` on the self-test's hot-expert routing
           (`selftest.hot_affinities`, overflow items above 16 rows)
  prefill  M 4096 / 16384: "ffn" = `moe.ffn_auto` (shared + router + `prefill_affinities` over the 10 prefill slots +
           the FP8 prefill kernel ipz / ipq), "kernel" = `moe.routed_fp8_prefill` on those affinities (the mapping +
           the kernel; a fresh copy of the shared partial for the bitwise output, one reused buffer for timing)
Each case: the output (repeat 0 only, saved for the bitwise comparison) and `runtime.device_bench` device ms.

Give each tree its OWN NEURON_LIBTORCH_CACHE_ROOT: the NKI compile cache keys a kernel by its entry function's source
only, so two trees whose entry wrappers are textually equal share (stale) kernels (j116: c4a24167 vs d0ec9406).

    PYTHONPATH=<tree> python <this file> run --tree parent --rep 0 --out-dir D
    python <this file> compare --out-dir D
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path



def _decode_kernel(moe):
    """The tree's decode routed path: plan 13's dispatch `routed_fp8_decode` where the tree has it, else (plan 23 /
    plan 32: no plan-13 slot kernels) the retained `routed_fp8_active`, the engine's only decode kernel there."""
    return getattr(moe, "routed_fp8_decode", moe.routed_fp8_active)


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
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    d = rt.device()
    L = 3
    gate = ck.get(f"layers.{L}.mlp.gate.weight")
    bias = ck.get(f"layers.{L}.mlp.gate.e_score_correction_bias")
    owner = PL.owner(L)
    shards = {}
    rc = 0

    def shard(rank):
        if rank not in shards:
            shards.clear()
            w = moe.shard_ffn(ck, L, rank, 32, cfg, views=False)
            wd = to_device(w, d)
            moe.decode_views(wd)  # the engine's form: the 9 decode slots are views of the 10-slot stacks
            shards[rank] = wd
        return shards[rank]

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
                torch.save(y.cpu().contiguous(), out / f"y_{a.tree}_{case}.pt")
            db = rt.device_bench(fn, *args, iters=a.iters, warm=3)
            rec.update(device_ms=db["total_median_ms"], p90_ms=db["p90_ms"])
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            rec["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
        print("AB", json.dumps(rec), flush=True)
        with (out / "ab.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return "error" not in rec

    for M in [int(m) for m in a.M.split(",") if m]:
        x = ffn_input(ck, cfg, L, M)
        rank = crit(x)
        w = shard(rank)
        xd = x.to(d)
        rc |= 0 if record(f"dec_M{M}_router_r{rank}", rt.compile(lambda xx, ww: moe.ffn_auto(xx, ww)), (xd, w),
                          a.rep == 0) else 1
        hot = ST.hot_affinities(M, PL.EXPERTS_PER_RANK, seed=M + 4).to(d)
        rc |= 0 if record(f"dec_M{M}_hot_r{rank}", rt.compile(lambda xx, af, ww: _decode_kernel(moe)(xx, af, ww)),
                          (xd, hot, w), a.rep == 0) else 1
    for M in [int(m) for m in a.pf_M.split(",") if m]:
        x = ffn_input(ck, cfg, L, M)
        rank = crit(x)
        w = shard(rank)
        xd = x.to(d)
        rc |= 0 if record(f"pf_M{M}_ffn_r{rank}", rt.compile(lambda xx, ww: moe.ffn_auto(xx, ww)), (xd, w),
                          a.rep == 0) else 1

        def prep(xx, ww):
            sh = moe.shared_partial(xx, ww)
            wts, ids = moe.router(xx, ww)
            return sh, moe.prefill_affinities(wts, ids, ww)

        sh, aff = rt.compile(prep)(xd, w)
        rt.wait(aff)
        w10 = moe.prefill_weights(w)
        kern = rt.compile(lambda xx, af, ww, s: moe.routed_fp8_prefill(xx, af, ww, s))
        if a.rep == 0:  # bitwise output on a fresh shared partial (the kernel consumes it)
            y = kern(xd, aff, w10, sh.clone())
            torch.save(y.cpu().contiguous(), out / f"y_{a.tree}_pf_M{M}_kernel_r{rank}.pt")
        rc |= 0 if record(f"pf_M{M}_kernel_r{rank}", kern, (xd, aff, w10, sh.clone()), False) else 1
    print("AB_DONE", a.tree, a.rep, "rc", rc, flush=True)
    return rc


def compare(a) -> int:
    import torch

    out = Path(a.out_dir)
    rows = [json.loads(ln) for ln in (out / "ab.jsonl").read_text().splitlines() if ln.strip()]
    cases = sorted({r["case"] for r in rows})
    res, ok = {}, True
    for c in cases:
        t = {tr: [r["device_ms"] for r in rows if r["case"] == c and r["tree"] == tr and r.get("device_ms")]
             for tr in (a.base, a.cand)}
        e = {"base_ms": statistics.median(t[a.base]) if t[a.base] else None,
             "cand_ms": statistics.median(t[a.cand]) if t[a.cand] else None,
             "base_all": t[a.base], "cand_all": t[a.cand]}
        if e["base_ms"] and e["cand_ms"]:
            e["cand_vs_base_pct"] = round(100 * (e["cand_ms"] / e["base_ms"] - 1), 2)
        fb, fc = out / f"y_{a.base}_{c}.pt", out / f"y_{a.cand}_{c}.pt"
        if fb.exists() and fc.exists():
            yb, yc = torch.load(fb), torch.load(fc)
            e["bitwise"] = bool(yb.shape == yc.shape and torch.equal(yb.view(torch.int32), yc.view(torch.int32)))
            e["n_diff"] = int((yb.view(torch.int32) != yc.view(torch.int32)).sum()) if yb.shape == yc.shape else -1
            e["finite"] = bool(yc.isfinite().all())
            ok &= e["bitwise"] and e["finite"]
        else:
            e["bitwise"] = None
            ok = False
        ok &= bool(e["base_ms"] and e["cand_ms"])
        res[c] = e
        print("AB_CMP", c, json.dumps({k: v for k, v in e.items() if not k.endswith("_all")}), flush=True)
    (out / "ab_compare.json").write_text(json.dumps(dict(ok=ok, cases=res), indent=1))
    print("AB_CMP_ALL", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("run", "compare"))
    ap.add_argument("--tree", default="cand")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--M", default="8,16,32,48,64")
    ap.add_argument("--pf-M", default="4096,16384")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--base", default="parent")
    ap.add_argument("--cand", default="cand")
    ap.add_argument("--out-dir", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/moe_gu_tiles_ab"))
    a = ap.parse_args()
    rc = run(a) if a.what == "run" else compare(a)
    sys.stdout.flush()
    os._exit(rc)


if __name__ == "__main__":
    main()

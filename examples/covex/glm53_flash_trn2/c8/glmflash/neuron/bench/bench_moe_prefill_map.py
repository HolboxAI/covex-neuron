"""i15 plan 36: the prefill routing map kernel (`moe.prefill_map`, ops/moe_prefill_map_nki.py) against the torch mapping
it replaces, on device, one NeuronCore (LNC2): layer 3, the critical EP32 rank of the real routing (bench_moe's choice),
M gathered rows, the shard's 10 prefill slots.

Arms (each its own compiled region, as the service runs it):
    map_A   the torch mapping: `prefill_affinities` (local_affinities over the 10 slots + the pf_keep select) then
            `prefill_tiles` (torch bookkeeping + nkilib find_nonzero_indices + indexed_flatten) -> (aff, tok, trips)
    map_B   `moe.prefill_map` (one NKI launch) -> (aff, tok, trips)
    ffn_A / ffn_B  the composed prefill FFN partial `moe.ffn_fp8_prefill(x, w, routing=(wts, ids), bf16=True)` (shared
            shard + mapping + the bf16-partial FP8 routed kernel) with MAP_KERNEL off / on
Routing: `real` (the layer's router on bench_moe's ffn inputs, routed on device, as the engine's owner routing gathers
it: wts fp32 | ids as exact fp32) or `hot` (the self-test's hot routing: an uncopied table expert + the copy on every
row).
Modes (comma list):
    check    bitwise: map_B's aff / tok / trips vs map_A's (raw words), ffn_B vs ffn_A, and map_B / ffn_B on three calls
    time     interleaved A/B rounds (--rounds x `runtime.device_bench` of --iters calls each, A then B, then B then A):
             NRT device ms per call; the median over rounds of the per-round medians, and the per-round values
    profile  an NTFF device profile of --prof-iters calls of map_B (then plain calls on the same core)
    selftest the self-test's map case logic (`selftest.moe_prefill_map_compare` on `selftest._moe_prefill_map_region`)
             at M 16384, router and hot routings; exits 1 on a mismatch
One JSON line per record on stdout and in <out-dir>/results.jsonl.

    NEURON_RT_VISIBLE_CORES=0 NEURON_RT_ROOT_COMM_ID=127.0.0.1:<port> timeout 1800 \\
        python -m glmflash.neuron.bench.bench_moe_prefill_map --M 16384,4096 --mode check,time --routing real
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
from pathlib import Path

import torch

import libtorch_neuronx_lite.compile.native_backend as _nb

_NEFFS = []
_resolve = _nb._resolve_neff


def _record(artifact):
    r = _resolve(artifact)
    _NEFFS.append(r[0])
    return r


_nb._resolve_neff = _record

from glmflash.neuron import runtime as rt  # noqa: E402
from glmflash.neuron.ops import moe  # noqa: E402
from glmflash.neuron.ops import moe_placement as PL  # noqa: E402
from glmflash.neuron.ops.common import to_device  # noqa: E402
from glmflash.neuron.tests.test_moe import ffn_input  # noqa: E402
from glmflash.reference import ops as R  # noqa: E402
from glmflash.reference.config import TextConfig  # noqa: E402
from glmflash.reference.weights import Checkpoint  # noqa: E402


def map_a(wts, ids, w):
    aff = moe.prefill_affinities(wts, ids, w)
    tok, trips = moe.prefill_tiles(aff)
    return aff.contiguous(), tok, trips


def map_b(wts, ids, w):
    aff, tok, trips = moe.prefill_map(wts, ids, w)
    return aff, tok, trips


def ffn_a(x, wts, ids, w):
    return moe.ffn_fp8_prefill(x, w, routing=(wts, ids), bf16=True)


def ffn_b(x, wts, ids, w):
    return moe.ffn_fp8_prefill(x, w, routing=(wts, ids), bf16=True)


ARMS = {"map_A": (map_a, False), "map_B": (map_b, True), "ffn_A": (ffn_a, False), "ffn_B": (ffn_b, True)}


def owner_routing(x, w):
    """The engine's owner routing: the router's (wts, ids) packed as [M, 16] fp32 and split (ids exact in fp32)."""
    wts, ids = moe.router(x, w)
    r = torch.cat([wts, ids.to(torch.float32)], 1)
    return r[:, :moe.TOP_K].contiguous(), r[:, moe.TOP_K:].contiguous()


def words(t):
    return t.contiguous().view(torch.int32) if t.dtype in (torch.float32, torch.int32) else t.contiguous().view(
        torch.int16)


def same(a, b) -> bool:
    return tuple(a.shape) == tuple(b.shape) and bool(torch.equal(words(a), words(b)))


class Arm:
    """A compiled arm; MAP_KERNEL is set to the arm's value around every trace and call."""

    def __init__(self, name):
        self.name = name
        self.fn, self.flag = ARMS[name]
        self.f = rt.compile(self.fn)

    def __call__(self, *a):
        old = moe.MAP_KERNEL
        moe.MAP_KERNEL = self.flag
        try:
            return self.f(*a)
        finally:
            moe.MAP_KERNEL = old

    def bench(self, args, iters):
        old = moe.MAP_KERNEL
        moe.MAP_KERNEL = self.flag
        try:
            return rt.device_bench(self.f, *args, iters=iters, warm=2)["total_median_ms"]
        finally:
            moe.MAP_KERNEL = old


def cpu(o):
    return [t.cpu().clone() for t in o] if isinstance(o, (tuple, list)) else [o.cpu().clone()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", default="16384")
    ap.add_argument("--mode", default="check,time")
    ap.add_argument("--routing", default="real", choices=("real", "hot"))
    ap.add_argument("--arms", default="map,ffn")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--prof-iters", type=int, default=2)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--out-dir", default="/tmp/moe_prefill_map_bench")
    a = ap.parse_args()
    torch.set_num_threads(8)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    d = rt.device()
    L = a.layer
    gate = ck.get(f"layers.{L}.mlp.gate.weight")
    bias = ck.get(f"layers.{L}.mlp.gate.e_score_correction_bias")
    rows = []

    def emit(rec):
        print(json.dumps(rec), flush=True)
        rows.append(rec)

    ok = True
    for M in [int(v) for v in a.M.split(",")]:
        x = ffn_input(ck, cfg, L, M)
        _, idx = R.router(x.float(), gate, bias, top_k=cfg.top_k, scaling=cfg.routed_scaling_factor, norm=True)
        owner = PL.owner(L)
        rank = int(torch.bincount(torch.tensor([owner[int(e)] for e in idx.reshape(-1)]), minlength=32).argmax())
        w_cpu = moe.shard_ffn(ck, L, rank, 32, cfg)
        assert moe.map_kernel_ok(M, w_cpu), (M, sorted(w_cpu))
        w = to_device(w_cpu, d)
        xd = x.to(d)
        if a.routing == "real":
            wts, ids = rt.compile(owner_routing)(xd, w)
        else:
            from glmflash.service.selftest import prefill_hot_routing

            EL = PL.EXPERTS_PER_RANK
            table_ids = PL.experts(L, rank)
            hold = PL.holders(L)
            hot = next((e for i in range(EL) for e in [table_ids[(rank + i) % EL]] if len(hold[e]) == 1),
                       table_ids[rank % EL])
            wts, ids = prefill_hot_routing(M, hot, seed=13800 + M + rank, also=PL.copy_expert(L, rank))
            wts, ids = wts.to(d), ids.to(torch.float32).to(d)
        rt.wait(ids)
        info = dict(M=M, layer=L, rank=rank, routing=a.routing)
        if a.mode == "selftest":
            from glmflash.service import selftest as ST

            f = rt.compile(ST._moe_prefill_map_region)
            outs = cpu(f(wts, ids, w))
            dd = ST.moe_prefill_map_compare(outs, PL.python_prefill_affinities(wts.cpu(), ids.cpu(), L, rank))
            ok &= dd["ok"]
            emit(dict(info, selftest=ST.MOE_PREFILL_MAP_CASE, **dd))
            continue
        kinds = [k for k in a.arms.split(",") if k]
        arms = {f"{k}_{s}": Arm(f"{k}_{s}") for k in kinds for s in ("A", "B")}
        args = {"map": (wts, ids, w), "ffn": (xd, wts, ids, w)}
        outs = {}
        for name, arm in arms.items():
            t = time.time()
            o = arm(*args[name[:3]])
            rt.wait(o[-1] if isinstance(o, (tuple, list)) else o)
            outs[name] = cpu(o)
            emit(dict(info, arm=name, first_call_s=round(time.time() - t, 1)))
        tr = outs.get("map_A", [None, None, None])[2]
        if tr is not None:
            tv = tr.view(-1)
            info.update(active=int(tv[:10].sum()), tiles=int(tv[10:20].sum()), nt=tv[10:20].tolist())
        if "check" in a.mode:
            for k in kinds:
                A, B = outs[f"{k}_A"], outs[f"{k}_B"]
                if k == "map":
                    eq = dict(aff=same(B[0].view(M, -1), A[0]), tok=same(B[1], A[1]), trips=same(B[2], A[2]))
                else:
                    eq = dict(out=same(B[0], A[0]), finite=bool(B[0].float().isfinite().all()),
                              dtype=str(B[0].dtype))
                rep = []
                for _ in range(3):
                    o = arms[f"{k}_B"](*args[k])
                    rt.wait(o[-1] if isinstance(o, (tuple, list)) else o)
                    rep.append(all(same(u, v) for u, v in zip(cpu(o), B)))
                eq["deterministic_3"] = all(rep)
                good = all(v for kk, v in eq.items() if kk not in ("dtype",))
                ok &= good
                emit(dict(info, check=f"{k}_B vs {k}_A", bitwise=good, **eq))
        if "time" in a.mode:
            for k in kinds:
                ta, tb = [], []
                for r in range(a.rounds):
                    order = ("A", "B") if r % 2 == 0 else ("B", "A")
                    for s in order:
                        v = arms[f"{k}_{s}"].bench(args[k], a.iters)
                        (ta if s == "A" else tb).append(v)
                ma, mb = statistics.median(ta), statistics.median(tb)
                emit(dict(info, time=k, A_ms=round(ma, 4), B_ms=round(mb, 4), saving_us=round((ma - mb) * 1e3, 1),
                          A_rounds=[round(v, 4) for v in ta], B_rounds=[round(v, 4) for v in tb], iters=a.iters))
        if "profile" in a.mode:
            arm = arms.get("map_B") or Arm("map_B")
            pd = out_dir / f"prof_map_B_M{M}_{a.routing}"
            if pd.exists():
                shutil.rmtree(pd)
            pd.mkdir(parents=True)
            runtime = torch.classes.neuron.Runtime()
            runtime.start_profiling(str(pd), ["system_profile", "device_profile"], [0], None, None)
            for _ in range(a.prof_iters):
                o = arm(*args["map"])
                rt.wait(o[-1])
            runtime.stop_profiling()
            sessions = sorted(p for p in pd.glob("*/*") if p.is_dir())
            for nf in dict.fromkeys(_NEFFS):
                for s in sessions:
                    shutil.copy(nf, s / os.path.basename(nf))
            for _ in range(3):  # plain calls on the profiled core (release the profiler's buffers)
                o = arm(*args["map"])
                rt.wait(o[-1])
            emit(dict(info, profile="map_B", sessions=[str(s) for s in sessions]))
        del w, xd
    with (out_dir / "results.jsonl").open("a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps(dict(all_ok=ok)), flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

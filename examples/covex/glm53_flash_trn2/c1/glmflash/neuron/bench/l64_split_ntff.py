"""C1 plan 2: one 64-rank decode block (D K K K, layers 3-6, real weights, zero caches at position ~8700, 1 row) of the
latency layout (`engine/l64.py`), arm A = the fold (MHC_SPLIT 0) against arm B = fold + split (MHC_SPLIT 1: each
boundary kernel's Sinkhorn in its own `comb20` kernel, issued after the attention / FFN kernel and before the site's
AG(world) + sum), in ONE spawn of 64 ranks:

  1. both arms compiled (one region each), the block output of B bitwise A's on every rank, 3-call determinism;
  2. device ms of the block region on rank 0 (NRT system profile, median of --iters calls, all ranks calling in step),
     arms interleaved A B A B so drift hits both;
  3. one NTFF per arm (system + device profile of 2 calls on core 0; the NEFFs copied into each session) plus
     neuron-explorer summary-json: where the comb20 kernels sit against the in-graph all-gathers (the overlap).

    python -m glmflash.neuron.bench.l64_split_ntff --cores 0-63 --port 29810 --out $VIBESYS_ARTIFACTS_DIR/ntff
-> <out>/split_block.json; exit 0 only if B == A bitwise on every rank and both arms are deterministic.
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
from pathlib import Path

LAYERS = (3, 4, 5, 6)  # the first D K K K block
EXPLORER = "/opt/aws/neuron/bin/neuron-explorer"


def _bits(a, b) -> bool:
    import torch

    a, b = a.detach().cpu(), b.detach().cpu()
    v = torch.int16 if a.element_size() == 2 else torch.int32
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a.contiguous().view(v), b.contiguous().view(v)))


def main_rank(rank, world, a):
    import torch
    import torch._dynamo.config as dc
    import torch.distributed as dist

    import libtorch_neuronx_lite.compile.native_backend as nb

    neffs = []
    resolve = nb._resolve_neff

    def record(artifact):
        r = resolve(artifact)
        neffs.append(r[0])
        return r

    nb._resolve_neff = record
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.engine.launch import logger
    from glmflash.neuron.ops import mhc_l64_nki as ML

    for k in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit", "accumulated_recompile_limit"):
        if hasattr(dc, k):
            setattr(dc, k, 64)
    log = logger(rank)
    ML.split_kernels()  # outside any traced region
    eng = L.L64Decode(rank, world, slots=4, layers=list(LAYERS), log=log if rank == 0 else (lambda *x: None))
    (pat, Ls), = eng.segs
    assert pat == "DKKK", pat
    ws = [eng.w[l_] for l_ in Ls]
    pools = [eng.pools[l_] for l_ in Ls]
    dev = eng.dev
    g = torch.Generator().manual_seed(77)
    s = (torch.randn(1, 4, 4096, generator=g) * 0.5).to(torch.bfloat16).to(dev)
    start = torch.tensor([8700], dtype=torch.int32).to(dev)
    eps = eng.cfg.rms_norm_eps

    def mk(split):
        def blk(st, sl):
            return L.r_block(pat, st, ws, pools, sl, start, eng.nv, 8704, "bf16", eps)

        f = rt.compile(blk)

        def call(slot=1):
            L.MHC_SPLIT = split
            return f(s, eng.slot(slot))

        return call

    arms = {"A": mk(False), "B": mk(True)}
    for t, f in arms.items():  # compile + warm on slot 1 (the KDA state and the caches change in place per call)
        for _ in range(3):
            o = f(1)
        rt.wait(o)
        log(f"arm {t} compiled + warm")
    res = dict(layers=LAYERS, pattern=pat)
    # equality / determinism on identical state: one call of each on its own fresh (zero) slot (j6: no eager writes
    # to pools the kernels wrote)
    eq = {}
    for t, sl in (("A", 2), ("B", 3), ("A2", 0)):
        o = arms[t[0]](sl)
        rt.wait(o)
        eq[t] = o.cpu()
    ok_rank = dict(b_eq_a=_bits(eq["B"], eq["A"]), det_a=_bits(eq["A2"], eq["A"]))
    allok = [None] * world
    dist.all_gather_object(allok, ok_rank)
    gathered = [None] * world
    dist.all_gather_object(gathered, hashlib.sha256(eq["B"].contiguous().view(torch.int16).numpy().tobytes()).hexdigest())
    res.update(b_eq_a_all_ranks=all(x["b_eq_a"] for x in allok), det_all_ranks=all(x["det_a"] for x in allok),
               out_equal_across_ranks=len(set(gathered)) == 1, out_sha=gathered[0])

    # ---- device ms per block call on rank 0 (all ranks call in step)
    times = {"A": [], "B": []}
    for rnd in range(a.rounds):
        for t in ("A", "B"):
            root = None
            if rank == 0:
                root = Path(a.out, f"sys_{t}_{rnd}")
                root.mkdir(parents=True, exist_ok=True)
                rtm = torch.classes.neuron.Runtime()
                rtm.start_profiling(str(root), ["system_profile"], [0], None, None)
            dist.all_reduce(torch.zeros(1))
            for _ in range(a.iters):
                rt.wait(arms[t]())
            if rank == 0:
                rtm.stop_profiling()
            dist.all_reduce(torch.zeros(1))
            if rank == 0:
                try:
                    sess = sorted(q for q in root.glob("*/*") if q.is_dir())
                    exp = root / "trace.json"
                    subprocess.run([EXPLORER, "view", "-d", str(sess[0]), "--output-format", "json",
                                    "--ignore-device-profile", "--system-trace-filter-event-type", "nc_exec_running",
                                    "--output-file", str(exp), "--disable-ui", "--force"], check=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=900)
                    times[t] += [ms for _, ms, _ in rt.device_executions(exp)]
                    shutil.rmtree(root, ignore_errors=True)
                except Exception as e:  # noqa: BLE001
                    log(f"system profile {t} {rnd}: {type(e).__name__}: {e}")
    if rank == 0:
        res["block_device_ms"] = {t: dict(median=statistics.median(v), min=min(v), n=len(v)) if v else None
                                  for t, v in times.items()}
        if times["A"] and times["B"]:
            res["saving_us"] = 1e3 * (statistics.median(times["A"]) - statistics.median(times["B"]))
        log("BLOCK", json.dumps(res))

    # ---- one NTFF per arm (device profile of core 0, 2 calls)
    if a.ntff:
        for t in ("A", "B"):
            root = Path(a.out, f"ntff_{t}")
            if rank == 0:
                root.mkdir(parents=True, exist_ok=True)
                rtm = torch.classes.neuron.Runtime()
                rtm.start_profiling(str(root), ["system_profile", "device_profile"], [0], None, None)
            dist.all_reduce(torch.zeros(1))
            for _ in range(2):
                rt.wait(arms[t]())
            if rank == 0:
                rtm.stop_profiling()
            dist.all_reduce(torch.zeros(1))
            for _ in range(3):  # plain calls after the session (the profiler's memory)
                rt.wait(arms[t]())
            dist.all_reduce(torch.zeros(1))
            if rank == 0:
                sess = sorted(q for q in root.glob("*/*") if q.is_dir())
                for nf in dict.fromkeys(neffs):
                    for sd in sess:
                        shutil.copy(nf, sd / os.path.basename(nf))
                try:
                    r = subprocess.run([EXPLORER, "view", "-d", str(sess[0]), "--output-format", "summary-json",
                                        "--disable-ui", "--force"], capture_output=True, text=True, timeout=900,
                                       cwd=str(root))
                    (root / "summary.json").write_text(r.stdout)
                    log(f"NTFF {t}: {sorted(str(q) for q in root.rglob('*.ntff'))[:4]} summary rc {r.returncode}")
                except Exception as e:  # noqa: BLE001
                    log(f"NTFF {t} summary failed: {e}")
    if rank == 0:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        p = Path(a.out, "split_block.json")
        p.write_text(json.dumps(res, indent=1))
        log(f"split_block.json sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")
    dist.all_reduce(torch.zeros(1))
    if not (res["b_eq_a_all_ranks"] and res["det_all_ranks"]):
        raise SystemExit(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", default="0-63")
    ap.add_argument("--port", type=int, default=29810)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--ntff", type=int, default=1)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/c1p2/ntff"))
    a = ap.parse_args()
    a.out = str(Path(a.out).resolve())
    lo, hi = (int(x) for x in a.cores.split("-"))
    from glmflash.neuron.engine.launch import spawn

    return spawn(main_rank, list(range(lo, hi + 1)), a.port, a)


if __name__ == "__main__":
    sys.exit(main())

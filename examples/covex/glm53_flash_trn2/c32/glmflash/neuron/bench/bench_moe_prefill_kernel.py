"""Round 18: the prefill FP8 MoE kernel alone on device (no shared shard, router or mapping in the timed region): layer
3, the critical EP rank (placement table), M gathered rows. The kernel's inputs are prepared once on device by the
production path (`moe.shared_partial`, `moe.router`, `moe.local_affinities`, `moe.prefill_tiles`); each impl's
`moe_fp8_prefill` then runs on the LNC2 grid through `moe.prefill_kernel_args`, as `moe.routed_fp8_prefill` calls it.

Modes (comma list):
    time     `runtime.device_bench` (NRT device time per call) of each impl
    check    bitwise comparison of every impl's output [M, H] fp32 with the first impl's (raw words)
    profile  an NTFF device profile (system + device) of --prof-iters calls of each impl under --out-dir, with the
             region NEFFs copied into the session (neuron-explorer needs them); afterwards run one plain call on the
             same core to release the profiler's ~2.5 GB
    alias    (plan 4, in-place kernels) the aliasing semantics of every impl: A1 a graph-input `sh` (the self-test
             region's form): is the caller's tensor changed, and is a second call on the same inputs bitwise the first;
             A2 an in-region `sh` (the layer bodies' form) that the region also returns after the kernel: is it still the
             shared partial; A3 the production `moe.ffn_fp8_prefill` region with `moe.PREFILL_KERNEL` = each registry
             impl: bitwise equal to the first impl's and to itself on a repeat
    selftest (plan 4) the startup self-test's MoE prefill cases (`selftest.moe_prefill_m4096` / `_m16384`, routings
             router and hot: its region `_moe_prefill_region`, its inputs, its sparse fp32 reference and its checks) on
             this core for the layer's critical rank, once per registry kernel (`moe.PREFILL_KERNEL`), plus bitwise
             equality of every kernel's output with round 18's (`fp8_prefill`); exits 1 if any case fails
Impls: `tree` (this tree's ops/moe_fp8_prefill_nki.py), `reg:<name>` (the registry kernel `moe._PREFILL[name]`, as
`moe.routed_fp8_prefill` calls it: `fp8_prefill` round 18's, `fp8_prefill_ip` plan 4's in-place kernel,
`fp8_prefill_ipw`) or `name=path/to/kernel_module.py` (a module defining `moe_fp8_prefill`; round 16's kernel as the
control: `git show 69e496b:glmflash/neuron/ops/moe_fp8_prefill_nki.py`). Every impl gets its own fresh copy of `sh`
(the in-place kernels consume it).
Routings: `real` (the layer's router on bench_moe's inputs) or `hot` (the startup self-test's hot-expert routing).
`--sh-dtype bf16` (i15 plan 35): every impl runs on bf16(sh), the BF16-partial kernels' input (`_iprb` / `_iprbh`:
engine.PREFILL_PART "bf16"); the bitwise check then compares bf16 outputs. Mode `profile` also ingests each session
with neuron-explorer (summary-json + parquet under --out-dir) and deletes the raw session (`--keep-ntff` keeps it).

    NEURON_RT_VISIBLE_CORES=24 NEURON_RT_ROOT_COMM_ID=127.0.0.1:<port> \\
        python -m glmflash.neuron.bench.bench_moe_prefill_kernel --M 16384,4096 --impls r16=/tmp/r16_kernel.py,tree \\
        --mode check,time --routing real --out-dir /tmp/kbench
Hold the shared device lock, check that the cores are idle, wrap the run in `timeout`; ops/moe.md "Round 18" has the
round's numbers.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import time
from pathlib import Path

import torch

import libtorch_neuronx_lite.compile.native_backend as _nb

_NEFFS = []  # every region NEFF this process loads (neuron-explorer needs it in the profile session)
_resolve = _nb._resolve_neff


def _record(artifact):
    r = _resolve(artifact)
    _NEFFS.append(r[0])
    return r


_nb._resolve_neff = _record

import nki  # noqa: E402
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki  # noqa: E402

from glmflash.neuron import runtime as rt  # noqa: E402
from glmflash.neuron.ops import moe  # noqa: E402
from glmflash.neuron.ops import moe_placement as PL  # noqa: E402
from glmflash.neuron.ops.common import to_device  # noqa: E402
from glmflash.neuron.tests.test_moe import ffn_input  # noqa: E402
from glmflash.reference import ops as R  # noqa: E402
from glmflash.reference.config import TextConfig  # noqa: E402
from glmflash.reference.weights import Checkpoint  # noqa: E402


def kernels(spec: str) -> dict:
    """{name: wrap_nki(nki.jit(moe_fp8_prefill))} for `tree` and `name=path` entries (built before any trace)."""
    out = {}
    for item in spec.split(","):
        if item.startswith("reg:"):
            out[item] = moe._prefill_kernel(item[4:])
            continue
        if item == "tree":
            from glmflash.neuron.ops.moe_fp8_prefill_nki import moe_fp8_prefill as fn
            out["tree"] = wrap_nki(nki.jit(fn))
            continue
        name, path = item.split("=")
        sp = importlib.util.spec_from_file_location(f"bench_kernel_{name}", path)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        out[name] = wrap_nki(nki.jit(mod.moe_fp8_prefill))
    return out


def prep(x, w, wts, ids):
    """The kernel's inputs from a routing, as `moe.ffn_fp8_prefill` builds them: (sh, aff, tok, trips)."""
    sh = moe.shared_partial(x, w)
    aff, _ = moe.local_affinities(wts, ids, w["slot_ids"])
    tok, trips = moe.prefill_tiles(aff)
    return sh, aff, tok, trips


def prep_real(x, w):
    wts, ids = moe.router(x, w)
    return prep(x, w, wts, ids)


def kernel_call(k):
    def fn(x, w, sh, aff, tok, trips):
        return k[moe.KERNEL_PROGS](*moe.prefill_kernel_args(x, aff, w, sh, tok, trips))[0]

    return fn


def alias_checks(kern, xd, w, sh_cpu, aff, tok, trips, d, info) -> list:
    """Mode `alias` (module docstring): A1 / A2 per impl, A3 per registry impl. -> result rows."""
    rows = []
    for name, k in kern.items():
        call = kernel_call(k)
        f = rt.compile(call)
        shd = sh_cpu.to(d)
        o1 = f(xd, w, shd, aff, tok, trips)
        rt.wait(o1)
        o1 = o1.cpu().clone()
        sh_after = shd.cpu()
        o2 = f(xd, w, shd, aff, tok, trips)
        rt.wait(o2)
        o2 = o2.cpu().clone()

        def region(x, w, aff, tok, trips):
            sh = moe.shared_partial(x, w)
            o = call(x, w, sh, aff, tok, trips)
            return o, sh.contiguous()

        g = rt.compile(region)
        o3, sh3 = g(xd, w, aff, tok, trips)
        rt.wait(o3)
        o3, sh3 = o3.cpu().clone(), sh3.cpu().clone()
        eq = lambda a, b: bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))  # noqa: E731
        rec = dict(info, alias=name, a1_input_unchanged=eq(sh_after, sh_cpu), a1_repeat_equal=eq(o1, o2),
                   a2_sh_still_shared_partial=eq(sh3, sh_cpu), a2_sh_equals_out=eq(sh3, o3),
                   a2_out_equals_a1_out=eq(o3, o1), finite=bool(o1.isfinite().all()))
        print(json.dumps(rec), flush=True)
        rows.append(rec)
    reg = [n[4:] for n in kern if n.startswith("reg:")]
    outs = {}
    old = moe.PREFILL_KERNEL
    try:
        for name in reg:
            moe.PREFILL_KERNEL = name
            f = rt.compile(lambda x, w: moe.ffn_fp8_prefill(x, w))
            a = f(xd, w)
            rt.wait(a)
            a = a.cpu().clone()
            b = f(xd, w)
            rt.wait(b)
            outs[name] = a
            rec = dict(info, ffn=name, a3_repeat_equal=bool(torch.equal(a.view(torch.int32), b.cpu().view(torch.int32))),
                       a3_equal_first=bool(torch.equal(a.view(torch.int32), outs[reg[0]].view(torch.int32))),
                       finite=bool(a.isfinite().all()))
            print(json.dumps(rec), flush=True)
            rows.append(rec)
    finally:
        moe.PREFILL_KERNEL = old
    return rows


def selftest_kernels() -> tuple:
    """The registry kernels mode `selftest` runs: $GLM_BENCH_SELFTEST_KERNELS (comma list; plan 16) or every one;
    round 18's `fp8_prefill` always (the bitwise reference)."""
    env = os.environ.get("GLM_BENCH_SELFTEST_KERNELS")
    names = tuple(n for n in env.split(",") if n) if env else moe.PREFILL_KERNELS
    assert all(n in moe.PREFILL_KERNELS for n in names), names
    return tuple(dict.fromkeys(("fp8_prefill",) + names))


def selftest_cases(ck, cfg, L: int, rank: int, d) -> bool:
    """Mode `selftest` (module docstring). -> True when every case passes on every kernel and they are bitwise equal."""
    from glmflash.service import selftest as ST

    w_ffn = moe.shard_ffn(ck, L, rank, 32, cfg)
    wd = to_device(w_ffn, d)
    norm_w = ck.get(f"layers.{L}.post_attention_layernorm.weight")
    EL = w_ffn["w_gu"].shape[0]
    table_ids = PL.experts(L, rank)
    ok = True
    for test in ST.MOE_PREFILL_TESTS:
        M = ST.MOE_PREFILL_M[test]
        for routing in ST.MOE_PREFILL_ROUTINGS:
            x = ST._normed_rows(M, moe.HIDDEN, seed=13000 + M, norm_w=norm_w)
            g = torch.Generator().manual_seed(13100 + M + rank)
            sh = torch.randn(M, moe.HIDDEN, generator=g) * 0.05
            copy_slot = "pf_slot_ids" in w_ffn  # plan 14: the 10 prefill slots (as the service self-test, i15 plan 6)
            if routing == "router":
                wts, ids = moe.router(x, w_ffn)
            elif copy_slot:  # an uncopied table expert on every row + this rank's copy on every row
                hold = PL.holders(L)
                hot = next((e for i in range(EL) for e in [table_ids[(rank + i) % EL]] if len(hold[e]) == 1),
                           table_ids[rank % EL])
                wts, ids = ST.prefill_hot_routing(M, hot, seed=13200 + M + rank, also=PL.copy_expert(L, rank))
            else:
                wts, ids = ST.prefill_hot_routing(M, table_ids[rank % EL], seed=13200 + M + rank)
            aff = (PL.python_prefill_affinities if copy_slot else PL.python_affinities)(wts, ids, L, rank)
            rows = ST.prefill_reference_rows(aff)
            ref = ST.moe_prefill_reference(x, moe.prefill_weights(w_ffn) if copy_slot else w_ffn, aff, sh, rows)
            unrouted = (aff == 0).all(1)
            ys = {}
            old = moe.PREFILL_KERNEL
            try:
                for name in sorted(selftest_kernels(), key=lambda n: n != "fp8_prefill"):  # round 18's first
                    moe.PREFILL_KERNEL = name
                    fn = rt.compile(lambda *a: ST._moe_prefill_region(*a))
                    y, aff_dev = fn(x.to(d), wts.to(d), ids.to(d), sh.to(d, copy=True), wd)
                    y, aff_dev = y.cpu().float(), aff_dev.cpu()
                    exact = ST.bits_equal(aff_dev, aff)
                    sh_kept = ST.bits_equal(y[unrouted], sh[unrouted])
                    finite = bool(y.isfinite().all())
                    err = ST._rel(y[rows] - sh[rows], ref - sh[rows]) if exact and sh_kept and finite else float("inf")
                    ys[name] = y
                    passed = err <= ST.tol_of(test)
                    ok &= passed
                    rec = dict(selftest=f"{test}_{routing}", kernel=name, M=M, rank=rank, mapping_exact=exact,
                               unrouted_equal_sh=sh_kept, finite=finite, rel_err=err, tol=ST.tol_of(test),
                               passed=passed, bitwise_equal_round18=(ST.bits_equal(y, ys["fp8_prefill"])
                                                                     if "fp8_prefill" in ys else None))
                    print(json.dumps(rec), flush=True)
            finally:
                moe.PREFILL_KERNEL = old
            if "fp8_prefill" in ys:
                for name, y in ys.items():
                    same = ST.bits_equal(y, ys["fp8_prefill"])
                    ok &= same
                    print(json.dumps(dict(selftest=f"{test}_{routing}", kernel=name, vs="fp8_prefill",
                                          bitwise_equal=same)), flush=True)
    return ok


def ingest(sessions, dst: Path) -> list:
    """neuron-explorer summary-json and parquet ingest of every profile session into dst/<i> -> return codes."""
    import subprocess
    import tempfile

    rcs = []
    for i, s in enumerate(sessions):
        d = dst / str(i)
        d.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([rt.EXPLORER, "view", "-d", str(s), "--output-format", "summary-json", "--disable-ui",
                            "--force"], capture_output=True, text=True, timeout=1200, cwd=tempfile.mkdtemp())
        (d / "summary.json").write_text(r.stdout)
        r2 = subprocess.run([rt.EXPLORER, "view", "-d", str(s), "--ingest-only", "--data-path", str(d / "parquet"),
                             "--display-name", f"{dst.name}_{i}", "--force"], capture_output=True, text=True,
                            timeout=1800, cwd=tempfile.mkdtemp())
        rcs.append((r.returncode, r2.returncode, r2.stderr[-300:]))
    return rcs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", default="16384")
    ap.add_argument("--impls", default="tree")
    ap.add_argument("--mode", default="time")
    ap.add_argument("--routing", default="real", choices=("real", "hot"))
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--prof-iters", type=int, default=2)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--out-dir", default="/tmp/moe_prefill_kernel_bench")
    ap.add_argument("--sh-dtype", default="fp32", choices=("fp32", "bf16"))
    ap.add_argument("--keep-ntff", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(8)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kern = kernels(a.impls)
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    d = rt.device()
    L, EL = a.layer, PL.EXPERTS_PER_RANK
    gate = ck.get(f"layers.{L}.mlp.gate.weight")
    bias = ck.get(f"layers.{L}.mlp.gate.e_score_correction_bias")
    rows = []
    if a.mode == "selftest":
        rank = int(os.environ.get("GLM_BENCH_RANK", "12"))  # round 18's critical rank of layer 3
        ok = selftest_cases(ck, cfg, L, rank, d)
        print(json.dumps(dict(selftest="all", passed=ok)), flush=True)
        raise SystemExit(0 if ok else 1)
    for M in [int(v) for v in a.M.split(",")]:
        x = ffn_input(ck, cfg, L, M)
        _, idx = R.router(x.float(), gate, bias, top_k=cfg.top_k, scaling=cfg.routed_scaling_factor, norm=True)
        owner = PL.owner(L)
        per_rank = torch.bincount(torch.tensor([owner[int(e)] for e in idx.reshape(-1)]), minlength=32)
        rank = int(per_rank.argmax())  # the critical rank of the real routing (bench_moe's choice)
        w = to_device(moe.shard_ffn(ck, L, rank, 32, cfg), d)
        xd = x.to(d)
        if a.routing == "real":
            sh, aff, tok, trips = rt.compile(prep_real)(xd, w)
        else:
            from glmflash.service.selftest import prefill_hot_routing

            wts, ids = prefill_hot_routing(M, int(PL.experts(L, rank)[rank % EL]), seed=13200 + M + rank)
            sh, aff, tok, trips = rt.compile(prep)(xd, w, wts.to(d), ids.to(d))
        rt.wait(trips)
        sh_cpu = sh.cpu().clone()  # each impl runs on its own copy: the in-place kernels consume theirs
        if a.sh_dtype == "bf16":  # i15 plan 35: the BF16-partial kernels' input (one rounding of the fp32 partial)
            sh_cpu = sh_cpu.to(torch.bfloat16)
        tr = trips.cpu().view(-1)
        info = dict(M=M, layer=L, rank=rank, routing=a.routing, sh_dtype=a.sh_dtype, tiles=int(tr[EL:2 * EL].sum()),
                    active=int(tr[:EL].sum()), nt=tr[EL:2 * EL].tolist())
        outs = {}
        if "alias" in a.mode:
            rows += alias_checks(kern, xd, w, sh_cpu, aff, tok, trips, d, info)
        for name, k in kern.items():
            f = rt.compile(kernel_call(k))
            sh = sh_cpu.to(d)
            t = time.time()
            o = f(xd, w, sh, aff, tok, trips)
            rt.wait(o)
            rec = dict(info, impl=name, first_call_s=round(time.time() - t, 1))
            if "check" in a.mode:
                outs[name] = o.cpu().clone()
            if "time" in a.mode:
                db = rt.device_bench(f, xd, w, sh, aff, tok, trips, iters=a.iters, warm=2)
                rec.update(device_ms=db["total_median_ms"], device_p90_ms=db["p90_ms"])
            if "profile" in a.mode:
                pd = out_dir / f"prof_{name}_M{M}_{a.routing}"
                if pd.exists():
                    shutil.rmtree(pd)
                pd.mkdir(parents=True)
                runtime = torch.classes.neuron.Runtime()
                runtime.start_profiling(str(pd), ["system_profile", "device_profile"], [0], None, None)
                for _ in range(a.prof_iters):
                    rt.wait(f(xd, w, sh, aff, tok, trips))
                runtime.stop_profiling()
                sessions = sorted(p for p in pd.glob("*/*") if p.is_dir())
                for nf in dict.fromkeys(_NEFFS):
                    for s in sessions:
                        shutil.copy(nf, s / os.path.basename(nf))
                rec["prof_sessions"] = [str(s) for s in sessions]
                if not a.keep_ntff:  # i15 plan 35: summary-json + parquet only (the job's output cap)
                    rec["prof_ingest"] = ingest(sessions, out_dir / f"ntff_{name}_M{M}_{a.routing}")
                    shutil.rmtree(pd, ignore_errors=True)
            print(json.dumps(rec), flush=True)
            rows.append(rec)
        names = list(outs)
        for n in names[1:]:
            ref, o = outs[names[0]], outs[n]
            same = o.shape == ref.shape and bool(torch.equal(o.view(torch.int32), ref.view(torch.int32)))
            rec = dict(info, check=f"{n} vs {names[0]}", bitwise_equal=same,
                       n_diff_words=int((o.view(torch.int32) != ref.view(torch.int32)).sum()),
                       finite=bool(o.isfinite().all()))
            print(json.dumps(rec), flush=True)
            rows.append(rec)
        del w, xd
    with (out_dir / "results.jsonl").open("a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()

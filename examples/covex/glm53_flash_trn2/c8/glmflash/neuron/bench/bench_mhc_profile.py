"""Round 19 (plan 1): device timings and NTFF device profiles of the decode mHC kernels, as one command job.

    python -m glmflash.neuron.bench.bench_mhc_profile --impls fused17[,fused20] --N 1,2 [--prof-N 1] \
        [--out $VIBESYS_ARTIFACTS_DIR]

Steps (each a fresh subprocess with its working directory in a new temp dir, bounded by `timeout`):
  1. bench (per impl, in --impls order): `bench_mhc_head --kinds mhc_pre,mhc_boundary,mhc_post --impls <impl> --N
     <N>` -> <out>/mhc.jsonl (device_ms = NRT device time per call; the same seeded inputs for every impl);
  2. profile (`--profile-one`): for each impl and kind at --prof-N rows, the kernel's region is compiled and warmed,
     3 calls are captured under the NRT device profiler (system + device profile), the NEFFs the process loaded are
     copied into the session, and `neuron-explorer view` writes summary-json and the instruction-level JSON export
     (<out>/prof/<impl>_<kind>_n<N>/). One plain call afterwards releases the profiler's notification memory.
Nothing here changes what the kernels compute; it only times and traces them.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPLORER = "/opt/aws/neuron/bin/neuron-explorer"
KINDS = ("mhc_pre", "mhc_boundary", "mhc_post")


_PRIVATE = None


def _env():
    """The job's environment. The persistent libtorch / NKI compile caches are shared with other containers (the
    service's check), whose cached modules reference NKI kernel binaries under THEIR /var/tmp: a hit here fails with
    NCC_EVRF059 (NOTES.md). This job compiles with job-private libtorch / NKI caches (the shared caches are neither
    read nor purged)."""
    global _PRIVATE
    if _PRIVATE is None:
        _PRIVATE = tempfile.mkdtemp(prefix="mhcjob_cache_")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["NEURON_RT_ROOT_COMM_ID"] = "127.0.0.1:64100"  # plan 1's port (the lead's allocation)
    for k, sub in (("NEURON_LIBTORCH_CACHE_ROOT", "libtorch"), ("NKI_COMPILE_CACHE_URL", "nki"),
                   ("NKI_TRACE_CACHE_URL", "nki-trace"), ("HOME", "home")):
        env[k] = os.path.join(_PRIVATE, sub)
        os.makedirs(env[k], exist_ok=True)
    return env


def _run(argv, timeout_s, log):
    cwd = tempfile.mkdtemp(prefix="mhcjob_")
    t0 = time.time()
    print(f"[{time.strftime('%T')}] run (cwd {cwd}, timeout {timeout_s}s): {' '.join(argv)}", flush=True)
    with open(log, "a") as fh:
        r = subprocess.run(["timeout", str(timeout_s)] + argv, cwd=cwd, env=_env(), stdout=fh, stderr=subprocess.STDOUT)
    print(f"[{time.strftime('%T')}] rc {r.returncode} after {time.time() - t0:.0f}s (log {log})", flush=True)
    return r.returncode


def profile_one(impl: str, kind: str, n: int, out_dir: Path) -> None:
    """Runs in its own process: compile + warm one kernel region, capture 3 calls with the device profile."""
    import libtorch_neuronx_lite.compile.native_backend as nb
    import torch

    neffs = []
    resolve = nb._resolve_neff

    def record(artifact):
        r = resolve(artifact)
        neffs.append(r[0])
        return r

    nb._resolve_neff = record
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import mhc
    from glmflash.neuron.ops.common import to_device
    from glmflash.reference.config import TextConfig
    from glmflash.reference.weights import Checkpoint

    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    d = rt.device()
    eps = cfg.rms_norm_eps
    w = mhc.shard_hc(ck, 5)
    wa, wf = to_device(w["attn"], d), to_device(w["ffn"], d)
    norm, pnorm = w["in_norm"].to(d), w["post_norm"].to(d)
    g = torch.Generator().manual_seed(0)
    s = (torch.randn(n, 4, cfg.hidden_size, generator=g) * 0.5).to(torch.bfloat16).to(d)
    y = (torch.randn(n, cfg.hidden_size, generator=g) * 0.3).to(d)
    pre_norm, post_pre_norm, post_cf = mhc.decode_kernels(impl)
    if kind == "mhc_pre":
        f, args = rt.compile(lambda st, ww, nw: pre_norm(st, ww, nw, eps)), (s, wa, norm)
    elif kind == "mhc_boundary":
        cf0 = rt.compile(lambda st, ww, nw: pre_norm(st, ww, nw, eps))(s, wa, norm)[1]
        f, args = rt.compile(lambda yy, st, cf: post_pre_norm(yy, st, cf, wf, pnorm, eps)), (y, s, cf0)
    else:
        cf1 = rt.compile(lambda st, ww, nw: pre_norm(st, ww, nw, eps))(s, wf, pnorm)[1]
        f, args = rt.compile(lambda yy, st, cf: post_cf(yy, st, cf)), (y, s, cf1)
    for _ in range(5):
        rt.wait(f(*args))
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(out_dir), ["system_profile", "device_profile"], [0], None, None)
    for _ in range(3):
        rt.wait(f(*args))
    runtime.stop_profiling()
    sessions = sorted(p for p in out_dir.glob("*/*") if p.is_dir())
    print(f"profiled {impl} {kind} n{n}: sessions {[str(p) for p in sessions]}", flush=True)
    print(f"NTFF: {sorted(str(p) for p in out_dir.rglob('*.ntff'))}", flush=True)
    for nf in dict.fromkeys(neffs):
        for sdir in sessions:
            shutil.copy(nf, sdir / os.path.basename(nf))
    print(f"NEFFs copied: {list(dict.fromkeys(neffs))}", flush=True)
    for _ in range(3):  # unprofiled calls: release the profiler's notification memory on the core
        rt.wait(f(*args))
    for sdir in sessions:
        for fmt, extra, name in (("summary-json", [], "summary.json"),
                                 ("json", ["--output-file", str(out_dir / "trace.json")], None)):
            try:
                r = subprocess.run([EXPLORER, "view", "-d", str(sdir), "--output-format", fmt, "--disable-ui",
                                    "--force"] + extra, capture_output=True, text=True, timeout=900, cwd=str(out_dir))
                if name:
                    (out_dir / name).write_text(r.stdout)
                print(f"neuron-explorer {fmt} rc {r.returncode} stdout {len(r.stdout)} B; stderr {r.stderr[-400:]}",
                      flush=True)
            except Exception as e:  # noqa: BLE001 - keep the session files for an offline view
                print(f"neuron-explorer {fmt} failed: {e}", flush=True)
        break
    tr = out_dir / "trace.json"
    if tr.exists():
        subprocess.run(["gzip", "-f", str(tr)], check=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--impls", default="fused17")
    ap.add_argument("--N", default="1,2")
    ap.add_argument("--prof-N", default="1")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/bench/mhc_profile"))
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--no-profile", action="store_true")
    ap.add_argument("--profile-one", nargs=3, metavar=("IMPL", "KIND", "N"))
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    if a.profile_one:
        impl, kind, n = a.profile_one
        profile_one(impl, kind, int(n), out)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    rcs = {}
    for impl in a.impls.split(","):  # impl by impl: the first one's rows and profiles land whatever the next does
        if not a.no_bench:
            rcs[f"bench_{impl}"] = _run([sys.executable, "-m", "glmflash.neuron.bench.bench_mhc_head", "--kinds",
                                         a.kinds, "--impls", impl, "--N", a.N, "--out", str(out / "mhc.jsonl")], 1800,
                                        out / f"bench_{impl}.log")
        if a.no_profile:
            continue
        for kind in a.kinds.split(","):
            for n in a.prof_N.split(","):
                tag = f"{impl}_{kind}_n{n}"
                rcs[tag] = _run([sys.executable, "-m", "glmflash.neuron.bench.bench_mhc_profile", "--profile-one",
                                 impl, kind, n, "--out", str(out / "prof" / tag)], 1200, out / f"prof_{tag}.log")
    print(json.dumps(rcs), flush=True)
    (out / "rcs.json").write_text(json.dumps(rcs))
    if (out / "mhc.jsonl").exists():
        print((out / "mhc.jsonl").read_text(), flush=True)
    return 0 if all(v == 0 for v in rcs.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

"""Plan 9 (glm-8k1k-i15-gpu) job 1: the DSA decode attention kernel alone on one LNC2 core, four arms on the same
inputs (`dsa_decode_nki`):

  K0  `dsa_decode_tkg_k0`  the control: round 8's P x lat (P [128 pools, Hl] stationary, token-major lat moving)
  K1  `dsa_decode_tkg_k1`  the flipped P x lat (lat chunk [128 pools, 128 d] stationary, P moving; 4 exact transposes
                           back to o_lat); the production entry `dsa_decode_tkg` is this arm
  K2  `dsa_decode_tkg_k2`  K1 + softmax groups of 4 rows over the same 8 gather buffers
  K3  `dsa_decode_tkg_k3`  K1 + W_uv applied in the kernel (o [B, Hl, 256]; w_uvT = w_uv^T [Hl, 512, 256])

Inputs: layer 3, TP rank 0 of 8 (real projection weights): q_lat = einsum(q, W_uk) / 16 of normed random rows, a
filled (random bf16) latent cache of the service's geometry (17 slots, Cmax 9216), and the gather list (idxT, orow,
bias) from the production bf16 front kernel on the plan-6 front bench's inputs (`bench_dsa_front_b16.inputs`: rows in
the last 600 tokens of the bucket at every pool phase, real pooled keys). Cases B 16 / 8 x C 8704 / 9216.

Phases (one process each; the job script runs them in order):
  time     per case: SHA-256 of every arm's output, K1 / K2 vs K0 bitwise, K3 vs bf16(einsum(K0, W_uv)) (fp32 sum),
           K1 / K2 3x bitwise repeat; then `runtime.device_bench` device us of the arms interleaved x --rounds; the
           verdict (KILL if the best of K1 / K2 saves < 15 us at B 16); the best arm -> <out>/best_arm.txt
  profile  one NTFF device profile of K0 and of the best arm at B 16 / C 9216 (summary-json engine split, the session
           + NEFFs copied to <out>/prof_<arm> for host-side ingestion)
  plain    a plain run of every arm (ends the profiling job: plan 6 found a device-profile leak otherwise)
Rows -> <out>/decode_pv.jsonl; prints `DECODE_PV {...}` lines.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import torch

S_SLOTS, CMAX = 17, 9216
CASES = ((16, 8704), (16, 9216), (8, 8704), (8, 9216))
ARMS = ("k0", "k1", "k2", "k3")
ENGINES = ("tensor", "vector", "scalar", "gpsimd", "sync")
_NEFFS: list[str] = []


def _sha(*ts) -> str:
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _bits(t):
    return t.detach().cpu().contiguous().view(torch.int16)


def _kernels():
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from glmflash.neuron.ops import dsa_decode_nki as K

    return {a: wrap_nki(nki.jit(getattr(K, f"dsa_decode_tkg_{a}"))) for a in ARMS}


def _attn(kern, *args):
    from glmflash.neuron.ops import dsa

    return kern[dsa.DECODE_PROGS](*args)


def _front(q16, wf, pk_rows, slots, pos, P):
    from glmflash.neuron.ops import dsa

    return dsa._FRONT_B16[dsa.DECODE_PROGS](q16, wf, pk_rows, slots, pos, n_pools=P, debug=0)


def case_inputs(B: int, C: int, w, dev, compile_):
    """Device args per arm for one case: {arm: tuple}, plus the CPU w_uv."""
    from glmflash.neuron.bench.bench_dsa_front_b16 import inputs
    from glmflash.neuron.ops import dsa
    from glmflash.service import selftest as st

    seed = 600 + B + C
    q32, q16, wf, pk32, pk16, slots, pos = inputs(B, C, w, seed)
    x = st._normed_rows(B, dsa.HIDDEN, seed + 1).view(B, dsa.HIDDEN)  # the same rows as inputs()
    q = dsa.project(x, w)[0]
    q_lat = (torch.einsum("bhd,hdr->bhr", q, w["w_uk"]) * dsa.SCALE).to(torch.bfloat16).contiguous()
    g = torch.Generator().manual_seed(seed + 7)
    lat = torch.randn(S_SLOTS, CMAX, dsa.KV_LORA, generator=g).to(torch.bfloat16)
    D = lambda t: t.to(dev)  # noqa: E731
    P = C // dsa.KPOOL
    front = compile_(functools.partial(_front, P=P))
    idxT, orow, bias = front(D(q16), D(wf), D(pk16.view(S_SLOTS, -1)), D(slots), D(pos))[:3]
    lat_rows = D(lat.view(S_SLOTS * CMAX // dsa.KPOOL, dsa.KPOOL * dsa.KV_LORA))
    base = (D(q_lat), lat_rows, idxT, orow, bias)
    w_uvT = D(w["w_uv"].transpose(1, 2).contiguous())
    args = {a: base for a in ARMS}
    args["k3"] = base + (w_uvT,)
    n_sel = int((bias[:, :].cpu().view(128, B, 5)[:, :, :4] == 0).sum())
    return args, w["w_uv"], dict(pos=pos.tolist(), n_sel_total=n_sel)


def emit(out: Path, r: dict) -> None:
    with open(out / "decode_pv.jsonl", "a") as fh:
        fh.write(json.dumps(r) + "\n")
    print("DECODE_PV", json.dumps(r), flush=True)


def phase_time(out: Path, rounds: int, iters: int, cpu: bool) -> int:
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import dsa
    from glmflash.reference.weights import Checkpoint

    dev = torch.device("cpu") if cpu else rt.device(0)
    compile_ = (lambda f: f) if cpu else rt.compile
    w = dsa.shard_dsa(Checkpoint(), 3, 0, 8)
    K = _kernels()
    ok_all, timing = True, {}
    for B, C in (CASES[:1] if cpu else CASES):
        args, w_uv, info = case_inputs(B, C, w, dev, compile_)
        fns = {a: compile_(functools.partial(_attn, K[a])) for a in ARMS}
        o = {a: fns[a](*args[a]).cpu() for a in ARMS}
        reps = {a: all(torch.equal(_bits(fns[a](*args[a])), _bits(o[a])) for _ in range(3)) for a in ("k1", "k2")}
        yref = torch.einsum("bhr,hvr->bhv", o["k0"].float(), w_uv.float())
        y0 = yref.to(torch.bfloat16)
        r = dict(kind="check", B=B, C=C, **info,
                 sha={a: _sha(o[a]) for a in ARMS},
                 k1_bitwise_k0=bool(torch.equal(_bits(o["k1"]), _bits(o["k0"]))),
                 k2_bitwise_k0=bool(torch.equal(_bits(o["k2"]), _bits(o["k0"]))),
                 k1_diff_elems=int((_bits(o["k1"]) != _bits(o["k0"])).sum()),
                 k1_max_abs_diff=float((o["k1"].float() - o["k0"].float()).abs().max()),
                 k1_rel_vs_k0=float((o["k1"].float() - o["k0"].float()).norm() / o["k0"].float().norm()),
                 k3_diff_elems_vs_einsum_bf16=int((_bits(o["k3"]) != _bits(y0)).sum()),
                 k3_rel_vs_einsum_fp32=float((o["k3"].float() - yref).norm() / yref.norm()),
                 repeat_3x_bitwise=reps, finite=bool(all(o[a].float().isfinite().all() for a in ARMS)))
        r["ok"] = bool(r["finite"] and all(reps.values()) and r["k1_rel_vs_k0"] <= 1e-3
                       and r["k3_rel_vs_einsum_fp32"] <= 4e-3)
        ok_all &= r["ok"]
        emit(out, r)
        if cpu:
            continue
        for rd in range(rounds):
            for a in ARMS:
                d = rt.device_bench(fns[a], *args[a], iters=iters, warm=3)
                us = 1e3 * d["total_median_ms"]
                timing.setdefault((B, C, a), []).append(us)
                emit(out, dict(kind="time", B=B, C=C, arm=a, round=rd, device_us=round(us, 2),
                               p90_us=round(1e3 * d["p90_ms"], 2)))
                shutil.rmtree(d["prof_dir"], ignore_errors=True)
    if cpu:
        return 0 if ok_all else 1
    summ = []
    for B, C in CASES:
        med = {a: statistics.median(timing[(B, C, a)]) for a in ARMS}
        summ.append(dict(kind="summary", B=B, C=C, **{f"{a}_us": round(med[a], 2) for a in ARMS},
                         **{f"{a}_saves_us": round(med["k0"] - med[a], 2) for a in ARMS[1:]},
                         all_us={a: [round(v, 1) for v in timing[(B, C, a)]] for a in ARMS}))
        emit(out, summ[-1])
    s16 = [s for s in summ if s["B"] == 16]
    best = max(("k1", "k2"), key=lambda a: min(s[f"{a}_saves_us"] for s in s16))
    save = min(s[f"{best}_saves_us"] for s in s16)
    (out / "best_arm.txt").write_text(best)
    emit(out, dict(kind="verdict", rule="best of K1 / K2 saves >= 15 us per call at B 16 (both C)", best=best,
                   best_saves_us_b16_min=save, verdict="KILL" if save < 15.0 else "PASS", checks_ok=ok_all))
    return 0 if ok_all else 1


def _json_objects(txt: str) -> list:
    dec, i, out = json.JSONDecoder(), 0, []
    while i < len(txt):
        while i < len(txt) and txt[i].isspace():
            i += 1
        if i >= len(txt) or txt[i] != "{":
            break
        o, i = dec.raw_decode(txt, i)
        out.append(o)
    return out


def _hook_neffs():
    import libtorch_neuronx_lite.compile.native_backend as nb

    if getattr(nb, "_p9_hooked", False):
        return
    nb._p9_hooked = True
    orig = nb._resolve_neff

    def rec(artifact):
        r = orig(artifact)
        _NEFFS.append(r[0])
        return r

    nb._resolve_neff = rec


def phase_profile(out: Path, arms: list[str], B: int = 16, C: int = 9216) -> int:
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import dsa
    from glmflash.reference.weights import Checkpoint

    _hook_neffs()
    dev = rt.device(0)
    w = dsa.shard_dsa(Checkpoint(), 3, 0, 8)
    K = _kernels()
    args, _, _ = case_inputs(B, C, w, dev, rt.compile)
    for a in arms:
        fn = rt.compile(functools.partial(_attn, K[a]))
        for _ in range(3):
            rt.wait(fn(*args[a]))
        pdir = Path(tempfile.mkdtemp(prefix=f"prof_{a}_"))
        runtime = torch.classes.neuron.Runtime()
        runtime.start_profiling(str(pdir), ["system_profile", "device_profile"], [0], None, None)
        try:
            rt.wait(fn(*args[a]))
        finally:
            runtime.stop_profiling()
        sessions = sorted(p for p in pdir.glob("*/*") if p.is_dir())
        eng = {}
        try:
            for n in dict.fromkeys(_NEFFS):
                shutil.copy(n, sessions[0] / os.path.basename(n))
            keep = out / f"prof_{a}"
            shutil.copytree(sessions[0], keep)
            r = subprocess.run([rt.EXPLORER, "view", "-d", str(keep), "--output-format", "summary-json",
                                "--disable-ui", "--force"], capture_output=True, text=True, timeout=1200,
                               cwd=tempfile.mkdtemp())
            (out / f"summary_{a}.json").write_text(r.stdout)
            dp = next(v for o in _json_objects(r.stdout) for k, v in o.items() if k.startswith("device_profile"))
            for e in ENGINES:
                eng[e] = dict(active_us=round(dp[f"{e}_engine_active_time"] * 1e6, 1),
                              n=dp.get(f"{e}_engine_instruction_count"))
            eng["dma_active_us"] = round(dp["dma_active_time"] * 1e6, 1)
            eng["total_us"] = round(dp["total_time"] * 1e6, 1)
        except Exception as ex:  # noqa: BLE001
            eng["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
        emit(out, dict(kind="profile", arm=a, B=B, C=C, engines=eng))
        shutil.rmtree(pdir, ignore_errors=True)
    return 0


def phase_plain(out: Path, B: int = 16, C: int = 9216) -> int:
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import dsa
    from glmflash.reference.weights import Checkpoint

    dev = rt.device(0)
    w = dsa.shard_dsa(Checkpoint(), 3, 0, 8)
    K = _kernels()
    args, _, _ = case_inputs(B, C, w, dev, rt.compile)
    for a in ARMS:
        fn = rt.compile(functools.partial(_attn, K[a]))
        t = rt.bench(fn, *args[a], iters=30, warm=3)
        emit(out, dict(kind="plain", arm=a, B=B, C=C, latency_ms=t.latency_ms, pipelined_ms=t.pipelined_ms))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/bench/decode_pv"))
    ap.add_argument("--phase", choices=("time", "profile", "plain"), default="time")
    ap.add_argument("--arms", nargs="+", default=None, help="profile: the arms (default K0 + <out>/best_arm.txt)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--cpu", action="store_true", help="dry run of the checks under the NKI CPU simulator")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.phase == "time":
        rc = phase_time(out, a.rounds, a.iters, a.cpu)
    elif a.phase == "profile":
        best = (out / "best_arm.txt").read_text().strip() if (out / "best_arm.txt").exists() else "k1"
        rc = phase_profile(out, a.arms or ["k0", best])
    else:
        rc = phase_plain(out)
    print(f"DECODE_PV_DONE phase {a.phase} rc {rc} secs {time.time() - t0:.0f}", flush=True)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()

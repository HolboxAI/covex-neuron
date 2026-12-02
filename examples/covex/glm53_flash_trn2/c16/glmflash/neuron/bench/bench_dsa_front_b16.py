"""Plan 6 (glm-8k1k-i15-gpu) job 1: the DSA decode front alone on one LNC2 core, three arms on the same inputs.

  A  `dsa_front_tkg`      the retained fp32 front: q fp32, pk fp32 (the round-14 production kernel)
  B  `dsa_front_tkg_b16`  plan 6: q bf16 (q_idx rounded once), pk bf16 (the fp32 pooled key rounded once), fp32 PSUM
  T  `dsa_front_tkg_t`    diagnostic: A with the pooled-key transposes skipped (the read used as pk^T; wrong scores,
                          the time of a pre-transposed fp32 pk)

Inputs: layer 3, TP rank 0 of 8 (real projection weights), x = normed random rows, stale random bf16 ik / ig caches
with the service's geometry (17 slots, Cmax 9216); pk[slot, :nvis] = `dsa.pool_keys` of the row's own ik / ig (fp32;
B gets it rounded to bf16, exactly what `pk_write` stores), garbage (x50) beyond. Every row valid, positions in the
last 600 tokens of the bucket at every pool phase. Cases: B 16 / 8 x C 8704 / 9216.

Per case:
  check   (debug kernels) B's scores vs the CPU bf16-operand torch reference (`dsa.scores` on the bf16 pk), its
          selection exact top-512 on its own scores, (idxT, orow, bias) = `decode_kernel_args` of its selection;
          B 3x bitwise (determinism); rows independent (B 16 = the two B 8 halves run alone, per row); selection
          overlap B vs A (rows identical, |B & A| / 512, the A-score gap of the swapped pools relative to the row max);
          A exact on its own scores. SHA-256 of every arm's (idxT, bias, scores).
  time    `runtime.device_bench` (NRT system profile, device ms of the front NEFF) of the production kernels (debug 0),
          arms interleaved A, B, T x --rounds.
Then (--profile) one NTFF device profile of A and of B at B 16 / C 9216 (per-engine active time), and a plain run.
Rows -> <out>/front_b16.jsonl; prints `FRONT_B16 {...}` lines and a SUMMARY table.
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

S_SLOTS, CMAX = 17, 9216  # the service's DSA cache geometry
CASES = ((16, 8704), (16, 9216), (8, 8704), (8, 9216))
ENGINES = ("tensor", "vector", "scalar", "gpsimd", "sync")
_NEFFS: list[str] = []


def _sha(*ts) -> str:
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _kernels():
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from glmflash.neuron.ops import dsa, dsa_front_nki

    return {"A": dsa._FRONT, "B": dsa._FRONT_B16, "T": wrap_nki(nki.jit(dsa_front_nki.dsa_front_tkg_t))}


def _call(kern, debug, q, wts, pk_rows, slots, pos, P):
    from glmflash.neuron.ops import dsa

    return kern[dsa.DECODE_PROGS](q, wts, pk_rows, slots, pos, n_pools=P, debug=debug)


def inputs(B: int, C: int, w, seed: int):
    """Host inputs of a case: (q32, q16, wts [B, 32] fp32, pk32, pk16 [S, Cmax/4, 128], slots, pos int32 [B])."""
    from glmflash.neuron.ops import dsa
    from glmflash.service import selftest as st

    g = torch.Generator().manual_seed(seed)
    ik = torch.randn(S_SLOTS, CMAX, dsa.IDX_DIM, generator=g).to(torch.bfloat16)
    ig = (torch.randn(S_SLOTS, CMAX, dsa.IDX_DIM, generator=g) * 2.0).to(torch.bfloat16)
    P4 = CMAX // dsa.KPOOL
    pk = torch.randn(S_SLOTS, P4, dsa.IDX_DIM, generator=g) * 50.0
    pos = []
    for i in range(B):
        p = C - 600 + (i * 37 + 11 * seed) % 596
        pos.append(p - p % 4 + i % 4)
    slots = list(range(1, B + 1))
    for s, p in zip(slots, pos):
        nc = (p + 1) // dsa.KPOOL  # the complete pools, the own pool included when pos % 4 == 3 (post-write)
        pk[s, :nc] = dsa.pool_keys(ik[s:s + 1, :nc * 4], ig[s:s + 1, :nc * 4], w["idx_ape"])[0]
    x = st._normed_rows(B, dsa.HIDDEN, seed + 1).view(B, dsa.HIDDEN)
    _, _, q_idx, _, _, wts = dsa.project(x, w)
    q_idx = q_idx.view(B, 1, dsa.IDX_HEADS, dsa.IDX_DIM)
    wts = wts.view(B, 1, dsa.IDX_HEADS)
    q32, wf = dsa.score_operands(q_idx, wts, 0, 1)
    q16, _ = dsa.score_operands(q_idx, wts, 0, 1, True)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    return (q32.contiguous(), q16.contiguous(), wf.reshape(B, dsa.IDX_HEADS).float().contiguous(), pk,
            pk.to(torch.bfloat16), i32(slots), i32(pos))


def overlap(sel_b, sel_a, sc_a, pos) -> dict:
    """Selection overlap of B vs A over the rows selecting the top 512 of > 512 visible pools."""
    from glmflash.neuron.ops import dsa

    rows, same, ov, gaps = 0, 0, [], []
    for b in range(sel_b.shape[0]):
        nvis = (int(pos[b]) + 1) // dsa.KPOOL
        if nvis <= dsa.TOPK_POOLS:
            continue
        rows += 1
        sb, sa = sel_b[b], sel_a[b]
        same += int(torch.equal(sb, sa))
        ov.append(int((sb & sa).sum()) / dsa.TOPK_POOLS)
        sw = sb ^ sa
        if bool(sw.any()):
            v = sc_a[b, :nvis]
            kth = torch.sort(v, descending=True).values[dsa.TOPK_POOLS - 1]
            gaps.append(float((sc_a[b][sw] - kth).abs().max() / v.abs().max().clamp_min(1e-30)))
    return dict(rows=rows, rows_identical=same, overlap_min=min(ov) if ov else 1.0,
                overlap_mean=statistics.mean(ov) if ov else 1.0, swapped_pools=int((sel_b ^ sel_a).sum()) // 2,
                swap_gap_max_rel=max(gaps) if gaps else 0.0)


def run(out: Path, rounds: int, iters: int, profile: bool, tp: int = 8, cpu: bool = False) -> int:
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import dsa
    from glmflash.neuron.tests.test_dsa_front_nki import reference_args
    from glmflash.reference.weights import Checkpoint

    out.mkdir(parents=True, exist_ok=True)
    _hook_neffs()  # every NEFF this process loads (j17: the profiled regions were compiled before prof() hooked)

    def emit(r):
        with open(out / "front_b16.jsonl", "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print("FRONT_B16", json.dumps(r), flush=True)

    dev = torch.device("cpu") if cpu else rt.device(0)
    compile_ = (lambda f: f) if cpu else rt.compile  # --cpu: the NKI CPU simulator, checks only (a script dry run)
    w = dsa.shard_dsa(Checkpoint(), 3, 0, tp)
    K = _kernels()
    ok_all = True
    timing = {}
    for B, C in (CASES[:1] if cpu else CASES):
        P = C // dsa.KPOOL
        q32, q16, wf, pk32, pk16, slots, pos = inputs(B, C, w, 600 + B + C)
        P4 = pk32.shape[1]
        D = lambda t: t.to(dev)  # noqa: E731
        args = {"A": (D(q32), D(wf), D(pk32.view(S_SLOTS, -1)), D(slots), D(pos)),
                "B": (D(q16), D(wf), D(pk16.view(S_SLOTS, -1)), D(slots), D(pos))}
        args["T"] = args["A"]
        # ---- check (debug kernels)
        dbg = {a: compile_(functools.partial(_call, K[a], 1, P=P)) for a in "AB"}
        res = {}
        for a in "AB":
            reps = []
            for _ in range(3 if a == "B" else 1):
                o = dbg[a](*args[a])
                reps.append([t.cpu() for t in o])
            res[a] = reps
        iB, oB, bB, scB, slB = res["B"][0]
        iA, oA, bA, scA, slA = res["A"][0]
        slB, slA = slB > 0, slA > 0
        pkc16 = pk16[slots.long()][:, :P]
        sc_ref = dsa.scores(q16.view(B, 1, 32, 128), wf.view(B, 1, 32), pkc16)[:, 0]
        rowmax = sc_ref.abs().amax(-1).clamp_min(1e-30)
        sc_err = float(((scB - sc_ref).abs().amax(-1) / rowmax).max())
        exactB = dsa.select_pools(scB.view(B, 1, P), pos.view(B, 1))[:, 0]
        exactA = dsa.select_pools(scA.view(B, 1, P), pos.view(B, 1))[:, 0]
        e_idx, e_orow, e_bias = reference_args(slots, pos, exactB, S_SLOTS, P4)
        det = all(all(torch.equal(x.view(torch.uint8) if x.dtype != torch.bool else x,
                                  y.view(torch.uint8) if y.dtype != torch.bool else y)
                      for x, y in zip(res["B"][0], r)) for r in res["B"][1:])
        indep = None
        if B == 16:  # the two halves alone (B 8 each: other programs, other batch-mates)
            d8 = compile_(functools.partial(_call, K["B"], 1, P=P))
            halves = []
            for h in range(2):
                sl = slice(8 * h, 8 * h + 8)
                o = d8(D(q16[sl].contiguous()), D(wf[sl].contiguous()), args["B"][2], D(slots[sl].contiguous()),
                       D(pos[sl].contiguous()))
                halves.append([t.cpu() for t in o])
            sc8 = torch.cat([hh[3] for hh in halves])
            sl8 = torch.cat([hh[4] for hh in halves]) > 0
            idx8 = torch.cat([hh[0].view(128, 8, 4) for hh in halves], 1)
            indep = bool(torch.equal(sc8.view(torch.int32), scB.view(torch.int32)) and torch.equal(sl8, slB)
                         and torch.equal(idx8, iB.view(128, 16, 4)))
        ov = overlap(slB, slA, scA, pos)
        vis = torch.arange(P)[None, :] < ((pos + 1) // dsa.KPOOL)[:, None]
        r = dict(kind="check", B=B, C=C, scores_vs_bf16_ref_max_rel=sc_err,
                 sel_exact_own_B=bool(torch.equal(exactB, slB)), sel_exact_own_A=bool(torch.equal(exactA, slA)),
                 idx=bool(torch.equal(iB, e_idx)), orow=bool(torch.equal(oB, e_orow)),
                 bias=bool(torch.equal(bB.view(torch.int32), e_bias.view(torch.int32))),
                 deterministic_3x=det, rows_independent=indep, overlap_vs_A=ov,
                 scores_B_vs_A_max_rel=float(((scB - scA)[vis].abs().max()) / scA[vis].abs().max()),
                 sha_A=_sha(iA, bA, scA), sha_B=_sha(iB, bB, scB), n_sel_B=slB.sum(-1).tolist())
        r["ok"] = bool(r["sel_exact_own_B"] and r["sel_exact_own_A"] and r["idx"] and r["orow"] and r["bias"]
                       and det and indep is not False and sc_err <= 1e-5)
        ok_all &= r["ok"]
        emit(r)
        if cpu:
            continue
        # ---- time the production kernels (debug 0), arms interleaved
        prod = {a: rt.compile(functools.partial(_call, K[a], 0, P=P)) for a in "ABT"}
        shas = {}
        for a in "ABT":
            o = [t.cpu() for t in prod[a](*args[a])]
            shas[a] = _sha(*o)
        for rd in range(rounds):
            for a in "ABT":
                d = rt.device_bench(prod[a], *args[a], iters=iters, warm=3)
                us = 1e3 * d["total_median_ms"]
                timing.setdefault((B, C, a), []).append(us)
                emit(dict(kind="time", B=B, C=C, arm=a, round=rd, device_us=round(us, 2),
                          p90_us=round(1e3 * d["p90_ms"], 2), sha_out=shas[a]))
    if cpu:
        return 0 if ok_all else 1
    summ = []
    for B, C in CASES:
        med = {a: statistics.median(timing[(B, C, a)]) for a in "ABT"}
        summ.append(dict(kind="summary", B=B, C=C, A_us=round(med["A"], 2), B_us=round(med["B"], 2),
                         T_us=round(med["T"], 2), B_saves_us=round(med["A"] - med["B"], 2),
                         T_saves_us=round(med["A"] - med["T"], 2),
                         A_all=[round(v, 1) for v in timing[(B, C, "A")]],
                         B_all=[round(v, 1) for v in timing[(B, C, "B")]],
                         T_all=[round(v, 1) for v in timing[(B, C, "T")]]))
        emit(summ[-1])
    s16 = [s for s in summ if s["B"] == 16]
    verdict = "KILL" if min(s["B_saves_us"] for s in s16) < 40.0 else "PASS"
    emit(dict(kind="verdict", rule="B saves >= 40 us per call at B 16 (both C)", verdict=verdict,
              checks_ok=ok_all))
    if profile:
        prof(out, w, K)
    return 0 if ok_all else 1


def _json_objects(txt: str) -> list:
    """Every top-level JSON object of neuron-explorer's summary-json output (one per profile kind)."""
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

    if getattr(nb, "_p6_hooked", False):
        return
    nb._p6_hooked = True
    orig = nb._resolve_neff

    def rec(artifact):
        r = orig(artifact)
        _NEFFS.append(r[0])
        return r

    nb._resolve_neff = rec


def prof(out: Path, w, K, B: int = 16, C: int = 9216) -> None:
    """One NTFF device profile per arm A / B (one call each, B 16 / C 9216): per-engine active time; then a plain run
    (the profile rule)."""
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import dsa

    dev = rt.device(0)
    P = C // dsa.KPOOL
    q32, q16, wf, pk32, pk16, slots, pos = inputs(B, C, w, 600 + B + C)
    D = lambda t: t.to(dev)  # noqa: E731
    args = {"A": (D(q32), D(wf), D(pk32.view(S_SLOTS, -1)), D(slots), D(pos)),
            "B": (D(q16), D(wf), D(pk16.view(S_SLOTS, -1)), D(slots), D(pos))}
    for a in "AB":
        fn = rt.compile(functools.partial(_call, K[a], 0, P=P))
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
        with open(out / "front_b16.jsonl", "a") as fh:
            fh.write(json.dumps(dict(kind="profile", arm=a, B=B, C=C, engines=eng)) + "\n")
        print("FRONT_B16", json.dumps(dict(kind="profile", arm=a, engines=eng)), flush=True)
        shutil.rmtree(pdir, ignore_errors=True)
    for a in "AB":  # the plain run that ends a profiling job
        fn = rt.compile(functools.partial(_call, K[a], 0, P=P))
        t = rt.bench(fn, *args[a], iters=30, warm=3)
        print("FRONT_B16", json.dumps(dict(kind="plain", arm=a, latency_ms=t.latency_ms,
                                           pipelined_ms=t.pipelined_ms)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/bench/front_b16"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="dry run of the checks under the NKI CPU simulator")
    a = ap.parse_args()
    t0 = time.time()
    rc = run(Path(a.out), a.rounds, a.iters, a.profile, cpu=a.cpu)
    print(f"FRONT_B16_DONE rc {rc} secs {time.time() - t0:.0f}", flush=True)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()

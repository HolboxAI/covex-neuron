"""mHC and embedding / LM-head benchmarks -> logs/bench/mhc.jsonl (one compiled region per call, per-rank shapes).

Kinds (rows = the region's own rows; the engine's TP collectives around them are not included):
  mhc_pre   hc_pre (Sinkhorn mix, collapse) + the following rms_norm, as the engine's layer regions run it on the
            rank's own rows (R / tp of the group's R rows); mix_dtype as the engine (bf16).
  mhc_post  hc_post: streams_i <- post_i * y + sum_j comb[j, i] * streams_j on the rank's own rows; y fp32 by default
            (round 13: the engine's fp32 sum of the cross-rank partials; --y-dtype bf16 = the pre-round-13 input).
  Round 4: --impls selects the implementations of mhc_pre / mhc_post: `torch` (the torch ops, `mhc.hc_pre_torch` /
  `hc_post_torch`: round 3's decode path and today's prefill path) and `fused` (the fused NKI kernels `mhc_nki`, what
  `mhc.hc_pre` / `hc_post` run for N <= 16 rows); fused rows only for N <= mhc.DECODE_MAX_N. The decode shapes are
  N = 1 (bucket 8) and 2 (bucket 16): old against new is `--kinds mhc_pre,mhc_post --N 1,2,4,8,16`.
  Round 17: impl `fused17` (N <= 16): mhc_pre = `mhc.hc_pre_norm` (hc_pre + the norm in ONE kernel); kind
  mhc_boundary = the attention block's hc_post + the FFN block's hc_pre + norm, as `torch` (hc_post_torch, hc_pre_torch,
  rms_norm), `fused` (round 4's two kernels + the torch norm: the decode path of rounds 4-16) and `fused17`
  (`mhc.hc_post_pre_norm`, one kernel): `--kinds mhc_pre,mhc_boundary --impls torch,fused,fused17 --N 1,2`.
  Round 19: the impls of `mhc.DECODE_IMPLS` (fused17, fused20) run the engine's three decode mHC kernels of that impl:
  mhc_pre (hc_pre_norm), mhc_boundary (hc_post_pre_norm) and mhc_post (hc_post_cf: the FFN block's hc_post from the
  coefficient tensor, fp32 y), so `--kinds mhc_pre,mhc_boundary,mhc_post --impls fused17,fused20 --N 1,2` is old
  against new on the same inputs.
  lm_head   final_hidden (stream mean + norm) + vocab-parallel lm_head logits + local argmax over `tokens` rows with
            the rank's vocab shard (154880 / tp rows); `tp` on the row is the shard count.
  embed     vocab-parallel embedding partial over `tokens` ids with the rank's vocab shard (before the TP
            reduce-scatter) + the expand to the 4 residual streams.
Plan 15: --region-mhc (with --N 512, --layer 3) times the prefill attention region's three mHC ops on the rank's rows
as the engine runs them (the previous layer's FFN hc_post_cf, hc_pre_norm with the attention weights, the attention
block's hc_post fused with the FFN block's hc_pre_norm; fp32 y inputs stand in for the RS sums), torch (today's
prefill sequence, one compiled region) against the prefill NKI kernels (`mhc.PREFILL_IMPL` "pf", one compiled region),
and each op alone (torch and pf; hc_post_pf also as the bench-only variants tt / gp), all in ONE NRT profile session
(launch order attributes each NEFF). Numerics on the device outputs (moved to CPU): the kernels' new streams bitwise
`hc_post_torch` (CPU) on the kernels' own coefficients, coefficients / h against the exact emulation and the fp32
reference, the boundary's (h, coef) bitwise hc_pre_norm_pf on its streams, row isolation, 3-call determinism of the pf
region. One JSON document -> --region-out.
Row schema as the other bench scripts: {kind, impl, phase, tokens, batch, context, tp, ep, dtype, device_ms,
latency_ms, pipelined_ms, env}; device_ms = runtime.device_bench total_median_ms (NRT device time).

    scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=0 -- python -m glmflash.neuron.bench.bench_mhc_head \
        [--kinds mhc_pre,mhc_post,lm_head,embed] [--N 1,8,...] [--tp 1,2,4,8,16] [--impls torch,fused]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import torch

from glmflash.neuron import runtime as rt
from glmflash.neuron.ops import common as C
from glmflash.neuron.ops import mhc
from glmflash.neuron.ops.common import to_device
from glmflash.reference.config import TextConfig
from glmflash.reference.weights import Checkpoint

OUT = "logs/bench/mhc.jsonl"
NS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
HEAD_NS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def phase_of(n: int) -> str:
    return "decode" if n <= 256 else "prefill"


def emit(path, row, env):
    row["host_loadavg"] = os.getloadavg()[0]
    row["env"] = env
    print(json.dumps({k: v for k, v in row.items() if k != "env"}), flush=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def timed(row, fn, args, iters):
    try:
        f = rt.compile(fn)
        t0 = time.time()
        rt.wait(f(*args))
        row["first_call_s"] = round(time.time() - t0, 2)
        db = rt.device_bench(f, *args, iters=iters, warm=3)
        row["device_ms"], row["device_p90_ms"] = db["total_median_ms"], db["p90_ms"]
        row["n_launch"] = len(db["neffs"])
        t = rt.bench(f, *args, iters=iters, warm=3)
        row.update(latency_ms=t.latency_ms, pipelined_ms=t.pipelined_ms)
    except Exception as e:  # noqa: BLE001 - record the failure and continue the sweep
        row.update(device_ms=None, latency_ms=None, pipelined_ms=None, error=f"{type(e).__name__}: {str(e)[:600]}")
        traceback.print_exc()
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="mhc_pre,mhc_post,lm_head,embed")
    ap.add_argument("--N", default=",".join(map(str, NS)))
    ap.add_argument("--head-N", default=",".join(map(str, HEAD_NS)))
    ap.add_argument("--tp", default="1,2,4,8,16")
    ap.add_argument("--layer", type=int, default=5)
    ap.add_argument("--mix", default="bf16")
    ap.add_argument("--impls", default="torch,fused", help="mhc_pre / mhc_post / mhc_boundary implementations: "
                    "torch, fused (round 4), fused17 (round 17)")
    ap.add_argument("--y-dtype", default="fp32", choices=["fp32", "bf16"], help="mhc_post block output dtype")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--region-mhc", action="store_true", help="plan 15: the prefill attention region's mHC, torch vs pf")
    ap.add_argument("--region-out", default="logs/bench/mhc_region.json")
    a = ap.parse_args(argv)
    if a.region_mhc:
        return region_mhc(a)
    torch.set_num_threads(8)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    d = rt.device()
    env = rt.env_summary()
    g = torch.Generator().manual_seed(0)
    kinds = a.kinds.split(",")
    D, H = cfg.hidden_size, cfg.hc_mult
    eps = cfg.rms_norm_eps
    base = dict(context=0, ep=1, dtype="bf16")
    if "mhc_pre" in kinds or "mhc_post" in kinds or "mhc_boundary" in kinds:
        w = mhc.shard_hc(ck, a.layer)
        wa = to_device(w["attn"], d)
        wf = to_device(w["ffn"], d)
        norm = w["in_norm"].to(d)
        pnorm = w["post_norm"].to(d)
        impls = a.impls.split(",")
        for n in [int(v) for v in a.N.split(",")]:
            s = (torch.randn(n, H, D, generator=g) * 0.5).to(torch.bfloat16).to(d)
            for impl in impls:
                if impl != "torch" and not mhc.fused(n, a.mix):
                    continue  # the fused kernels serve N <= DECODE_MAX_N with the bf16 mix only
                if "mhc_boundary" in kinds:  # round 17: the attention block's hc_post + the FFN block's hc_pre_norm
                    y = (torch.randn(n, D, generator=g) * 0.3).to(d)
                    cf0 = rt.compile(lambda st, ww, nw: mhc.hc_pre_norm(st, ww, nw, eps, mix_dtype=a.mix))(
                        s, wa, norm)[1]  # an NKI kernel runs only inside a compiled region

                    if impl in mhc.DECODE_IMPLS:  # an NKI kernel runs only inside a compiled region
                        cf0 = rt.compile(lambda st, ww, nw, f=mhc.decode_kernels(impl)[0]: f(st, ww, nw, eps))(
                            s, wa, norm)[1]

                    def boundary(st, yy, cf, impl=impl):
                        if impl in mhc.DECODE_IMPLS:
                            return mhc.decode_kernels(impl)[1](yy, st, cf, wf, pnorm, eps)
                        post, comb = mhc.coef_post_comb(cf) if not isinstance(cf, tuple) else cf
                        if impl == "fused":
                            s2 = mhc.hc_post_fused(yy, st, post, comb)
                            col, post2, comb2 = mhc.hc_pre_fused(s2, wf)
                        else:
                            s2 = mhc.hc_post_torch(yy, st, post, comb)
                            col, post2, comb2 = mhc.hc_pre_torch(s2, wf, mix_dtype=a.mix)
                        return s2, C.rms_norm(col, pnorm, eps), post2.contiguous(), comb2.contiguous()

                    row = dict(kind="mhc_boundary", impl=impl, phase=phase_of(n), tokens=n, batch=n, tp=1, **base)
                    emit(a.out, timed(row, boundary, (s, y, cf0), a.iters), env)
                if impl in mhc.DECODE_IMPLS:  # round 17+: the engine's three decode mHC kernels of that impl
                    pre_norm, post_pre_norm, post_cf = mhc.decode_kernels(impl)
                    if "mhc_pre" in kinds:
                        row = dict(kind="mhc_pre", impl=f"{impl}_nki", phase=phase_of(n), tokens=n, batch=n, tp=1,
                                   **base)
                        emit(a.out, timed(row, lambda st, ww, nw, f=pre_norm: f(st, ww, nw, eps),
                                          (s, wa, norm), a.iters), env)
                    if "mhc_post" in kinds:  # the FFN block's hc_post from its coefficient tensor (mhc.hc_post_cf)
                        y = (torch.randn(n, D, generator=g) * 0.3).to(d)  # fp32 (the engine's)
                        cf1 = rt.compile(lambda st, ww, nw, f=pre_norm: f(st, ww, nw, eps))(s, wf, pnorm)[1]
                        row = dict(kind="mhc_post", impl=f"{impl}_nki", phase=phase_of(n), tokens=n, batch=n, tp=1,
                                   y_dtype="fp32", **base)
                        emit(a.out, timed(row, lambda yy, st, cf, f=post_cf: f(yy, st, cf), (y, s, cf1), a.iters), env)
                    continue
                pre_fn = mhc.hc_pre_fused if impl == "fused" else mhc.hc_pre_torch
                post_fn = mhc.hc_post_fused if impl == "fused" else mhc.hc_post_torch
                name = "fused_nki" if impl == "fused" else f"torch_{a.mix}"
                if "mhc_pre" in kinds:

                    def pre(st, ww, nw, f=pre_fn, mix=a.mix):
                        col, post, comb = f(st, ww) if f is mhc.hc_pre_fused else f(st, ww, mix_dtype=mix)
                        return C.rms_norm(col, nw, eps), post.contiguous(), comb.contiguous()

                    row = dict(kind="mhc_pre", impl=name, phase=phase_of(n), tokens=n, batch=n, tp=1, **base)
                    emit(a.out, timed(row, pre, (s, wa, norm), a.iters), env)
                if "mhc_post" in kinds:
                    ydt = torch.float32 if a.y_dtype == "fp32" else torch.bfloat16
                    y = (torch.randn(n, D, generator=g) * 0.3).to(ydt).to(d)
                    post = torch.rand(n, H, generator=g).to(d)
                    comb = (torch.rand(n, H, H, generator=g) / H).to(d)
                    row = dict(kind="mhc_post", impl=name.replace(f"_{a.mix}", ""), phase=phase_of(n), tokens=n,
                               batch=n, tp=1, y_dtype=a.y_dtype, **base)
                    emit(a.out, timed(row, post_fn, (y, s, post, comb), a.iters), env)
    for tp in [int(v) for v in a.tp.split(",")]:
        if "lm_head" not in kinds and "embed" not in kinds:
            break
        wh = to_device(mhc.shard_head(ck, 0, tp, cfg.vocab_size), d)
        if "lm_head" in kinds:
            for n in [int(v) for v in a.head_N.split(",")]:
                s = (torch.randn(n, H, D, generator=g) * 0.5).to(torch.bfloat16).to(d)

                def head(st, ww):
                    return mhc.local_argmax(mhc.lm_head_logits(mhc.final_hidden(st, ww), ww), ww)

                row = dict(kind="lm_head", impl="torch", phase=phase_of(n), tokens=n, batch=n, tp=tp, **base)
                emit(a.out, timed(row, head, (s, wh), a.iters), env)
        if "embed" in kinds:
            for n in [int(v) for v in a.N.split(",")]:
                ids = torch.randint(0, cfg.vocab_size, (n,), generator=g, dtype=torch.int32).to(d)

                def emb(i, ww):
                    return mhc.embed_partial(i, ww).unsqueeze(1).expand(-1, H, -1).contiguous()

                row = dict(kind="embed", impl="torch", phase=phase_of(n), tokens=n, batch=n, tp=tp, **base)
                emit(a.out, timed(row, emb, (ids, wh), a.iters), env)


# ------------------------------------------------------------------------------------------------ plan 15


def _bits(a, b) -> bool:
    a, b = a.detach().cpu(), b.detach().cpu()
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    v = torch.int16 if a.element_size() == 2 else torch.int32
    return bool(torch.equal(a.contiguous().view(v), b.contiguous().view(v)))


def _cpu(t):
    return tuple(x.detach().cpu() for x in t) if isinstance(t, (tuple, list)) else t.detach().cpu()


def _profile_blocks(arms, iters: int, gap_s: float = 0.1) -> dict:
    """Device ms of each arm from ONE NRT profile session (safeguard 8): the arms run in blocks (iters synced calls each,
    a gap_s pause between blocks); the trace's executions are split into blocks at device-time gaps > gap_s / 2, so a
    dropped or extra execution shifts nothing (j36: 296 of 300 executions in a strict launch-order attribution). Per
    arm: n executions in its block, per-call = median execution when n ~ iters (one NEFF per call), else sum / iters."""
    import statistics
    import subprocess
    import tempfile
    from pathlib import Path

    for _, f, args in arms:
        for _ in range(3):
            rt.wait(f(*args))
    root = Path(tempfile.mkdtemp(prefix="nprof_", dir=os.environ.get("TMPDIR", "/tmp")))
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(root), ["system_profile"], [0], None, None)
    try:
        for _, f, args in arms:
            time.sleep(gap_s)
            for _ in range(iters):
                rt.wait(f(*args))
        time.sleep(gap_s)
    finally:
        runtime.stop_profiling()
    sessions = sorted(p for p in root.glob("*/*") if p.is_dir())
    export = root / "trace.json"
    subprocess.run([rt.EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "json", "--ignore-device-profile",
                    "--system-trace-filter-event-type", "nc_exec_running", "--output-file", str(export),
                    "--disable-ui", "--force"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                   timeout=600)
    ex = rt.device_executions(export)  # [(start_ns, ms, model)] in start order
    blocks, cur, last_end = [], [], None
    for st, ms, _ in ex:
        if last_end is not None and st - last_end > gap_s / 2 * 1e9:
            blocks.append(cur)
            cur = []
        cur.append(ms)
        last_end = st + ms * 1e6
    if cur:
        blocks.append(cur)
    out = dict(profile_executions=len(ex), profile_blocks=[len(b) for b in blocks])
    if len(blocks) != len(arms):
        out["timing_error"] = f"{len(blocks)} blocks for {len(arms)} arms"
        out["block_medians_ms"] = [statistics.median(b) for b in blocks]
        return out
    dm, p90 = {}, {}
    for (name, _, _), b in zip(arms, blocks):
        k = round(len(b) / iters)
        bs = sorted(b)
        dm[name] = statistics.median(bs) if k <= 1 else sum(bs) / iters
        p90[name] = bs[int(0.9 * (len(bs) - 1))]
    out.update(device_ms=dm, device_p90_ms=p90)
    return out


def region_mhc(a):
    """Plan 15 (module docstring): the attention region's mHC at N rows, torch vs the prefill kernels."""
    from glmflash.neuron.tests.test_mhc_nki import emulate
    from glmflash.neuron.tests.test_mhc_prefill_nki import prefill_streams
    from glmflash.reference import ops as R

    torch.set_num_threads(8)
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    d = rt.device()
    eps = cfg.rms_norm_eps
    N = int(a.N.split(",")[0])
    assert mhc.prefill_fused(N, "bf16"), N
    doc = dict(N=N, layer=a.layer, env=rt.env_summary(), iters=a.iters)
    w = mhc.shard_hc(ck, a.layer)
    wa_c, wf_c = w["attn"], w["ffn"]
    wa, wf = to_device(wa_c, d), to_device(wf_c, d)
    nwa_c, nwf_c = w["in_norm"], w["post_norm"]
    nwa, nwf = nwa_c.to(d), nwf_c.to(d)
    s_prev_c, y_prev_c = prefill_streams(N, seed=11)
    _, y_att_c = prefill_streams(N, seed=12)
    s_prev, y_prev, y_att = s_prev_c.to(d), y_prev_c.to(d), y_att_c.to(d)

    # ---- compiled functions (one region each)
    def pf_pre(st, ww, nw):  # the per-tile kernel (j39 / j41's pf_pre; the pf region before step 2)
        return mhc.hc_pre_norm_pf(st, ww, nw, eps, variant="base")

    def pf_post(yy, st, cf):
        return mhc.hc_post_pf(yy, st, cf)

    def pf_pre2(st, ww, nw):  # plan 15 step 2: the two-tile pipelined hc_pre_norm_pf2 (production since j41)
        return mhc.hc_pre_norm_pf(st, ww, nw, eps, variant="pipe")

    def pf_post_tt(yy, st, cf):
        return mhc.hc_post_pf(yy, st, cf, "tt")

    def pf_post_gp(yy, st, cf):
        return mhc.hc_post_pf(yy, st, cf, "gp")

    def pf_boundary(yy, st, cf):
        return mhc.hc_post_pre_norm_pf(yy, st, cf, wf, nwf, eps)

    def pf_region(yp, sp, cfp, ya):
        s = mhc.hc_post_pf(yp, sp, cfp)
        h, cf = mhc.hc_pre_norm_pf(s, wa, nwa, eps)
        s2, h2, cf2 = mhc.hc_post_pre_norm_pf(ya, s, cf, wf, nwf, eps)
        return h, s2, h2, cf2

    def t_pre(st, ww, nw):
        col, post, comb = mhc.hc_pre_torch(st, ww, mix_dtype="bf16")
        return C.rms_norm(col, nw, eps), post.contiguous(), comb.contiguous()

    def t_post(yy, st, post, comb):
        return mhc.hc_post_torch(yy, st, post, comb)

    def t_boundary(yy, st, post, comb):
        s2 = mhc.hc_post_torch(yy, st, post, comb)
        col, p2, c2 = mhc.hc_pre_torch(s2, wf, mix_dtype="bf16")
        return s2, C.rms_norm(col, nwf, eps), p2.contiguous(), c2.contiguous()

    def t_region(yp, sp, pp, cp, ya):
        s = mhc.hc_post_torch(yp, sp, pp, cp)
        col, post, comb = mhc.hc_pre_torch(s, wa, mix_dtype="bf16")
        h = C.rms_norm(col, nwa, eps)
        s2 = mhc.hc_post_torch(ya, s, post, comb)
        col2, p2, c2 = mhc.hc_pre_torch(s2, wf, mix_dtype="bf16")
        return h, s2, C.rms_norm(col2, nwf, eps), p2.contiguous(), c2.contiguous()

    F = {k: rt.compile(f) for k, f in dict(pf_pre=pf_pre, pf_pre2=pf_pre2, pf_post=pf_post, pf_post_tt=pf_post_tt,
                                             pf_post_gp=pf_post_gp, pf_boundary=pf_boundary, pf_region=pf_region,
                                             t_pre=t_pre, t_post=t_post, t_boundary=t_boundary,
                                             t_region=t_region).items()}
    # the previous layer's FFN coefficients (the pf kernel on s_prev with the FFN weights; the torch arms get the same
    # values as (post, comb)), so both regions start from the same coefficients
    t0 = time.time()
    _, coef_prev = F["pf_pre"](s_prev, wf, nwf)
    coef_prev_c = coef_prev.cpu()
    pp_c, cp_c = mhc.coef_pf_post_comb(coef_prev_c)
    pp, cp = pp_c.contiguous().to(d), cp_c.contiguous().to(d)
    doc["first_compile_s"] = round(time.time() - t0, 1)

    # ---- numerics (device outputs on CPU)
    num = {}
    s_k = F["pf_post"](y_prev, s_prev, coef_prev)
    s_kc = s_k.cpu()
    s_ref = mhc.hc_post_torch(y_prev_c, s_prev_c, pp_c, cp_c)
    num["hc_post_pf_bitwise_cpu_torch"] = _bits(s_kc, s_ref)
    num["hc_post_pf_tt_bitwise_cpu_torch"] = _bits(F["pf_post_tt"](y_prev, s_prev, coef_prev), s_ref)
    num["hc_post_pf_gp_bitwise_cpu_torch"] = _bits(F["pf_post_gp"](y_prev, s_prev, coef_prev), s_ref)
    s_t = F["t_post"](y_prev, s_prev, pp, cp).cpu()
    num["compiled_torch_post_bitwise_cpu_torch"] = _bits(s_t, s_ref)
    num["hc_post_pf_bitwise_compiled_torch"] = _bits(s_kc, s_t)
    h_k, coef_k = _cpu(F["pf_pre"](s_k, wa, nwa))
    h_k2, coef_k2 = _cpu(F["pf_pre2"](s_k, wa, nwa))
    num["pf_pre2_bitwise_pf_pre"] = _bits(h_k2, h_k) and _bits(coef_k2, coef_k)
    col_e, post_e, comb_e = emulate(s_kc, wa_c)
    s32 = s_kc.float()
    pre_r, post_r, comb_r = R.hc_weights(s32, wa_c["fn"].float(), wa_c["base"], wa_c["scale"], eps_norm=eps,
                                         hc_eps=cfg.hc_eps, iters=cfg.hc_sinkhorn_iters)
    h_r = R.rms_norm(R.hc_collapse(s32, pre_r), nwa_c.float(), eps)
    post_k, comb_k = mhc.coef_pf_post_comb(coef_k)
    num["pre_vs_emulation"] = dict(post=rt.rel_err(post_k, post_e), comb=rt.rel_err(comb_k, comb_e),
                                   h=rt.rel_err(h_k, C.rms_norm(col_e, nwa_c, eps)))
    num["pre_vs_fp32"] = dict(pre=rt.rel_err(coef_k[:, :4], pre_r), post=rt.rel_err(post_k, post_r),
                              comb=rt.rel_err(comb_k, comb_r), h=rt.rel_err(h_k, h_r))
    h_t, p_t, c_t = _cpu(F["t_pre"](s_k, wa, nwa))
    num["torch_pre_vs_fp32"] = dict(post=rt.rel_err(p_t, post_r), comb=rt.rel_err(c_t, comb_r),
                                    h=rt.rel_err(h_t, h_r))
    num["pf_h_vs_torch_h"] = rt.rel_err(h_k, h_t)
    s2_k, h2_k, coef2_k = F["pf_boundary"](y_att, s_k, coef_k.to(d))
    s2_kc = s2_k.cpu()
    s2_ref = mhc.hc_post_torch(y_att_c, s_kc, post_k, comb_k)
    num["boundary_streams_bitwise_cpu_torch"] = _bits(s2_kc, s2_ref)
    h2_b, coef2_b = _cpu(F["pf_pre"](s2_k, wf, nwf))
    num["boundary_pre_bitwise_pf_pre"] = _bits(h2_k, h2_b) and _bits(coef2_k, coef2_b)
    _, p2e, c2e = emulate(s2_kc, wf_c)
    p2k, c2k = mhc.coef_pf_post_comb(coef2_k.cpu())
    num["boundary_coef_vs_emulation"] = dict(post=rt.rel_err(p2k, p2e), comb=rt.rel_err(c2k, c2e))
    # the region equals the op chain
    reg = _cpu(F["pf_region"](y_prev, s_prev, coef_prev, y_att))
    num["region_equals_op_chain"] = (_bits(reg[0], h_k) and _bits(reg[1], s2_kc) and _bits(reg[2], h2_k)
                                     and _bits(reg[3], coef2_k))
    # determinism: 3 calls of the pf region
    reps = [_cpu(F["pf_region"](y_prev, s_prev, coef_prev, y_att)) for _ in range(2)]
    num["pf_region_deterministic_3_calls"] = all(all(_bits(x, y) for x, y in zip(reg, r)) for r in reps)
    # row isolation: every other row perturbed, the kept rows bitwise unchanged
    keep = torch.zeros(N, dtype=torch.bool)
    keep[::3] = True
    s_o_c, y_o_c = prefill_streams(N, seed=13)
    s_o = torch.where(keep.view(N, 1, 1), s_prev_c, s_o_c).to(d)
    y_o = torch.where(keep.view(N, 1), y_prev_c, 3 * y_o_c).to(d)
    ya_o = torch.where(keep.view(N, 1), y_att_c, 2 * y_o_c).to(d)
    cfp_o = torch.where(keep.view(N, 1), coef_prev_c, coef_prev_c.flip(0)).to(d)
    reg_o = _cpu(F["pf_region"](y_o, s_o, cfp_o, ya_o))
    num["pf_region_row_isolation"] = all(_bits(x[keep], y[keep]) for x, y in zip(reg, reg_o))
    num["isolation_others_changed"] = not _bits(reg[1], reg_o[1])
    ok = (num["hc_post_pf_bitwise_cpu_torch"] and num["boundary_streams_bitwise_cpu_torch"]
          and num["boundary_pre_bitwise_pf_pre"] and num["region_equals_op_chain"]
          and num["pf_region_deterministic_3_calls"] and num["pf_region_row_isolation"]
          and max(num["pre_vs_fp32"].values()) <= 2e-2 and max(num["pre_vs_emulation"].values()) <= 1e-3)
    num["ok"] = ok
    doc["numerics"] = num
    print("NUMERICS", json.dumps(num), flush=True)

    # ---- timing: every arm in ONE profile session (launch order), warm-up included
    arms = [("t_region", (y_prev, s_prev, pp, cp, y_att)), ("pf_region", (y_prev, s_prev, coef_prev, y_att)),
            ("t_post", (y_prev, s_prev, pp, cp)), ("pf_post", (y_prev, s_prev, coef_prev)),
            ("pf_post_tt", (y_prev, s_prev, coef_prev)), ("pf_post_gp", (y_prev, s_prev, coef_prev)),
            ("t_pre", (s_k, wa, nwa)), ("pf_pre", (s_k, wa, nwa)), ("pf_pre2", (s_k, wa, nwa)),
            ("t_boundary", (y_att, s_k, post_k.to(d), comb_k.to(d))), ("pf_boundary", (y_att, s_k, coef_k.to(d)))]
    arms = [(k, F[k], args) for k, args in arms]

    try:
        doc.update(_profile_blocks(arms, a.iters))
    except Exception as e:  # noqa: BLE001 - keep the numerics document
        traceback.print_exc()
        doc["timing_error"] = f"{type(e).__name__}: {str(e)[:600]}"
    doc["wall_latency_ms"] = {k: rt.bench(f, *args, iters=10, warm=2).latency_ms for k, f, args in arms}
    if "device_ms" in doc:
        dm = doc["device_ms"]
        doc["summary"] = dict(region_torch=dm["t_region"], region_pf=dm["pf_region"],
                              saving=dm["t_region"] - dm["pf_region"],
                              ops_torch=dm["t_post"] * 1 + dm["t_pre"] + dm["t_boundary"],
                              ops_pf=dm["pf_post"] + dm["pf_pre"] + dm["pf_boundary"],
                              kill=(dm["t_region"] - dm["pf_region"] < 0.45) or not ok,
                              go=dm["pf_region"] <= 0.55 and ok)
    print("REGION", json.dumps({k: doc.get(k) for k in ("device_ms", "summary", "profile_executions", "profile_blocks",
                                                        "timing_error", "wall_latency_ms")}), flush=True)
    os.makedirs(os.path.dirname(a.region_out) or ".", exist_ok=True)
    with open(a.region_out, "w") as fh:
        json.dump(doc, fh, indent=1, default=str)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

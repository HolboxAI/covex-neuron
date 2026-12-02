"""Benchmark the DSA op family (`dsa.dsa_forward`, one region per call) -> logs/bench/dsa.jsonl.

  scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=<core> -- python -m glmflash.neuron.bench.bench_dsa --shard i/n

Grid: prefill (B=1 chunk of T at the end of a context bucket C: start = C - T) T in {128, 512, 1024, 2048, 4096} x
C in {2048, 4096, 8192, 16384} (C >= T); decode B in {1, 4, 8, 16, 32, 64} x C in the same set (positions
C-1-U[0, C/16), distinct slots); tp in {4, 8} (Hl = 16, 8 MLA heads per rank; the indexer is the same at every tp).
Real layer-3 weights of rank 0; synthetic bf16 inputs and random cache contents (timing does not depend on them).
Caches: S = B + 1 slots x Cmax = C (cost is independent of Cmax: see dsa.md). Rows: {kind: dsa_prefill|dsa_decode,
impl, phase, tokens, batch, context, tp, ep, dtype, device_ms (runtime.device_bench, NRT device time),
latency_ms / pipelined_ms (runtime.bench wall), env, compile_s, cmax, slots}. Items already in the JSONL are
skipped (resume).

Impls (`--impl`): `radix` (the recomputing op, pk=None: decode re-pools ik/ig[:C] every step) and `radix+pk` (round 3:
the pooled-key cache pk [S, C/4, 128] fp32 is passed, so decode pools only its own pool and reads pk[slots, :C/4];
prefill also stores its pools), each with the op's default attention (round 8: decode T == 1 runs the sparse NKI kernel
over the gathered selection, prefill the dense masked attention). Round 8's explicit pair for the decode attention:
`radix+pk+dense` (attn="dense": the pre-round-8 decode, masked attention over lat[slots][:, :C]) and `radix+pk+nki`
(attn="auto": `dsa.mla_attention_decode`, the compaction + the NKI kernel). Post-round probe of the decode delta, e.g.
  ... -m glmflash.neuron.bench.bench_dsa --phase decode --impl radix+pk   (then --impl radix for the same grid)

Round-8 grid (`--grid r8`, decode only): B in {8, 16, 32} x C in {2048, 4096, 6144, 8192, 9216} at tp 8 with the
service's cache geometry (S = 17 slots, or B + 1 if larger, Cmax = 9216), positions C-1-U[0, C/16); old against new:
  ... -m glmflash.neuron.bench.bench_dsa --grid r8 --impl radix+pk+dense
  ... -m glmflash.neuron.bench.bench_dsa --grid r8 --impl radix+pk+nki
(rows carry `attn` and `grid`; the per-layer targets at C 8192: <= 0.45 ms at B 8, <= 0.65 ms at B 16).
Round 14: `radix+pk+nki` runs the op's default decode front, the NKI front kernel (`dsa_front_nki`); the round-8 decode
(torch scores / select_pools / compaction before the same attention kernel) is `radix+pk+nki+torchfront`
(front="torch"); rows carry `front`:
  ... -m glmflash.neuron.bench.bench_dsa --grid r8 --impl radix+pk+nki+torchfront
  ... -m glmflash.neuron.bench.bench_dsa --grid r8 --impl radix+pk+nki
(the round-14 target: the DSA decode phase <= ~0.40 ms per layer at B 8 / 16, C 8192, in the composed region).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time
import traceback

import torch

OUT = os.environ.get("DSA_BENCH_OUT", "logs/bench/dsa.jsonl")
PREFILL_T = (128, 512, 1024, 2048, 4096)
DECODE_B = (1, 4, 8, 16, 32, 64)
CONTEXTS = (2048, 4096, 8192, 16384)
TPS = (4, 8)
IMPL = "radix"
R8_DECODE_B = (8, 16, 32)
R8_CONTEXTS = (2048, 4096, 6144, 8192, 9216)
R8_SLOTS, R8_CMAX = 17, 9216  # the service's DSA cache geometry (settings.engine_config)


def items(grid: str = "full"):
    if grid == "r8":
        return [("decode", B, C, 8) for B in R8_DECODE_B for C in R8_CONTEXTS]
    out = []
    for tp in TPS:
        for C in CONTEXTS:
            out += [("prefill", T, C, tp) for T in PREFILL_T if T <= C]
            out += [("decode", B, C, tp) for B in DECODE_B]
    return out


def done_keys():
    keys = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            n = r["tokens"] if r["phase"] == "prefill" else r["batch"]
            keys.add((r["phase"], n, r["context"], r["tp"], r["impl"], r.get("grid", "full")))
    return keys


def run_item(phase, n, C, tp, dev, weights, impl=IMPL, iters=20, grid="full"):
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import dsa

    g = torch.Generator().manual_seed(n * 7 + C)
    B, T = (1, n) if phase == "prefill" else (n, 1)
    S, Cmax = (max(R8_SLOTS, B + 1), R8_CMAX) if grid == "r8" else (B + 1, C)
    select, *mode = impl.split("+")
    use_pk = "pk" in mode
    attn = "dense" if "dense" in mode else "auto"  # "nki" / default: decode runs the sparse kernel (round 8)
    front = "torch" if "torchfront" in mode else "auto"  # round 14: the default decode front is the NKI kernel
    cache = {k: (torch.randn(v.shape, generator=g) * 0.5).to(v.dtype).to(dev)
             for k, v in dsa.new_cache(S, Cmax, pooled=use_pk).items()}
    x = torch.randn(B, T, dsa.HIDDEN, generator=g)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16).to(dev)
    slots = (torch.randperm(S - 1, generator=g)[:B] + 1).to(torch.int32)
    if phase == "prefill":
        start = torch.tensor([C - T], dtype=torch.int32)
    else:
        start = (C - 1 - torch.randint(0, C // 16, (B,), generator=g)).to(torch.int32)
    nv = torch.full((B,), T, dtype=torch.int32)
    pk = cache["pk"] if use_pk else None
    args = (x, weights, cache["lat"], cache["ik"], cache["ig"], slots.to(dev), start.to(dev), nv.to(dev))
    if use_pk:
        args = args + (pk,)

        def step(x, w, lat, ik, ig, slots, start, nv, pk):
            return dsa.dsa_forward(x, w, lat, ik, ig, slots, start, nv, C, select=select, attn=attn, pk=pk,
                                   front=front)

        fn = rt.compile(step)
    else:
        fn = rt.compile(functools.partial(dsa.dsa_forward, C=C, select=select, attn=attn, front=front))
    t0 = time.time()
    rt.wait(fn(*args))
    compile_s = time.time() - t0
    d = rt.device_bench(fn, *args, iters=iters, warm=3)
    t = rt.bench(fn, *args, iters=iters, warm=3)
    return dict(kind=f"dsa_{phase}", impl=impl, phase=phase, tokens=B * T, batch=B, context=C, tp=tp, ep=1,
                dtype="bf16", device_ms=d["total_median_ms"], device_p90_ms=d["p90_ms"], latency_ms=t.latency_ms,
                pipelined_ms=t.pipelined_ms, p90_latency_ms=t.p90_latency_ms, compile_s=round(compile_s, 1),
                cmax=Cmax, slots=S, heads_per_rank=dsa.NUM_HEADS // tp, attn=attn, front=front, grid=grid,
                env=rt.env_summary())


# ----------------------------------------------------------------------------------------- plan 6: prefill pieces
PIECE_CASES = ((4096, 0, 4096), (4096, 4096, 8192))  # (T, start, C): the service's prefill chunk at prefixes 0 / 4096


def pieces_item(T, start, C, tp, dev, w, iters=20):
    """Device ms of the retained DSA prefill (B = 1 chunk of T at `start`, context bucket C, pk cache) split into one
    region per piece: project (+ the three cache writes), pool keys (+ pk store), scores, k-th value (radix), top-k mask
    (`_topk_exact` + visibility), token mask, attention (absorbed MLA over cache[:C] with the token mask, incl. W_uk /
    W_uv), o_proj, and the whole op in one region (the production form)."""
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import dsa
    from glmflash.neuron.ops.common import lin

    g = torch.Generator().manual_seed(T * 7 + C + start)
    S, Cmax = 2, C
    cache = {k: (torch.randn(v.shape, generator=g) * 0.5).to(v.dtype).to(dev)
             for k, v in dsa.new_cache(S, Cmax, pooled=True).items()}
    x = torch.randn(1, T, dsa.HIDDEN, generator=g)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16).to(dev)
    slots = torch.tensor([1], dtype=torch.int32, device=dev)
    st = torch.tensor([start], dtype=torch.int32, device=dev)
    nv = torch.tensor([T], dtype=torch.int32, device=dev)
    lat, ik, ig, pk = cache["lat"], cache["ik"], cache["ig"], cache["pk"]

    def f_project(x, w, lat, ik, ig, slots, st, nv):
        q, latent, q_idx, k_i, g_i, wts = dsa.project(x.reshape(T, -1), w)
        dsa.cache_write(lat, slots, st, nv, latent.view(1, T, -1))
        dsa.cache_write(ik, slots, st, nv, k_i.view(1, T, -1))
        dsa.cache_write(ig, slots, st, nv, g_i.view(1, T, -1))
        return q, q_idx, wts

    def f_pool(ik, ig, pk, slots, nv, w):
        ws = torch.where(nv > 0, slots, torch.zeros_like(slots))
        pkc = dsa.pool_keys(dsa.read_ctx(ik, slots, C), dsa.read_ctx(ig, slots, C), w["idx_ape"])
        jj = torch.arange(C // dsa.KPOOL, device=pkc.device, dtype=torch.int32)[None, :]
        dsa.pk_write(pk, ws, jj, pkc)
        return pkc

    def f_pos(st):
        return st[:, None] + torch.arange(T, device=st.device, dtype=torch.int32)[None, :]

    def f_scores(q_idx, wts, pkc):
        return dsa.scores(q_idx.view(1, T, dsa.IDX_HEADS, dsa.IDX_DIM), wts.view(1, T, dsa.IDX_HEADS), pkc)

    def f_kth(sc, pos):
        P = sc.shape[-1]
        j = torch.arange(P, device=sc.device, dtype=torch.int32)
        visible = j < ((pos + 1) // dsa.KPOOL)[..., None]
        sc = torch.where(sc == 0, torch.zeros_like(sc), sc)
        vals = torch.where(visible, sc, torch.full_like(sc, float("-inf")))
        return vals, dsa._kth_radix(vals, dsa.TOPK_POOLS, bits=1)

    def f_topk(vals, kth, pos):
        P = vals.shape[-1]
        j = torch.arange(P, device=vals.device, dtype=torch.int32)
        nvis = (pos + 1) // dsa.KPOOL
        top = dsa._topk_exact(vals, dsa.TOPK_POOLS, kth)
        return (j < nvis[..., None]) & (top | (nvis <= dsa.TOPK_POOLS)[..., None])

    def f_select(sc, pos):
        return dsa.select_pools(sc, pos, "radix")

    def f_tmask(poolsel, pos):
        return dsa.token_mask(poolsel, pos, C)

    def f_attn(q, w, lat, slots, tmask):
        return dsa.mla_attention(q.view(1, T, -1, dsa.QK_DIM), w, dsa.read_ctx(lat, slots, C), tmask)

    def f_attn_sel(q, w, lat, slots, poolsel, pos):
        return dsa.mla_attention(q.view(1, T, -1, dsa.QK_DIM), w, dsa.read_ctx(lat, slots, C),
                                 dsa.token_mask(poolsel, pos, C))

    def f_oproj(o, w):
        return lin(o.reshape(T, -1), w["o"]).float()

    def f_whole(x, w, lat, ik, ig, slots, st, nv, pk):
        return dsa.dsa_forward(x, w, lat, ik, ig, slots, st, nv, C, pk=pk)

    rows = []

    def timed(name, fn, *args):
        f = rt.compile(fn)
        t0 = time.time()
        out = f(*args)
        rt.wait(out)
        cs = time.time() - t0
        d = rt.device_bench(f, *args, iters=iters, warm=3)
        r = dict(kind="dsa_prefill_piece", piece=name, tokens=T, start=start, context=C, tp=tp,
                 heads_per_rank=dsa.NUM_HEADS // tp, device_ms=d["total_median_ms"], device_p90_ms=d["p90_ms"],
                 compile_s=round(cs, 1))
        rows.append(r)
        print("PIECE", json.dumps(r), flush=True)
        return out

    q, q_idx, wts = timed("project+write", f_project, x, w, lat, ik, ig, slots, st, nv)
    pkc = timed("pool_keys+pk", f_pool, ik, ig, pk, slots, nv, w)
    pos = rt.compile(f_pos)(st)
    sc = timed("scores", f_scores, q_idx, wts, pkc)
    vals, kth = timed("kth_radix", f_kth, sc, pos)
    timed("topk_mask", f_topk, vals, kth, pos)
    poolsel = timed("select_pools", f_select, sc, pos)
    tmask = timed("token_mask", f_tmask, poolsel, pos)
    o = timed("attention", f_attn, q, w, lat, slots, tmask)
    timed("token_mask+attention", f_attn_sel, q, w, lat, slots, poolsel, pos)
    timed("o_proj", f_oproj, o, w)
    timed("whole", f_whole, x, w, lat, ik, ig, slots, st, nv, pk)
    return rows


def plain_item(T, start, C, tp, dev, w, iters=20):
    """The whole retained op at (T, start, C), wall clock only (runtime.bench, no profiler): the unprofiled run that
    ends a profiling job on the same core."""
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import dsa

    g = torch.Generator().manual_seed(T * 7 + C + start)
    cache = {k: (torch.randn(v.shape, generator=g) * 0.5).to(v.dtype).to(dev)
             for k, v in dsa.new_cache(2, max(C, CMP_CMAX), pooled=True).items()}  # the service's Cmax
    x = torch.randn(1, T, dsa.HIDDEN, generator=g)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16).to(dev)
    i32 = dict(dtype=torch.int32, device=dev)
    args = (x, w, cache["lat"], cache["ik"], cache["ig"], torch.tensor([1], **i32), torch.tensor([start], **i32),
            torch.tensor([T], **i32), cache["pk"])
    f = rt.compile(lambda x, w, lat, ik, ig, sl, st, nv, pk: dsa.dsa_forward(x, w, lat, ik, ig, sl, st, nv, C, pk=pk))
    t = rt.bench(f, *args, iters=iters, warm=3)
    r = dict(kind="dsa_prefill_plain", piece="whole", tokens=T, start=start, context=C, tp=tp,
             latency_ms=t.latency_ms, pipelined_ms=t.pipelined_ms)
    print("PLAIN", json.dumps(r), flush=True)
    return [r]


def pieces_main(out_path, tp=8, plain=False):
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import common, dsa
    from glmflash.reference.weights import Checkpoint

    dev = rt.device(0)
    w = common.to_device(dsa.shard_dsa(Checkpoint(), 3, 0, tp), dev)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    for T, start, C in PIECE_CASES:
        for r in (plain_item if plain else pieces_item)(T, start, C, tp, dev, w):
            with open(out_path, "a") as f:
                f.write(json.dumps(r) + "\n")


# ------------------------------------------------------------------------- plan 6: retained vs NKI prefill attention
CMP_CASES = ((4096, 0, 4096, 4096), (4096, 4096, 8192, 4096), (4096, 8192, 9216, 1000))  # (T, start, C, n_valid)
CMP_CMAX, CMP_SLOTS = 9216, 17  # the service's DSA cache geometry (settings.CMAX / SLOTS)


def prefill_compare(out_path, tp=8, iters=20):
    """On one core, per case (the served chunk T 4096 at prefixes 0 / 4096 and the cmax bucket with padded rows), the
    retained prefill (attn "dense") and the NKI prefill attention (attn "auto") on identical inputs and caches:
    correctness (scores / selection / caches bitwise equal between the two, the selection exact on its own scores, y
    finite, y rel between them and against the CPU fp32 reference on sampled rows, the NKI y bitwise repeatable) from
    debug regions, then device ms of the production regions (whole op) and of the attention alone (token mask +
    dense attention vs bias + kernel) by runtime.device_bench. Returns 0 if every correctness check passed."""
    import functools

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import common, dsa
    from glmflash.reference.weights import Checkpoint
    from glmflash.service import selftest as st

    dev = rt.device(0)
    w_cpu = dsa.shard_dsa(Checkpoint(), 3, 0, tp)
    w = common.to_device(w_cpu, dev)
    ok_all = True
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    def emit(r):
        with open(out_path, "a") as f:
            f.write(json.dumps(r) + "\n")
        print("PCMP", json.dumps(r), flush=True)

    for T, start, C, nv in CMP_CASES:
        x, c, slots, stt, n_valid = st.dsa_prefill_inputs(T, CMP_SLOTS, CMP_CMAX, start, nv, 18000 + C)
        args_dev = lambda cd: (x.to(dev), w, cd["lat"], cd["ik"], cd["ig"], slots.to(dev), stt.to(dev),  # noqa: E731
                               n_valid.to(dev), cd["pk"])

        def region(attn, debug, x, w, lat, ik, ig, sl, s0, nv_, pk):
            o = dsa.dsa_forward(x, w, lat, ik, ig, sl, s0, nv_, C, attn=attn, debug=debug, pk=pk)
            if debug:
                return o["y"].contiguous(), o["scores"].contiguous(), o["poolsel"].to(x.dtype).contiguous()
            return o

        res, fns = {}, {}
        for attn in ("auto", "dense", "auto2", "autot"):  # autot: the NKI attention after the torch selection
            a = attn.rstrip("2t")
            dsa.PREFILL_SELECT = "torch" if attn == "autot" else "nki"
            key = (a, dsa.PREFILL_SELECT)
            if key not in fns:
                fns[key] = rt.compile(functools.partial(region, a, True))
            cd = {k: v.to(dev, copy=True) for k, v in c.items()}
            t0 = time.time()
            y, sc, sel = fns[key](*args_dev(cd))
            res[attn] = (y.cpu().float(), sc.cpu().float(), sel.cpu().float(), {k: v.cpu() for k, v in cd.items()},
                         round(time.time() - t0, 1))
            del cd
        dsa.PREFILL_SELECT = "nki"
        (yn, scn, seln, cn, cs_n), (yd, scd, seld, cdd, cs_d), (yn2, *_rest) = res["auto"], res["dense"], res["auto2"]
        ynt, sct, selt = res["autot"][:3]
        valid = torch.arange(T) < nv
        rows = st.dsa_prefill_rows(nv)
        err_n = st.dsa_prefill_check(x, c, slots, stt, n_valid, C, yn, scn, seln, w_cpu, rows)
        err_d = st.dsa_prefill_check(x, c, slots, stt, n_valid, C, yd, scd, seld, w_cpu, rows)
        pos = stt[:, None] + torch.arange(T, dtype=torch.int32)[None, :]
        exact = bool(torch.equal(dsa.select_pools(scn.view(1, T, -1), pos)[:, :nv], (seln.view(1, T, -1) > 0)[:, :nv]))
        yv = lambda y: y.view(T, -1)[valid]  # noqa: E731
        rel_nd = float((yv(yn) - yv(yd)).double().norm() / yv(yd).double().norm())
        r = dict(kind="dsa_prefill_cmp", T=T, start=start, context=C, n_valid=nv, cmax=CMP_CMAX, tp=tp,
                 start_max=dsa.prefill_start_max(T, C, CMP_CMAX), attn_new=("nki_prefill" if dsa.prefill_kernel_ok(T, C)
                                                                             else "dense"),
                 scores_equal=bool(torch.equal(scn, scd)), sel_equal=bool(torch.equal(seln, seld)),
                 sel_equal_torch_select=bool(torch.equal(selt, seld)), y_nki_select_vs_torch_select_bitwise=bool(
                     torch.equal(yn, ynt)),
                 sel_exact_own_scores=exact,
                 caches_equal={k: bool(torch.equal(cn[k][1:], cdd[k][1:])) for k in cn},
                 finite=bool(yn.isfinite().all()), y_new_vs_retained=rel_nd, y_new_vs_fp32=err_n,
                 y_retained_vs_fp32=err_d, new_repeat_bitwise=bool(torch.equal(yn, yn2)),
                 first_call_s=dict(new=cs_n, retained=cs_d), ref_rows=len(rows),
                 sel_per_row=[int((seln.view(T, -1)[valid] > 0).sum(-1).min()),
                              int((seln.view(T, -1)[valid] > 0).sum(-1).max())])
        ok = (r["sel_equal"] and exact and all(r["caches_equal"].values()) and r["finite"] and r["new_repeat_bitwise"]
              and r["sel_equal_torch_select"] and r["y_nki_select_vs_torch_select_bitwise"]
              and err_n <= st.TOL and err_n <= 1.25 * err_d + 1e-3)
        r["ok"] = ok
        ok_all &= ok
        emit(r)
        if nv != T:  # the padded cmax case is a correctness case only
            continue
        # ---- timing: the production regions (whole op) and the attention alone
        cd = {k: v.to(dev, copy=True) for k, v in c.items()}
        A = args_dev(cd)
        times = {}
        for attn in ("dense", "auto", "autot"):
            dsa.PREFILL_SELECT = "torch" if attn == "autot" else "nki"
            f = rt.compile(functools.partial(region, attn.rstrip("t"), False))
            rt.wait(f(*A))
            d = rt.device_bench(f, *A, iters=iters, warm=3)
            times[f"whole_{attn}"] = (d["total_median_ms"], d["p90_ms"])
        dsa.PREFILL_SELECT = "nki"
        # the selection alone: torch select_pools + token_bias vs the NKI selection kernel (from the same scores)
        scd_dev = scn.view(1, T, -1).to(dev)
        f_st = rt.compile(lambda s_, p_: dsa.token_bias(dsa.select_pools(s_, p_), p_, C))
        f_sn = rt.compile(lambda s_, p_: dsa.prefill_select_bias(s_, p_, C))
        for nm, f in (("select_torch", f_st), ("select_nki", f_sn)):
            rt.wait(f(scd_dev, pos.to(dev)))
            d = rt.device_bench(f, scd_dev, pos.to(dev), iters=iters, warm=3)
            times[nm] = (d["total_median_ms"], d["p90_ms"])
        q = torch.randn(1, T, dsa.NUM_HEADS // tp, dsa.QK_DIM, generator=torch.Generator().manual_seed(1)).to(
            torch.bfloat16).to(dev)
        psel = (seln.view(1, T, -1) > 0).to(dev)
        posd = pos.to(dev)
        f_old = rt.compile(lambda q, w, lat, sl, ps, p: dsa.mla_attention(q, w, dsa.read_ctx(lat, sl, C),
                                                                            dsa.token_mask(ps, p, C)))
        f_new = rt.compile(lambda q, w, lat, sl, ps, p: dsa.mla_attention_prefill(q, w, lat, sl, ps, p, C))
        f_new0 = rt.compile(lambda q, w, lat, sl, ps, p: dsa.mla_attention_prefill(q, w, lat, sl, ps, p, C))
        for nm, f in (("attn_dense", f_old), ("attn_nki", f_new), ("attn_nki_pebias", f_new0)):
            if nm != "attn_dense" and not dsa.prefill_kernel_ok(T, C):
                continue
            dsa.PREFILL_VEC_BIAS = 0 if nm == "attn_nki_pebias" else 1
            Aa = (q, w, cd["lat"], slots.to(dev), psel, posd)
            rt.wait(f(*Aa))
            d = rt.device_bench(f, *Aa, iters=iters, warm=3)
            times[nm] = (d["total_median_ms"], d["p90_ms"])
        dsa.PREFILL_VEC_BIAS = 1
        del cd
        t = dict(kind="dsa_prefill_time", T=T, start=start, context=C, n_valid=nv, tp=tp,
                 **{f"{k}_ms": v[0] for k, v in times.items()}, **{f"{k}_p90_ms": v[1] for k, v in times.items()})
        t["whole_ratio"] = t["whole_auto_ms"] / t["whole_dense_ms"]
        t["whole_ratio_torch_select"] = t["whole_autot_ms"] / t["whole_dense_ms"]
        if "attn_nki_ms" in t:
            t["attn_ratio"] = t["attn_nki_ms"] / t["attn_dense_ms"]
        emit(t)
    return 0 if ok_all else 1


def scores_chunks(out_path, chunks=(256 << 20, 1 << 30, 64 << 20, 2 << 30), iters=20):
    """`dsa.scores` at T 4096 with C 4096 / 8192 pools under each SCORE_CHUNK_BYTES (row chunking only): device ms and
    whether the scores are bitwise the default chunking's (then the selection is the retained one bit for bit)."""
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import dsa

    dev = rt.device(0)
    default = dsa.SCORE_CHUNK_BYTES
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    for C in (4096, 8192):
        g = torch.Generator().manual_seed(C)
        T = 4096
        q = (torch.randn(1, T, dsa.IDX_HEADS, dsa.IDX_DIM, generator=g) * 0.3).to(torch.bfloat16).to(dev)
        wts = (torch.randn(1, T, dsa.IDX_HEADS, generator=g) * 0.2).to(dev)
        pk = torch.randn(1, C // 4, dsa.IDX_DIM, generator=g).to(dev)
        ref = None
        for ch in chunks:
            dsa.SCORE_CHUNK_BYTES = ch
            f = rt.compile(lambda q, w, p: dsa.scores(q, w, p))
            out = f(q, wts, pk).cpu()
            if ref is None:
                ref = out
            d = rt.device_bench(f, q, wts, pk, iters=iters, warm=3)
            r = dict(kind="dsa_scores_chunk", T=T, context=C, chunk_bytes=ch, device_ms=d["total_median_ms"],
                     bitwise_default=bool(torch.equal(out.view(torch.int32), ref.view(torch.int32))))
            with open(out_path, "a") as fh:
                fh.write(json.dumps(r) + "\n")
            print("SCHUNK", json.dumps(r), flush=True)
    dsa.SCORE_CHUNK_BYTES = default
    return 0


# ------------------------------------------------------------------------- plan 6, iteration 2
V2 = {  # variant -> (attn, PREFILL_SELECT, PREFILL_POOLED)
    "dense": ("dense", "torch", 1),
    "new": ("auto", "torch", 1),  # iteration-2 default: torch selection, the kernel builds the bias from the pool mask
    "nkisel_pool": ("auto", "nki", 1),  # NKI selection (pool mask out) + the pooled kernel
    "j75_bias": ("auto", "torch", 0),  # j75's default: torch selection + torch token_bias [T, C]
    "j75_nkisel_bias": ("auto", "nki", 0),  # j75's "auto": NKI selection -> token bias [T, C]
}
_NEFFS = []
V2_CASES = ((4096, 4096, 8192, 4096), (4096, 0, 4096, 4096))  # (T, start, C, n_valid)
PROF_C = 8192


def _hook_neffs():
    import libtorch_neuronx_lite.compile.native_backend as nb

    if getattr(nb, "_plan6_hooked", False):
        return
    real = nb._resolve_neff

    def rec(artifact):
        r = real(artifact)
        _NEFFS.append(r[0])
        return r

    nb._resolve_neff = rec
    nb._plan6_hooked = True


def devprof(fn, args, out_dir, calls=2):
    """NTFF device profile of `calls` calls of a compiled region (system + device profile), the loaded NEFFs copied
    into the session, and neuron-explorer's summary-json -> out_dir/summary.json. Returns the summary text head."""
    import shutil
    import subprocess
    from pathlib import Path

    from glmflash.neuron import runtime as rt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rt.wait(fn(*args))
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(out), ["system_profile", "device_profile"], [0], None, None)
    try:
        for _ in range(calls):
            rt.wait(fn(*args))
    finally:
        runtime.stop_profiling()
    sessions = sorted(p for p in out.glob("*/*") if p.is_dir())
    for n in dict.fromkeys(_NEFFS):
        try:
            shutil.copy(n, sessions[0] / os.path.basename(n))
        except Exception as ex:  # noqa: BLE001
            print("neff copy failed", n, ex, flush=True)
    r = subprocess.run(["neuron-explorer", "view", "-d", str(sessions[0]), "--output-format", "summary-json",
                        "--disable-ui", "--force"], capture_output=True, text=True, timeout=1200, cwd=str(out))
    (out / "summary.json").write_text(r.stdout)
    (out / "explorer.err").write_text(r.stderr[-20000:])
    print("DEVPROF", out_dir, "rc", r.returncode, "ntff", len(list(out.rglob("*.ntff"))), "summary bytes",
          len(r.stdout), flush=True)
    return r.stdout[:3000]


def prefill_v2(out_path, prof_dir=None, tp=8, iters=20):
    """Iteration 2 (one core, T 4096, the service's cache geometry): per case and variant (V2) the whole op's device
    ms (production regions) and its correctness (debug regions: y finite, the selection exact top-512 on the region's
    own scores, y vs the CPU fp32 reference on sampled rows; the default "new" also run twice: bitwise); the attention
    alone (`mla_attention_prefill`, pooled and bias forms, vs the dense masked attention) with its output against the
    CPU fp32 attention over the same selection on sampled rows; with prof_dir, NTFF device profiles at C 8192 of the
    pooled attention region and of the whole "nkisel_pool" and "j75_nkisel_bias" regions. Returns 0 if every check of
    the default variant passed."""
    import functools

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import common, dsa
    from glmflash.neuron.ops.common import Fp8W
    from glmflash.reference.weights import Checkpoint
    from glmflash.service import selftest as st

    _hook_neffs()
    dev = rt.device(0)
    w_cpu = dsa.shard_dsa(Checkpoint(), 3, 0, tp)
    w = common.to_device(w_cpu, dev)
    w32 = {k: (v if isinstance(v, Fp8W) else v.to(torch.float32)) for k, v in w_cpu.items()}
    ok_all = True
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    def emit(r):
        with open(out_path, "a") as f:
            f.write(json.dumps(r) + "\n")
        print("PV2", json.dumps(r), flush=True)

    def setv(v):
        _, dsa.PREFILL_SELECT, dsa.PREFILL_POOLED = V2[v]

    for T, start, C, nv in V2_CASES:
        x, c, slots, stt, n_valid = st.dsa_prefill_inputs(T, CMP_SLOTS, CMP_CMAX, start, nv, 18000 + C)
        pos = stt[:, None] + torch.arange(T, dtype=torch.int32)[None, :]
        rows = st.dsa_prefill_rows(nv)

        def region(attn, debug, x, w, lat, ik, ig, sl, s0, nv_, pk):
            o = dsa.dsa_forward(x, w, lat, ik, ig, sl, s0, nv_, C, attn=attn, debug=debug, pk=pk)
            if debug:
                return o["y"].contiguous(), o["scores"].contiguous(), o["poolsel"].to(x.dtype).contiguous()
            return o

        def fresh():
            cd = {k: v.to(dev, copy=True) for k, v in c.items()}
            return cd, (x.to(dev), w, cd["lat"], cd["ik"], cd["ig"], slots.to(dev), stt.to(dev), n_valid.to(dev),
                        cd["pk"])

        prof_fns = {}
        for v in V2:
            setv(v)
            attn = V2[v][0]
            fd = rt.compile(functools.partial(region, attn, True))
            outs = []
            for _ in range(2 if v == "new" else 1):
                cd, A = fresh()
                y, sc, sel = fd(*A)
                outs.append((y.cpu().float(), sc.cpu().float(), sel.cpu().float()))
                del cd
            y, sc, sel = outs[0]
            exact = bool(torch.equal(dsa.select_pools(sc.view(1, T, -1), pos)[:, :nv], (sel.view(1, T, -1) > 0)[:, :nv]))
            err = st.dsa_prefill_check(x, c, slots, stt, n_valid, C, y, sc, sel, w_cpu, rows)
            f = rt.compile(functools.partial(region, attn, False))
            cd, A = fresh()
            rt.wait(f(*A))
            d = rt.device_bench(f, *A, iters=iters, warm=3)
            if prof_dir and C == PROF_C and v in ("nkisel_pool", "j75_nkisel_bias"):
                prof_fns[v] = (f, A, cd)
            else:
                del cd
            r = dict(kind="dsa_prefill_v2", variant=v, T=T, start=start, context=C, n_valid=nv, tp=tp,
                     whole_ms=d["total_median_ms"], whole_p90_ms=d["p90_ms"], finite=bool(y.isfinite().all()),
                     sel_exact_own_scores=exact, y_vs_fp32=err,
                     repeat_bitwise=(bool(torch.equal(outs[0][0], outs[1][0])) if len(outs) > 1 else None))
            if v == "new":
                r["ok"] = r["finite"] and exact and err <= st.TOL and r["repeat_bitwise"]
                ok_all &= r["ok"]
            emit(r)
        # ---- the attention alone (same selection: the torch one), output vs the CPU fp32 attention on sampled rows
        setv("new")
        sel_t = dsa.select_pools(outs[0][1].view(1, T, -1), pos)  # outs: the last variant's scores (its own graph)
        g = torch.Generator().manual_seed(C + 1)
        q = (torch.randn(1, T, dsa.NUM_HEADS // tp, dsa.QK_DIM, generator=g) * 0.5).to(torch.bfloat16)
        cd, _A = fresh()
        Aa = (q.to(dev), w, cd["lat"], slots.to(dev), sel_t.to(dev), pos.to(dev))
        r_ = torch.tensor(rows, dtype=torch.long)
        lat_ctx = dsa.read_ctx(c["lat"].float(), slots, C)  # the pre-step cache (this region writes nothing)
        o_ref = dsa.mla_attention(q[:, r_].float(), w32, lat_ctx, dsa.token_mask(sel_t[:, r_], pos[:, r_], C))
        times = {}
        for nm, pooled in (("attn_nki_pooled", 1), ("attn_nki_bias", 0), ("attn_dense", None)):
            if pooled is None:
                f = rt.compile(lambda q, w, lat, sl, ps, p: dsa.mla_attention(q, w, dsa.read_ctx(lat, sl, C),
                                                                                dsa.token_mask(ps, p, C)))
            else:
                dsa.PREFILL_POOLED = pooled
                f = rt.compile(lambda q, w, lat, sl, ps, p: dsa.mla_attention_prefill(q, w, lat, sl, ps, p, C))
            o = f(*Aa).cpu().float()
            o2 = f(*Aa).cpu().float()
            d = rt.device_bench(f, *Aa, iters=iters, warm=3)
            rel = float((o[:, r_] - o_ref).double().norm() / o_ref.double().norm())
            times[nm] = dict(ms=d["total_median_ms"], vs_fp32=rel, repeat_bitwise=bool(torch.equal(o, o2)),
                             finite=bool(o.isfinite().all()))
            if prof_dir and C == PROF_C and nm == "attn_nki_pooled":
                print(devprof(f, Aa, f"{prof_dir}/attn_pooled_c8192"), flush=True)
        dsa.PREFILL_POOLED = 1
        # the kernel's own output o_lat (one bf16 rounding) vs the fp32 softmax attention over the same keys
        sm = dsa.prefill_start_max(T, C, CMP_CMAX)
        q_lat = (torch.einsum("bthd,hdr->bthr", q, w_cpu["w_uk"]) * dsa.SCALE)[0].contiguous()
        lat_c = dsa.read_ctx(c["lat"], slots, C)[0].contiguous()
        aux = dsa.prefill_select_aux(pos)[0].contiguous()
        selb = sel_t[0].to(torch.bfloat16).contiguous()
        fk = rt.compile(lambda a1, a2, a3, a4, a5: dsa._PREFILL_ATTN_POOLED[dsa.PREFILL_PROGS](
            a1, a2, a3, a4, a5, start_max=sm, vec_bias=dsa.PREFILL_VEC_BIAS))
        ka = (q_lat.to(dev), lat_c.t().contiguous().to(dev), lat_c.to(dev), selb.to(dev), aux.to(dev))
        ol = fk(*ka).cpu().float()
        ol2 = fk(*ka).cpu().float()
        bias_r = dsa.token_bias(sel_t[:, r_], pos[:, r_], C)[0].float()
        lg = torch.einsum("thr,sr->ths", q_lat[r_].float(), lat_c.float()) + bias_r[:, None, :]
        ref_l = torch.einsum("ths,sr->thr", torch.softmax(lg, -1), lat_c.float())
        d = rt.device_bench(fk, *ka, iters=iters, warm=3)
        times["kernel_only_pooled"] = dict(ms=d["total_median_ms"], o_lat_vs_fp32=float(
            (ol[r_] - ref_l).double().norm() / ref_l.double().norm()), repeat_bitwise=bool(torch.equal(ol, ol2)),
            bf16_rounding_floor=float((ref_l.to(torch.bfloat16).float() - ref_l).double().norm()
                                      / ref_l.double().norm()))
        emit(dict(kind="dsa_prefill_v2_attn", T=T, start=start, context=C, ref_rows=len(rows), **times))
        for v, (f, A, cd_) in prof_fns.items():
            setv(v)
            print(devprof(f, A, f"{prof_dir}/whole_{v}_c8192"), flush=True)
        setv("new")
    return 0 if ok_all else 1


# ------------------------------------------------------------------ plan 10: BF16-at-load DSA projections (A/B)
BF16_CASES = (("decode", 8, 8192), ("decode", 16, 8192), ("prefill", 4096, 8192))  # (phase, B or T, C)
BF16_SLOTS, BF16_CMAX = 17, 9216  # the service's DSA cache geometry
BF16_PROF_B = 16


def _bf16_inputs(phase, n, C, seed):
    """Host inputs of one plan-10 case: x [B, T, 4096] bf16 (normed rows), random caches lat / ik / ig / pk at the
    service geometry, distinct slots >= 1, decode positions C-1-U[0, C/16) / the prefill chunk at C - T."""
    from glmflash.neuron.ops import dsa

    g = torch.Generator().manual_seed(seed)
    B, T = (1, n) if phase == "prefill" else (n, 1)
    c = {k: (torch.randn(v.shape, generator=g) * 0.5).to(v.dtype)
         for k, v in dsa.new_cache(BF16_SLOTS, BF16_CMAX, pooled=True).items()}
    x = torch.randn(B, T, dsa.HIDDEN, generator=g)
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)
    slots = (torch.randperm(BF16_SLOTS - 1, generator=g)[:B] + 1).to(torch.int32)
    if phase == "prefill":
        start = torch.tensor([C - T], dtype=torch.int32)
    else:
        start = (C - 1 - torch.randint(0, C // 16, (B,), generator=g)).to(torch.int32)
    nv = torch.full((B,), T, dtype=torch.int32)
    return x, c, slots, start, nv


def _bf16_region(C, debug, x, w, lat, ik, ig, slots, start, nv, pk):
    from glmflash.neuron.ops import dsa

    o = dsa.dsa_forward(x, w, lat, ik, ig, slots, start, nv, C, pk=pk, debug=debug)
    if debug:
        return o["y"].contiguous(), o["scores"].contiguous(), o["poolsel"].to(torch.bfloat16).contiguous()
    return o


def _bits_diff(a, b) -> dict:
    """Bitwise equality of two CPU tensors, and the size of the difference when they differ."""
    eq = a.dtype == b.dtype and a.shape == b.shape and bool(
        torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))
    if eq:
        return dict(bitwise=True)
    af, bf = a.double(), b.double()
    d = (af - bf).abs()
    return dict(bitwise=False, n_diff=int((a != b).sum()), numel=a.numel(), max_abs=float(d.max()),
                rel=float(d.norm() / bf.norm().clamp_min(1e-30)), max_rel_elem=float((d / bf.abs().clamp_min(1e-30)).max()))


def _wbytes(w, names=None) -> int:
    from glmflash.neuron.ops.common import Fp8W

    tot = 0
    for k, v in w.items():
        if names is not None and k not in names:
            continue
        for t in (v if isinstance(v, Fp8W) else (v,)):
            if isinstance(t, torch.Tensor):
                tot += t.numel() * t.element_size()
    return tot


def bf16_ab(out_dir, tp=8, rounds=3, iters=30, selftest=True):
    """Plan 10 kill-first on one core (layer 3, TP rank 0 of `tp`): the DSA projections as Fp8W (today: dequantized
    in-graph every call) vs dequantized to BF16 once at load (`dsa.bf16_linears`). (a) the device's in-graph
    `common.dequant` of each weight vs the CPU-dequantized BF16 tensor, bitwise; (b) per case (decode B 8 / 16 at C
    8192, the prefill chunk T 4096 at start 4096, C 8192; the service's cache geometry) y, scores, poolsel and the
    lat / ik / ig / pk caches after the call, bitwise Fp8W vs BF16 (each arm run twice: repeatable); (c) weight bytes;
    wall time per call (runtime.bench, interleaved rounds) and device ms per call (ONE system-profile session, every
    arm and round inside it, launch-order attribution); with `selftest`, the service self-test's DSA cases on device
    with DSA_BF16_WEIGHTS on. Rows -> out_dir/bf16_ab.jsonl. Returns 0 when the run completed."""
    import subprocess
    import tempfile
    from pathlib import Path

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import common, dsa
    from glmflash.reference.weights import Checkpoint

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def emit(r):
        with open(out / "bf16_ab.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        print("BF16AB", json.dumps(r), flush=True)

    dev = rt.device(0)
    dsa.DSA_BF16_WEIGHTS = False
    w_cpu = dsa.shard_dsa(Checkpoint(), 3, 0, tp)
    assert all(isinstance(w_cpu[n], common.Fp8W) for n in dsa.FP8_LINEARS)
    t0 = time.time()
    w_bf_cpu = dsa.bf16_linears(w_cpu)
    emit(dict(kind="cpu_dequant", seconds=round(time.time() - t0, 2)))
    W = {"fp8": common.to_device(w_cpu, dev), "bf16": common.to_device(w_bf_cpu, dev)}
    emit(dict(kind="weight_bytes", proj_fp8=_wbytes(w_cpu, dsa.FP8_LINEARS), proj_bf16=_wbytes(w_bf_cpu, dsa.FP8_LINEARS),
              shard_fp8=_wbytes(w_cpu), shard_bf16=_wbytes(w_bf_cpu),
              shapes={n: list(w_bf_cpu[n].shape) for n in dsa.FP8_LINEARS}))

    # (a) the device's in-graph dequant (what `lin` runs today) vs the load-time CPU dequant
    fdq = rt.compile(lambda a, b, c, d: tuple(common.dequant(t.w, t.s, torch.bfloat16) for t in (a, b, c, d)))
    dq = [t.cpu() for t in fdq(*(W["fp8"][n] for n in dsa.FP8_LINEARS))]
    a_ok = True
    for n, t in zip(dsa.FP8_LINEARS, dq):
        r = _bits_diff(t, w_bf_cpu[n])
        a_ok &= r["bitwise"]
        emit(dict(kind="dequant_device_vs_cpu", weight=n, **r))
    if not a_ok:  # the plan's fallback: dequantize on device at load; carried as a third arm through (b)
        W["bf16dev"] = dict(W["fp8"])
        for n, t in zip(dsa.FP8_LINEARS, dq):
            W["bf16dev"][n] = t.to(dev)
    arms = list(W)

    # (b) outputs and cache writes, bitwise against the Fp8W arm; each arm twice
    for phase, n, C in BF16_CASES:
        x, c, slots, start, nv = _bf16_inputs(phase, n, C, 7100 + n + C)
        ref = None
        for arm in arms:
            f = rt.compile(functools.partial(_bf16_region, C, True))
            res = []
            for rep in range(2):
                cd = {k: v.to(dev, copy=True) for k, v in c.items()}
                t0 = time.time()
                y, sc, sel = f(x.to(dev), W[arm], cd["lat"], cd["ik"], cd["ig"], slots.to(dev), start.to(dev),
                               nv.to(dev), cd["pk"])
                o = dict(y=y.cpu(), scores=sc.cpu(), poolsel=sel.cpu(), **{k: v.cpu() for k, v in cd.items()})
                res.append((o, round(time.time() - t0, 1)))
                del cd
            o, secs = res[0]
            rep_ok = all(_bits_diff(o[k], res[1][0][k])["bitwise"] for k in o)
            row = dict(kind="outputs", phase=phase, n=n, C=C, arm=arm, first_call_s=secs, repeat_bitwise=rep_ok,
                       y_finite=bool(o["y"].float().isfinite().all()))
            if ref is None:
                ref = o
            else:
                row["vs_fp8"] = {k: _bits_diff(o[k], ref[k]) for k in o}
                row["all_bitwise"] = all(v["bitwise"] for v in row["vs_fp8"].values())
            emit(row)
        del ref

    # timing: production regions, inputs shared by the arms (the caches are rewritten at the same positions)
    prod = {}
    for phase, n, C in BF16_CASES:
        x, c, slots, start, nv = _bf16_inputs(phase, n, C, 7100 + n + C)
        cd = {k: v.to(dev) for k, v in c.items()}
        args = lambda arm, cd=cd, x=x.to(dev), s=slots.to(dev), st=start.to(dev), v=nv.to(dev): (  # noqa: E731
            x, W[arm], cd["lat"], cd["ik"], cd["ig"], s, st, v, cd["pk"])
        for arm in ("fp8", "bf16"):
            f = rt.compile(functools.partial(_bf16_region, C, False))
            rt.wait(f(*args(arm)))
            prod[(phase, n, arm)] = (f, args(arm))
    for r in range(rounds):
        for phase, n, C in BF16_CASES:
            for arm in (("fp8", "bf16") if r % 2 == 0 else ("bf16", "fp8")):
                f, a = prod[(phase, n, arm)]
                t = rt.bench(f, *a, iters=iters, warm=3)
                emit(dict(kind="wall", phase=phase, n=n, arm=arm, round=r, latency_ms=t.latency_ms,
                          pipelined_ms=t.pipelined_ms, p90_latency_ms=t.p90_latency_ms))

    if selftest:
        emit(dict(kind="selftest", **bf16_selftest(dev)))

    # device ms: ONE system-profile session for every arm / case / round (safeguard 8), launch-order attribution
    order = []
    for r in range(rounds):
        for phase, n, C in BF16_CASES:
            for arm in (("fp8", "bf16") if r % 2 == 0 else ("bf16", "fp8")):
                order.append((phase, n, arm, r))
    for k in order:
        f, a = prod[k[:3]]
        rt.wait(f(*a))
    root = Path(tempfile.mkdtemp(prefix="nprof_"))
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(root), ["system_profile"], [0], None, None)
    try:
        for k in order:
            f, a = prod[k[:3]]
            rt.wait(f(*a))  # one warm call after the NEFF switch, then the timed calls
            for _ in range(iters):
                rt.wait(f(*a))
    finally:
        runtime.stop_profiling()
    sessions = sorted(p for p in root.glob("*/*") if p.is_dir())
    export = root / "trace.json"
    subprocess.run([rt.EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "json", "--ignore-device-profile",
                    "--system-trace-filter-event-type", "nc_exec_running", "--output-file", str(export),
                    "--disable-ui", "--force"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                   timeout=900, cwd=tempfile.mkdtemp())
    ex = rt.device_executions(export)
    calls = len(order) * (iters + 1)
    emit(dict(kind="device_session", executions=len(ex), calls=calls))
    if len(ex) % calls == 0:
        kk = len(ex) // calls
        per = [sum(ms for _, ms, _ in ex[i * kk:(i + 1) * kk]) for i in range(calls)]
        for j, (phase, n, arm, r) in enumerate(order):
            ts = sorted(per[j * (iters + 1) + 1:(j + 1) * (iters + 1)])
            emit(dict(kind="device", phase=phase, n=n, arm=arm, round=r, launches=kk, median_ms=ts[len(ts) // 2],
                      min_ms=ts[0], p90_ms=ts[int(0.9 * (len(ts) - 1))]))
    return 0


def bf16_selftest(dev, tp=8, rank=0, tests=None) -> dict:
    """The service self-test's DSA cases (dsa_b8 / dsa_b16 (+ edge), dsa_front_vs_torch, dsa_prefill) on device for
    TP rank `rank`, with DSA_BF16_WEIGHTS on (the device shard and the CPU reference shard are both BF16-at-load)."""
    from glmflash.neuron.ops import common, dsa
    from glmflash.reference.config import TextConfig
    from glmflash.reference.weights import Checkpoint
    from glmflash.service import selftest as st
    from glmflash.service import settings as S

    class _Eng:  # the attributes `device_cases` reads; only the DSA weights are on device (the other tests do not run)
        pass

    prev = dsa.DSA_BF16_WEIGHTS
    dsa.DSA_BF16_WEIGHTS = True
    try:
        e = _Eng()
        e.cfg = TextConfig.from_model_dir(os.environ.get("GLM_MODEL_DIR", "/model"))
        ck = Checkpoint(e.cfg.model_dir)
        e.ecfg = S.engine_config(world=32, tp=tp)
        e.tp, e.tp_rank, e.dev = tp, rank % tp, dev
        attn = common.to_device(dsa.shard_dsa(ck, st.LAYER, rank % tp, tp), dev)
        assert all(not isinstance(attn[n], common.Fp8W) and attn[n].dtype == torch.bfloat16 for n in dsa.FP8_LINEARS)
        e.w = {st.LAYER: {"ffn": None, "attn": attn, "hc": None}, st.KDA_LAYER: {"attn": None}}
        lines = []

        def log(m):
            lines.append(m)
            print("SELFTEST_LOG", m, flush=True)

        cs = [c for c in st.device_cases(e, rank, 32, log) if c.test.startswith("dsa") and (tests is None or
                                                                                         c.test in tests)]
        try:
            recs = st.run(cs, log, exit=False)
            ok = len(recs) == len(cs) and all(r["ok"] for r in recs)
        except BaseException as ex:  # noqa: BLE001 - SelfTestExit on the first failure
            recs, ok = [], False
            log(f"selftest stopped: {type(ex).__name__}: {ex}")
        return dict(ok=ok, cases=[(r["name"], r["rel_err"]) for r in recs],
                    lines=[ln for ln in lines if ln.startswith("SELFTEST")])
    finally:
        dsa.DSA_BF16_WEIGHTS = prev


def bf16_prof(arm, out_dir, tp=8, B=BF16_PROF_B, C=8192) -> int:
    """One NTFF device profile (system + device profile, ONE call after warm-up) of the production decode region at
    B with the `arm` weights ("fp8" | "bf16"), in a fresh process; NEFF copied in, neuron-explorer summary-json and
    parquet ingest under out_dir/<arm>_B<B> (analysed on the host)."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import common, dsa
    from glmflash.reference.weights import Checkpoint

    _hook_neffs()
    dev = rt.device(0)
    dsa.DSA_BF16_WEIGHTS = arm == "bf16"
    w = common.to_device(dsa.shard_dsa(Checkpoint(), 3, 0, tp), dev)
    x, c, slots, start, nv = _bf16_inputs("decode", B, C, 7100 + B + C)
    cd = {k: v.to(dev) for k, v in c.items()}
    args = (x.to(dev), w, cd["lat"], cd["ik"], cd["ig"], slots.to(dev), start.to(dev), nv.to(dev), cd["pk"])
    _NEFFS.clear()
    f = rt.compile(functools.partial(_bf16_region, C, False))
    for _ in range(3):
        rt.wait(f(*args))
    neffs = list(dict.fromkeys(_NEFFS))
    out = Path(out_dir) / f"{arm}_B{B}"
    pdir = out / "session"
    pdir.mkdir(parents=True, exist_ok=True)
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(pdir), ["system_profile", "device_profile"], [0], None, None)
    try:
        rt.wait(f(*args))
    finally:
        runtime.stop_profiling()
    sessions = sorted(p for p in pdir.glob("*/*") if p.is_dir())
    print(f"PROFILE {arm} B{B}: sessions {[str(s) for s in sessions]} neffs {neffs}", flush=True)
    for n in neffs:
        shutil.copy(n, sessions[0] / os.path.basename(n))
    r = subprocess.run([rt.EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "summary-json", "--disable-ui",
                        "--force"], capture_output=True, text=True, timeout=1200, cwd=tempfile.mkdtemp())
    (out / "summary.json").write_text(r.stdout)
    print(f"PROFILE {arm} B{B}: summary rc {r.returncode} {r.stdout[:1500]} {r.stderr[-400:]}", flush=True)
    r2 = subprocess.run([rt.EXPLORER, "view", "-d", str(sessions[0]), "--ingest-only", "--data-path",
                         str(out / "parquet"), "--display-name", f"{arm}_B{B}", "--force"], capture_output=True,
                        text=True, timeout=1800, cwd=tempfile.mkdtemp())
    print(f"PROFILE {arm} B{B}: ingest rc {r2.returncode} {r2.stdout[-400:]} {r2.stderr[-600:]}", flush=True)
    size = sum(p.stat().st_size for p in pdir.rglob("*") if p.is_file())
    if size > 60 * 2**20:
        shutil.rmtree(pdir, ignore_errors=True)
    return 0 if r2.returncode == 0 else 1


def bf16_plain(out_dir, tp=8, iters=30, rounds=2) -> int:
    """The unprofiled wall-clock run that ends the profiling job: decode B 8 / 16 both arms, interleaved."""
    from pathlib import Path

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import common, dsa
    from glmflash.reference.weights import Checkpoint

    dev = rt.device(0)
    dsa.DSA_BF16_WEIGHTS = False
    w_cpu = dsa.shard_dsa(Checkpoint(), 3, 0, tp)
    W = {"fp8": common.to_device(w_cpu, dev), "bf16": common.to_device(dsa.bf16_linears(w_cpu), dev)}
    fns = {}
    for phase, n, C in BF16_CASES[:2]:
        x, c, slots, start, nv = _bf16_inputs(phase, n, C, 7100 + n + C)
        cd = {k: v.to(dev) for k, v in c.items()}
        for arm in W:
            a = (x.to(dev), W[arm], cd["lat"], cd["ik"], cd["ig"], slots.to(dev), start.to(dev), nv.to(dev), cd["pk"])
            fns[(n, arm)] = (rt.compile(functools.partial(_bf16_region, C, False)), a)
    for r in range(rounds):
        for (n, arm), (f, a) in (fns.items() if r % 2 == 0 else reversed(list(fns.items()))):
            t = rt.bench(f, *a, iters=iters, warm=3)
            row = dict(kind="plain", phase="decode", n=n, arm=arm, round=r, latency_ms=t.latency_ms,
                       pipelined_ms=t.pipelined_ms)
            with open(Path(out_dir) / "bf16_ab.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print("BF16AB", json.dumps(row), flush=True)
    return 0


def bf16_iso(out_dir, tp=8, C=8192, arms=("bf16", "fp8")) -> int:
    """Plan 10 isolation + determinism on one core (layer 3, TP rank 0), per weight arm (BF16 at load = the default;
    Fp8W = the control). One decode request R (x row, its slot 5's lat/ik/ig/pk, its position) placed at different
    rows of B 16 / B 8, with different batch-mates (other slots' contents, x rows, positions; some padded rows): R's
    y row, scores row (visible pools), poolsel row and its slot's caches after the call must be bitwise equal across
    placements and across two runs. One prefill request (T 4096 chunk at start 4096, C 8192) with n_valid 4096 vs
    its first 1000 rows followed by different pad tails (random A / random B / zeros), other slots re-randomized, and
    in another slot: rows [0, 1000) of y, scores (visible), poolsel and the slot's caches up to position 5096 bitwise
    equal. Also which rows of y differ between the arms at B 16 (two placements). Rows -> out_dir/bf16_iso.jsonl.
    Returns 0 if every isolation / determinism check passed."""
    from pathlib import Path

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import common, dsa
    from glmflash.reference.weights import Checkpoint

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def emit(r):
        with open(out / "bf16_iso.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        print("BF16ISO", json.dumps(r), flush=True)

    dev = rt.device(0)
    dsa.DSA_BF16_WEIGHTS = False
    w_cpu = dsa.shard_dsa(Checkpoint(), 3, 0, tp)
    W = {"fp8": common.to_device(w_cpu, dev), "bf16": common.to_device(dsa.bf16_linears(w_cpu), dev)}
    S, CM, P = BF16_SLOTS, BF16_CMAX, C // dsa.KPOOL

    def rand_cache(seed):
        g = torch.Generator().manual_seed(seed)
        return {k: (torch.randn(v.shape, generator=g) * 0.5).to(v.dtype)
                for k, v in dsa.new_cache(S, CM, pooled=True).items()}

    def rows(n, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(n, dsa.HIDDEN, generator=g)
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)

    def vis_scores(sc, pos):  # [n, P] fp32 scores with the invisible pools zeroed
        j = torch.arange(sc.shape[-1])[None, :]
        return torch.where(j < ((pos + 1) // dsa.KPOOL)[:, None], sc, torch.zeros_like(sc))

    fns = {}

    def run(arm, x, c, slots, start, nv):
        B, T = x.shape[:2]
        key = (arm, B, T)
        if key not in fns:
            fns[key] = rt.compile(functools.partial(_bf16_region, C, True))
        cd = {k: v.to(dev, copy=True) for k, v in c.items()}
        y, sc, sel = fns[key](x.to(dev), W[arm], cd["lat"], cd["ik"], cd["ig"], slots.to(dev), start.to(dev),
                              nv.to(dev), cd["pk"])
        return y.cpu(), sc.cpu(), sel.cpu(), {k: v.cpu() for k, v in cd.items()}

    ok_all = True
    # ---------------------------------------------------------------- decode: request R in slot 5
    SR, PR = 5, C - 1 - 37  # R's slot and position (an open pool: pos % 4 == 2)
    xr = rows(1, 9001)[0]
    base = rand_cache(9000)
    placements = [  # (name, B, R's row, mates seed, padded mate rows)
        ("b16_row0_m1", 16, 0, 1, 0), ("b16_row7_m1", 16, 7, 1, 0), ("b16_row15_m2", 16, 15, 2, 0),
        ("b16_row9_m3_pad4", 16, 9, 3, 4), ("b8_row3_m4", 8, 3, 4, 0), ("b8_row7_m5_pad2", 8, 7, 5, 2)]

    def decode_inputs(B, row, ms, npad):
        g = torch.Generator().manual_seed(100 + ms)
        c = rand_cache(9100 + ms)
        for k in c:
            c[k][SR] = base[k][SR]
        others = [s for s in range(1, S) if s != SR]
        others = [others[i] for i in torch.randperm(len(others), generator=g).tolist()][:B - 1]
        x = rows(B, 9200 + ms)
        x[row] = xr
        slots = torch.tensor(others[:row] + [SR] + others[row:], dtype=torch.int32)
        start = (C - 1 - torch.randint(0, C // 16, (B,), generator=g)).to(torch.int32)
        start[row] = PR
        nv = torch.ones(B, dtype=torch.int32)
        mates = [i for i in range(B) if i != row]
        for i in mates[len(mates) - npad:] if npad else []:
            nv[i], slots[i] = 0, 0
        return x.view(B, 1, -1), c, slots, start, nv

    def r_view(o, row, slot, pos_lim, pos):
        y, sc, sel, cc = o
        return dict(y=y[row].reshape(-1), scores=vis_scores(sc[row].reshape(1, -1).float(), pos.view(1))[0],
                    poolsel=sel[row].reshape(-1), lat=cc["lat"][slot, :pos_lim], ik=cc["ik"][slot, :pos_lim],
                    ig=cc["ig"][slot, :pos_lim], pk=cc["pk"][slot, :pos_lim // dsa.KPOOL])

    full = {}
    for arm in arms:
        ref = None
        for name, B, row, ms, npad in placements:
            inp = decode_inputs(B, row, ms, npad)
            o1, o2 = run(arm, *inp), run(arm, *inp)
            det = all(_bits_diff(a, b)["bitwise"] for a, b in zip(o1[:3], o2[:3])) and all(
                _bits_diff(o1[3][k], o2[3][k])["bitwise"] for k in o1[3])
            v = r_view(o1, row, SR, CM, torch.tensor(PR))
            full[(arm, name)] = o1[0]
            r = dict(kind="iso_decode", arm=arm, placement=name, B=B, row=row, deterministic=det)
            if ref is None:
                ref, r["ref"] = v, True
            else:
                r["vs_ref"] = {k: _bits_diff(v[k], ref[k]) for k in v}
                r["isolated"] = all(d["bitwise"] for d in r["vs_ref"].values())
                ok_all &= r["isolated"] or arm != "bf16"
            ok_all &= det
            emit(r)
    if "fp8" in arms and "bf16" in arms:
        for name, B, row, ms, npad in placements:
            a, b = full[("fp8", name)].float(), full[("bf16", name)].float()
            diff_rows = [i for i in range(B) if not torch.equal(a[i], b[i])]
            emit(dict(kind="arm_diff_rows", placement=name, B=B, R_row=row, rows_differing=diff_rows,
                      per_row_ndiff=[int((a[i] != b[i]).sum()) for i in diff_rows],
                      per_row_max_abs=[float((a[i] - b[i]).abs().max()) for i in diff_rows]))

    # ---------------------------------------------------------------- prefill: one request, different tails
    T, ST, NV = 4096, 4096, 1000
    xq = rows(T, 9301)
    pbase = rand_cache(9300)
    lim = ST + NV

    def prefill_inputs(slot, nv, tail, cseed):
        c = rand_cache(9400 + cseed) if cseed else {k: v.clone() for k, v in pbase.items()}
        for k in c:
            c[k][slot] = pbase[k][1]
        x = xq.clone()
        if tail == "zeros":
            x[nv:] = 0
        elif tail != "request":
            x[nv:] = rows(T - nv, 9500 + tail)
        i32 = lambda v: torch.tensor([v], dtype=torch.int32)  # noqa: E731
        return x.view(1, T, -1), c, i32(slot), i32(ST), i32(nv)

    pcases = [("full4096", 1, T, "request", 0), ("nv1000_tailA", 1, NV, 1, 0), ("nv1000_tailB_mates", 1, NV, 2, 7),
              ("nv1000_zeros", 1, NV, "zeros", 0), ("nv1000_tailA_slot7", 7, NV, 1, 0)]
    pos = ST + torch.arange(NV)
    for arm in arms:
        ref = None
        for name, slot, nv, tail, cseed in pcases:
            inp = prefill_inputs(slot, nv, tail, cseed)
            o1 = run(arm, *inp)
            det = None
            if name in ("full4096", "nv1000_tailA"):
                o2 = run(arm, *inp)
                det = all(_bits_diff(a, b)["bitwise"] for a, b in zip(o1[:3], o2[:3])) and all(
                    _bits_diff(o1[3][k], o2[3][k])["bitwise"] for k in o1[3])
                ok_all &= det
            y, sc, sel, cc = o1
            v = dict(y=y[0, :NV], scores=vis_scores(sc[0, :NV].float(), pos), poolsel=sel[0, :NV],
                     lat=cc["lat"][slot, :lim], ik=cc["ik"][slot, :lim], ig=cc["ig"][slot, :lim],
                     pk=cc["pk"][slot, :lim // dsa.KPOOL])
            r = dict(kind="iso_prefill", arm=arm, case=name, slot=slot, n_valid=nv, deterministic=det)
            if ref is None:
                ref, r["ref"] = v, True
            else:
                r["vs_ref"] = {k: _bits_diff(v[k], ref[k]) for k in v}
                r["isolated"] = all(d["bitwise"] for d in r["vs_ref"].values())
                ok_all &= r["isolated"] or arm != "bf16"
            emit(r)
    emit(dict(kind="iso_verdict", ok=bool(ok_all)))
    return 0 if ok_all else 1


# ------------------------------------------------------------------ plan 14: the fused NKI prefill front
FRONT_CASES = ((4096, 4096, 8192, 4096), (4096, 0, 4096, 4096))  # (T, start, C, n_valid): the tail and chunk-0 forms


def _sha(t) -> str:
    import hashlib

    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _front_region(C, front, debug, x, w, lat, ik, ig, sl, s0, nv, pk):
    from glmflash.neuron.ops import dsa

    o = dsa.dsa_forward(x, w, lat, ik, ig, sl, s0, nv, C, debug=debug, pk=pk, front=front)
    if debug:
        return o["y"].contiguous(), o["scores"].contiguous(), o["poolsel"].to(torch.bfloat16).contiguous()
    return o


def _front_operands(C, x, w, lat, ik, ig, sl, s0, nv):
    """The front's inputs as the region computes them (projections, cache writes, pooled keys over [:C])."""
    from glmflash.neuron.ops import dsa

    B, T, D = x.shape
    q, latent, q_idx, k_i, g_i, wts = dsa.project(x.reshape(B * T, D), w)
    dsa.cache_write(ik, sl, s0, nv, k_i.view(B, T, dsa.IDX_DIM))
    dsa.cache_write(ig, sl, s0, nv, g_i.view(B, T, dsa.IDX_DIM))
    pkc = dsa.pool_keys(dsa.read_ctx(ik, sl, C), dsa.read_ctx(ig, sl, C), w["idx_ape"])
    return q_idx.view(B, T, dsa.IDX_HEADS, dsa.IDX_DIM), wts.view(B, T, dsa.IDX_HEADS).contiguous(), pkc


def _front_alone(C, sm, kind, q_idx, wts, pkc, pos):
    """The front alone: kind "nki" (`prefill_front`, the pool mask) | "torch" (`scores` + `select_pools`)."""
    from glmflash.neuron.ops import dsa

    if kind == "nki":
        return dsa.prefill_front(q_idx, wts, pkc, pos, C, sm)[0]
    return dsa.select_pools(dsa.scores(q_idx, wts, pkc), pos).to(torch.bfloat16)


def front_cmp(out_dir, tp=8, iters=20) -> int:
    """Plan 14 kill-first on one core (layer 3, TP rank 0, the default BF16-at-load weights, the service's cache
    geometry): per case (T 4096 at C 8192 / start 4096 and C 4096 / start 0) (a) correctness of the new region (front
    "auto": the fused kernel) from debug regions: the selection exact top-512 on the kernel's own scores (every valid
    row), the scores vs the retained region's (front "torch") on visible pools, y vs the CPU fp32 reference
    (`selftest.dsa_prefill_check`, sampled rows) for both, the new region 3x bitwise (y, scores, sel, caches); (b)
    device ms (runtime.device_bench) of the whole production region new vs retained and of the front alone (new kernel
    vs torch scores + select_pools, on the region's own operands); then the self-test's dsa_prefill cases (codes 69-71)
    on device and the prefill isolation / determinism probe (`front_iso`). Rows -> out_dir/front_cmp.jsonl. Returns 0
    if every check passed (timing is not a check)."""
    from pathlib import Path

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import common, dsa
    from glmflash.reference.weights import Checkpoint
    from glmflash.service import selftest as st

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def emit(r):
        with open(out / "front_cmp.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        print("FRONT", json.dumps(r), flush=True)

    dev = rt.device(0)
    assert dsa.PREFILL_FRONT == "nki" and dsa.DSA_BF16_WEIGHTS
    w_cpu = dsa.shard_dsa(Checkpoint(), 3, 0, tp)
    w = common.to_device(w_cpu, dev)
    ok_all = True
    for T, start, C, nv in FRONT_CASES:
        x, c, slots, stt, n_valid = st.dsa_prefill_inputs(T, CMP_SLOTS, CMP_CMAX, start, nv, 18000 + C)
        pos = stt[:, None] + torch.arange(T, dtype=torch.int32)[None, :]
        rows = st.dsa_prefill_rows(nv)
        sm = dsa.prefill_start_max(T, C, CMP_CMAX)

        def fresh():
            cd = {k: v.to(dev, copy=True) for k, v in c.items()}
            return cd, (x.to(dev), w, cd["lat"], cd["ik"], cd["ig"], slots.to(dev), stt.to(dev), n_valid.to(dev),
                        cd["pk"])

        # ---- (a) correctness from debug regions
        res = {}
        for front in ("auto", "torch"):
            fd = rt.compile(functools.partial(_front_region, C, front, True))
            reps = []
            for _ in range(3 if front == "auto" else 1):
                cd, A = fresh()
                t0 = time.time()
                y, sc, sel = fd(*A)
                reps.append(dict(y=y.cpu(), sc=sc.cpu(), sel=sel.cpu(), secs=round(time.time() - t0, 1),
                                 **{k: v.cpu() for k, v in cd.items()}))
                del cd
            res[front] = reps
        n, t = res["auto"][0], res["torch"][0]
        vis = (torch.arange(C // dsa.KPOOL)[None, None] < ((pos + 1) // dsa.KPOOL)[..., None])[:, :nv]
        exact = bool(torch.equal(dsa.select_pools(n["sc"].float().view(1, T, -1), pos)[:, :nv],
                                 (n["sel"].view(1, T, -1) > 0)[:, :nv]))
        exact_t = bool(torch.equal(dsa.select_pools(t["sc"].float().view(1, T, -1), pos)[:, :nv],
                                   (t["sel"].view(1, T, -1) > 0)[:, :nv]))
        sn, stv = n["sc"].float().view(1, T, -1)[:, :nv][vis], t["sc"].float().view(1, T, -1)[:, :nv][vis]
        d = (sn - stv).abs()
        sel_diff_rows = int(((n["sel"] > 0) != (t["sel"] > 0)).view(T, -1)[:nv].any(-1).sum())
        err_n = st.dsa_prefill_check(x, c, slots, stt, n_valid, C, n["y"].float(), n["sc"].float(), n["sel"].float(),
                                     w_cpu, rows)
        err_t = st.dsa_prefill_check(x, c, slots, stt, n_valid, C, t["y"].float(), t["sc"].float(), t["sel"].float(),
                                     w_cpu, rows)
        keys = ("y", "sc", "sel", "lat", "ik", "ig", "pk")
        det = all(torch.equal(res["auto"][0][k].view(torch.uint8), r[k].view(torch.uint8))
                  for r in res["auto"][1:] for k in keys)
        caches_eq = all(torch.equal(n[k][1:], t[k][1:]) for k in ("lat", "ik", "ig", "pk"))
        r = dict(kind="front_check", T=T, start=start, context=C, n_valid=nv, start_max=sm,
                 sel_exact_own_scores=exact, retained_sel_exact_own=exact_t,
                 scores_rel_vs_retained=float(d.double().norm() / stv.double().norm()),
                 scores_max_abs_vs_retained=float(d.max()), scores_bitwise_frac=float((sn == stv).float().mean()),
                 sel_rows_differing_vs_retained=sel_diff_rows, y_vs_fp32=err_n, retained_y_vs_fp32=err_t,
                 y_finite=bool(n["y"].float().isfinite().all()), deterministic_3x=det, caches_equal_retained=caches_eq,
                 first_call_s=n["secs"], sha_y=_sha(n["y"]), sha_sel=_sha(n["sel"]), sha_scores=_sha(n["sc"]))
        r["ok"] = bool(exact and det and r["y_finite"] and err_n <= st.TOL)  # caches: informative (two graphs)
        ok_all &= r["ok"]
        emit(r)
        del res

        # ---- (b) timing: the whole production region, then the front alone on the region's own operands
        times = {}
        for front in ("auto", "torch"):
            f = rt.compile(functools.partial(_front_region, C, front, False))
            cd, A = fresh()
            t0 = time.time()
            yp = f(*A)
            rt.wait(yp)
            cs_ = round(time.time() - t0, 1)
            if front == "auto":  # the production kernel (debug 0) gives the debug region's y bit for bit
                times["prod_y_sha"] = _sha(yp.cpu())
                times["prod_y_equals_debug"] = times["prod_y_sha"] == r["sha_y"]
            dd = rt.device_bench(f, *A, iters=iters, warm=3)
            times[f"region_{'new' if front == 'auto' else 'retained'}"] = dict(
                ms=dd["total_median_ms"], p90_ms=dd["p90_ms"], first_call_s=cs_)
            del cd
        cd, A = fresh()
        ops = rt.compile(functools.partial(_front_operands, C))(*A[:-1])
        rt.wait(ops)
        posd = pos.to(dev)
        sels = {}
        for kind in ("nki", "torch"):
            f = rt.compile(functools.partial(_front_alone, C, sm, kind))
            sels[kind] = f(*ops, posd).cpu()
            dd = rt.device_bench(f, *ops, posd, iters=iters, warm=3)
            times[f"front_{'new' if kind == 'nki' else 'retained'}"] = dict(ms=dd["total_median_ms"],
                                                                             p90_ms=dd["p90_ms"])
        del cd, ops
        times["front_sel_rows_differing"] = int(((sels["nki"] > 0) != (sels["torch"] > 0)).view(T, -1).any(-1).sum())
        emit(dict(kind="front_time", T=T, start=start, context=C, start_max=sm, iters=iters, **times))

    # ---- the self-test's dsa_prefill cases (codes 69-71) through the debug variant, then isolation / determinism
    stres = bf16_selftest(dev, tp, tests=("dsa_prefill",))
    emit(dict(kind="selftest_dsa_prefill", **stres))
    ok_all &= stres["ok"]
    iso_ok = front_iso(out_dir, w, emit)
    ok_all &= iso_ok
    emit(dict(kind="front_verdict", ok=bool(ok_all)))
    return 0 if ok_all else 1


def front_iso(out_dir, w, emit, C=8192) -> bool:
    """One prefill request (T 4096 chunk at start 4096, C 8192, the new front) with n_valid 4096 vs its first 1000 rows
    followed by different pad tails (random A / random B / zeros), other slots re-randomised, and in another slot: rows
    [0, 1000) of y, scores (visible pools), poolsel and the slot's caches up to position 5096 bitwise equal; two cases
    run twice (bitwise). `bf16_iso`'s prefill part on the default weights."""
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import dsa

    dev = rt.device(0)
    S, CM = CMP_SLOTS, CMP_CMAX
    T, ST, NV = 4096, 4096, 1000

    def rand_cache(seed):
        g = torch.Generator().manual_seed(seed)
        return {k: (torch.randn(v.shape, generator=g) * 0.5).to(v.dtype)
                for k, v in dsa.new_cache(S, CM, pooled=True).items()}

    def rows(n, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(n, dsa.HIDDEN, generator=g)
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True))).to(torch.bfloat16)

    f = rt.compile(functools.partial(_front_region, C, "auto", True))

    def run(x, c, slots, start, nv):
        cd = {k: v.to(dev, copy=True) for k, v in c.items()}
        y, sc, sel = f(x.to(dev), w, cd["lat"], cd["ik"], cd["ig"], slots.to(dev), start.to(dev), nv.to(dev),
                       cd["pk"])
        return y.cpu(), sc.cpu(), sel.cpu(), {k: v.cpu() for k, v in cd.items()}

    xq = rows(T, 9301)
    pbase = rand_cache(9300)
    lim = ST + NV

    def inputs(slot, nv, tail, cseed):
        c = rand_cache(9400 + cseed) if cseed else {k: v.clone() for k, v in pbase.items()}
        for k in c:
            c[k][slot] = pbase[k][1]
        x = xq.clone()
        if tail == "zeros":
            x[nv:] = 0
        elif tail != "request":
            x[nv:] = rows(T - nv, 9500 + tail)
        i32 = lambda v: torch.tensor([v], dtype=torch.int32)  # noqa: E731
        return x.view(1, T, -1), c, i32(slot), i32(ST), i32(nv)

    cases = [("full4096", 1, T, "request", 0), ("nv1000_tailA", 1, NV, 1, 0), ("nv1000_tailB_mates", 1, NV, 2, 7),
             ("nv1000_zeros", 1, NV, "zeros", 0), ("nv1000_tailA_slot7", 7, NV, 1, 0)]
    pos = ST + torch.arange(NV)
    vis = torch.arange(C // dsa.KPOOL)[None, :] < ((pos + 1) // dsa.KPOOL)[:, None]
    ok, ref = True, None
    for name, slot, nv, tail, cseed in cases:
        inp = inputs(slot, nv, tail, cseed)
        o1 = run(*inp)
        det = None
        if name in ("full4096", "nv1000_tailA"):
            o2 = run(*inp)
            det = all(_bits_diff(a, b)["bitwise"] for a, b in zip(o1[:3], o2[:3])) and all(
                _bits_diff(o1[3][k], o2[3][k])["bitwise"] for k in o1[3])
            ok &= det
        y, sc, sel, cc = o1
        v = dict(y=y[0, :NV], scores=torch.where(vis, sc[0, :NV].float(), torch.zeros(())), poolsel=sel[0, :NV],
                 lat=cc["lat"][slot, :lim], ik=cc["ik"][slot, :lim], ig=cc["ig"][slot, :lim],
                 pk=cc["pk"][slot, :lim // dsa.KPOOL])
        r = dict(kind="front_iso", case=name, slot=slot, n_valid=nv, deterministic=det, sha_y_rows=_sha(v["y"]))
        if ref is None:
            ref, r["ref"] = v, True
        else:
            r["vs_ref"] = {k: _bits_diff(v[k], ref[k]) for k in v}
            r["isolated"] = all(d_["bitwise"] for d_ in r["vs_ref"].values())
            ok &= r["isolated"]
        emit(r)
    emit(dict(kind="front_iso_verdict", ok=bool(ok)))
    return bool(ok)


def front_prof(out_dir, tp=8, C=8192) -> int:
    """One NTFF device profile (system + device profile) in a fresh process: ONE call each of the front alone (the new
    kernel) and the whole new region at C 8192 / start 4096, one session; NEFFs copied in, neuron-explorer summary-json
    -> out_dir/summary.json (the NTFF kept for host analysis when small)."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import common, dsa
    from glmflash.reference.weights import Checkpoint
    from glmflash.service import selftest as st

    _hook_neffs()
    dev = rt.device(0)
    w = common.to_device(dsa.shard_dsa(Checkpoint(), 3, 0, tp), dev)
    T, start, nv = 4096, C - 4096, 4096
    x, c, slots, stt, n_valid = st.dsa_prefill_inputs(T, CMP_SLOTS, CMP_CMAX, start, nv, 18000 + C)
    sm = dsa.prefill_start_max(T, C, CMP_CMAX)
    cd = {k: v.to(dev) for k, v in c.items()}
    A = (x.to(dev), w, cd["lat"], cd["ik"], cd["ig"], slots.to(dev), stt.to(dev), n_valid.to(dev), cd["pk"])
    ops = rt.compile(functools.partial(_front_operands, C))(*A[:-1])
    posd = (stt[:, None] + torch.arange(T, dtype=torch.int32)[None, :]).to(dev)
    _NEFFS.clear()
    ff = rt.compile(functools.partial(_front_alone, C, sm, "nki"))
    fw = rt.compile(functools.partial(_front_region, C, "auto", False))
    for _ in range(3):
        rt.wait(ff(*ops, posd))
        rt.wait(fw(*A))
    neffs = list(dict.fromkeys(_NEFFS))
    out = Path(out_dir)
    pdir = out / "session"
    pdir.mkdir(parents=True, exist_ok=True)
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(pdir), ["system_profile", "device_profile"], [0], None, None)
    try:
        rt.wait(ff(*ops, posd))
        rt.wait(fw(*A))
    finally:
        runtime.stop_profiling()
    sessions = sorted(p for p in pdir.glob("*/*") if p.is_dir())
    print(f"PROFILE front: sessions {[str(s) for s in sessions]} neffs {neffs}", flush=True)
    for n_ in neffs:
        shutil.copy(n_, sessions[0] / os.path.basename(n_))
    r = subprocess.run([rt.EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "summary-json", "--disable-ui",
                        "--force"], capture_output=True, text=True, timeout=1200, cwd=tempfile.mkdtemp())
    (out / "summary.json").write_text(r.stdout)
    (out / "explorer.err").write_text(r.stderr[-20000:])
    print(f"PROFILE front: summary rc {r.returncode} {r.stdout[:3000]} {r.stderr[-400:]}", flush=True)
    size = sum(p.stat().st_size for p in pdir.rglob("*") if p.is_file())
    print(f"PROFILE front: session bytes {size}", flush=True)
    if size > 400 * 2**20:
        shutil.rmtree(pdir, ignore_errors=True)
    return 0 if r.returncode == 0 else 1


def front_plain(out_dir, tp=8, iters=30) -> int:
    """The unprofiled wall-clock run that ends the profiling job: the whole region new vs retained at both cases."""
    from pathlib import Path

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import common, dsa
    from glmflash.reference.weights import Checkpoint
    from glmflash.service import selftest as st

    dev = rt.device(0)
    w = common.to_device(dsa.shard_dsa(Checkpoint(), 3, 0, tp), dev)
    for T, start, C, nv in FRONT_CASES:
        x, c, slots, stt, n_valid = st.dsa_prefill_inputs(T, CMP_SLOTS, CMP_CMAX, start, nv, 18000 + C)
        cd = {k: v.to(dev) for k, v in c.items()}
        A = (x.to(dev), w, cd["lat"], cd["ik"], cd["ig"], slots.to(dev), stt.to(dev), n_valid.to(dev), cd["pk"])
        for front in ("auto", "torch", "auto"):
            f = rt.compile(functools.partial(_front_region, C, front, False))
            t = rt.bench(f, *A, iters=iters, warm=3)
            row = dict(kind="front_plain", T=T, start=start, context=C, front=front, latency_ms=t.latency_ms,
                       pipelined_ms=t.pipelined_ms)
            with open(Path(out_dir) / "front_cmp.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print("FRONT", json.dumps(row), flush=True)
        del cd
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--phase", default=None)
    ap.add_argument("--impl", default=IMPL)
    ap.add_argument("--grid", default="full", choices=("full", "r8"))
    ap.add_argument("--pieces", default=None, help="plan 6: time the retained prefill pieces into this JSONL")
    ap.add_argument("--plain", action="store_true", help="with --pieces: the whole op only, wall clock, no profiler")
    ap.add_argument("--prefill-cmp", default=None, help="plan 6: retained vs NKI prefill attention into this JSONL")
    ap.add_argument("--scores-chunks", default=None, help="plan 6: scores row chunking variants into this JSONL")
    ap.add_argument("--v2", default=None, help="plan 6 iteration 2: variants into this JSONL")
    ap.add_argument("--prof-dir", default=None, help="with --v2: NTFF device profiles here")
    ap.add_argument("--bf16-ab", default=None, help="plan 10: Fp8W vs BF16-at-load A/B into this directory")
    ap.add_argument("--bf16-prof", default=None, choices=("fp8", "bf16"), help="with --bf16-ab: one NTFF of this arm")
    ap.add_argument("--bf16-plain", action="store_true", help="with --bf16-ab: the unprofiled wall run")
    ap.add_argument("--bf16-iso", action="store_true", help="with --bf16-ab: isolation + determinism checks")
    ap.add_argument("--no-selftest", action="store_true", help="with --bf16-ab: skip the DSA self-test cases")
    ap.add_argument("--front-cmp", default=None, help="plan 14: fused prefill front vs retained into this directory")
    ap.add_argument("--front-prof", action="store_true", help="with --front-cmp: one NTFF of the new front")
    ap.add_argument("--front-plain", action="store_true", help="with --front-cmp: the unprofiled wall run")
    a = ap.parse_args()
    if a.front_cmp:
        if a.front_prof:
            raise SystemExit(front_prof(a.front_cmp))
        if a.front_plain:
            raise SystemExit(front_plain(a.front_cmp))
        raise SystemExit(front_cmp(a.front_cmp))
    if a.bf16_ab:
        if a.bf16_prof:
            raise SystemExit(bf16_prof(a.bf16_prof, a.bf16_ab))
        if a.bf16_plain:
            raise SystemExit(bf16_plain(a.bf16_ab))
        if a.bf16_iso:
            raise SystemExit(bf16_iso(a.bf16_ab))
        raise SystemExit(bf16_ab(a.bf16_ab, selftest=not a.no_selftest))
    if a.v2:
        raise SystemExit(prefill_v2(a.v2, a.prof_dir))
    if a.scores_chunks:
        raise SystemExit(scores_chunks(a.scores_chunks))
    if a.prefill_cmp:
        raise SystemExit(prefill_compare(a.prefill_cmp))
    if a.pieces:
        return pieces_main(a.pieces, plain=a.plain)
    i, n = (int(v) for v in a.shard.split("/"))
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import common, dsa
    from glmflash.reference.weights import Checkpoint

    dev = rt.device(0)
    ck = Checkpoint()
    todo = [it for k, it in enumerate(items(a.grid)) if k % n == i and (a.phase is None or it[0] == a.phase)]
    done = done_keys()
    wcache = {}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for phase, m, C, tp in todo:
        if (phase, m, C, tp, a.impl, a.grid) in done:
            continue
        if tp not in wcache:
            wcache[tp] = common.to_device(dsa.shard_dsa(ck, 3, 0, tp), dev)
        t0 = time.time()
        try:
            row = run_item(phase, m, C, tp, dev, wcache[tp], a.impl, grid=a.grid)
        except Exception as ex:  # noqa: BLE001
            traceback.print_exc()
            row = dict(kind=f"dsa_{phase}", impl=a.impl, phase=phase, tokens=m if phase == "prefill" else m,
                       batch=1 if phase == "prefill" else m, context=C, tp=tp, ep=1, dtype="bf16", grid=a.grid,
                       error=f"{type(ex).__name__}: {str(ex)[:500]}")
        with open(OUT, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{time.time() - t0:.0f}s]", json.dumps({k: v for k, v in row.items() if k != "env"}), flush=True)


if __name__ == "__main__":
    main()

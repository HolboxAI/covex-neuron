"""KDA benchmarks -> logs/bench/kda.jsonl (whole KDA block per rank, ONE compiled region per call).

Run (one logical core per process; split the grid over processes with --tp / --phase):
    scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=8 -- python -m glmflash.neuron.bench.bench_kda --tp 8

Round 11 probe (the NKI decode kernel against the torch decode block, the composed phase at the served B 8 / 16):
    scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=8 -- python -m glmflash.neuron.bench.bench_kda --tp 8 --phase decode \
        --B 8 16 --impls nki torch

Round 9 probe (the NKI prefill kernel, impl "nki" = the default, against today's torch path, impl "torch"; identical
inputs per T; one kda_prefill_check row per T with the nki-vs-torch rel errors of partial / conv / ssm):
    scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=8 -- python -m glmflash.neuron.bench.bench_kda --tp 8 --phase prefill \
        --T 512 1024 2048 4096 --impls nki torch

Plan 9 probe (the fused decode kernel alone, the production kernel "nki" against round 17's retained "nki_r17", same
device inputs, interleaved rounds for the run-to-run spread; --check: outputs against the retained kernel and the
self-test's comparison against the compiled torch block from the kernel's yin; --profile-B: an NTFF device profile of
the kernel region, ingested by neuron-explorer -> parquet + summary-json under --prof-dir):
    python -m glmflash.neuron.bench.bench_kda --tp 8 --phase fused --B 8 16 32 --impls nki nki_r17 --check \
        --layer 4 --profile-B 16 32 --profile-impls nki_r17 --prof-dir $VIBESYS_ARTIFACTS_DIR/prof

Plan 5 split (`--phase prefill_split`, one row per stage region per impl, all on the same inputs, tp 8 by default):
    composed   K.kda_prefill (the KDA block of the engine's prefill layer, impl as given)
    engine     the engine's KDA prefill attention body without mHC / collectives (`_attn_kda_prefill`): slot gather of
               conv / ssm x keep, kda_prefill, slot scatter of the new states (17-slot pools)
    front      the torch front of every token block (`_in_conv`: in-projection + barrier, conv + SiLU + barrier, one-hot
               conv state); front_in = its in-projection + barrier, front_conv = the rest from a given yin
  (job j10 also ran impl "nki" without the "conv" barrier / without token blocks, on round 10's kernel: kda.md)
    kernel     the NKI kernel(s) alone on the front's precomputed outputs (per block, the state chained)
    kernel1    one kernel call over the whole T (no token blocks)
    oproj      the o_proj GEMM (fp32 output) on a [T, C] bf16 z
  plus one kda_prefill_check row per non-control impl (vs the first impl): partial / conv / ssm rel errors and a
  bitwise run-to-run determinism flag.

Kinds (per-rank shapes, weights = real layer-0 shard of rank 0, Hl = 64 / tp heads):
  kda_prefill  one sequence chunk of T tokens (n_valid = T), non-zero incoming conv/ssm state; impls "nki" (round 9
               default: the NKI kernel from the conv output to the o_proj input), "torch" (the control),
               "torch_nobarrier"
  kda_decode_kernel  plan 9: the fused decode kernel alone (its arguments prepared outside the region, one
               kernel launch per call), impls "nki" (the production kernel) and "nki_r17" (round 17's), on max(17, B
               + 1)-slot pools, distinct slots; one row per (impl, B, round)
  kda_decode   B rows x 1 token on distinct slots of 17-slot pools (B >= 17: B + 1 slots) (round 11: the composed decode phase, i.e. the
               kda_decode call + the engine's pool writes `pool[slots] = new`); impls "nki" (round 17 default: the
               fused kernel from x to the fp32 partials), "nki_r11" (round 11's kernel between the torch in-projection
               and o_proj), "torch" (the control: gathers the slots), "torch_nobarrier"
The o_proj output is the rank's partial sum (the TP all-reduce is not included).
Each row: device_ms = runtime.device_bench total_median_ms (NRT device time), latency_ms / pipelined_ms =
runtime.bench wall clock, first_call_s = trace + compile (or cache load) + first run.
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
from glmflash.neuron.ops import kda as K
from glmflash.neuron.ops.common import to_device
from glmflash.reference.weights import Checkpoint

PREFILL_T = [128, 256, 512, 1024, 2048, 4096]
DECODE_B = [1, 2, 4, 8, 16, 32, 64, 128]
PREFILL_FNS = {  # impl -> kda_prefill call (round 9: "nki" is the default impl)
    "nki": lambda *a: K.kda_prefill(*a, impl="nki"),  # plan 22: explicit (the default is now an NKI front impl)
    "torch": lambda *a: K.kda_prefill(*a, impl="torch"),
    "torch_nobarrier": lambda *a: K.kda_prefill(*a, barrier=False, impl="torch"),
    **{v: (lambda v: lambda *a: K.kda_prefill(*a, impl=v))(v) for v in K.PREFILL_KERNEL_NAMES},  # plan 5 kernels
    **{v: (lambda v: lambda *a: K.kda_prefill(*a, impl=v))(v) for v in K.FRONT_IMPLS},  # plan 22: the NKI front
}


def _decode_phase(impl, barrier=True):
    """The composed decode phase of one KDA layer (as `engine._attn_kda_decode` without the collectives / mHC): the
    kda_decode call and the pool writes; returns the partial."""
    def fn(x, w, conv_pool, ssm_pool, slots):
        part, conv2, ssm2 = K.kda_decode(x, w, conv_pool, ssm_pool, slots, impl=impl, barrier=barrier)
        conv_pool[slots] = conv2
        ssm_pool[slots] = ssm2
        return part
    return fn


DECODE_FNS = {"nki": _decode_phase("nki"), "nki_r11": _decode_phase("nki_r11"), "torch": _decode_phase("torch"),
              "torch_nobarrier": _decode_phase("torch", barrier=False),  # round 17: + round 11's kernel, "nki_r11"
              "nki_r17": _decode_phase("nki_r17")}  # plan 9: round 17's fused kernel (retained)
DECODE_SLOTS = 17  # the engine's slots per DP group
VARIANTS = {  # plan 9 it 2: the production kernel with one switch changed (the ablation)
    "nki_ring4": {"RING = 6  #": "RING = 4  #"}, "nki_no_oproj": {"OPROJ_EARLY = True": "OPROJ_EARLY = False"},
    "nki_no_conv": {"CONV_LATE = True": "CONV_LATE = False"}, "nki_no_gate": {"GATE_VEC = True": "GATE_VEC = False"},
    "nki_no_split": {"DYN_SPLIT = True": "DYN_SPLIT = False"}}
_VARIANT_K = {}


def _variant_kernel(name):
    """A bench-only variant of the production fused kernel (`VARIANTS`: its source with a module constant replaced,
    written to a temp file: nki.jit reads the kernel's source) as a `wrap_nki` caller."""
    if name not in _VARIANT_K:
        import importlib.util
        import tempfile
        from pathlib import Path

        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        src = Path(K.__file__).with_name("kda_decode_fused_nki.py").read_text()
        for a, b in VARIANTS[name].items():
            assert src.count(a) == 1, (name, a)
            src = src.replace(a, b)
        path = Path(tempfile.mkdtemp(prefix=f"kda_{name}_")) / f"kda_decode_fused_nki_{name}.py"
        path.write_text(src)
        spec = importlib.util.spec_from_file_location(f"kda_decode_fused_nki_{name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _VARIANT_K[name] = wrap_nki(nki.jit(mod.kda_decode_fused_tkg))
    return _VARIANT_K[name]


FUSED_KERNELS = {"nki": lambda: K._FUSED_K, "nki_r17": lambda: K._FUSED_K_R17,  # plan 9: impl -> wrap_nki caller
                 "ip": lambda: K._FUSED_K_IP, "ip_p20": lambda: K._FUSED_K_IP_P20,  # plan 8: in place (profile)
                 "ip_a": lambda: K._FUSED_K_IP_A,
                 **{v: (lambda v=v: _variant_kernel(v)) for v in VARIANTS}}


def _slots_for(B: int) -> int:
    return max(DECODE_SLOTS, B + 1)  # distinct slots for every row


def _kernel_region(impl):
    """The fused decode kernel alone on its prepared arguments (`kda.decode_fused_args`), grid 2. The kernel is built
    here, outside the traced region (a variant's module load is not traceable by dynamo: j57)."""
    kern = FUSED_KERNELS[impl]()

    def fn(*args):
        return kern[K.DECODE_PROGS](*args)
    return fn


def _engine_body(impl):
    """The engine's KDA prefill attention body (`engine._attn_kda_prefill`) without hc_pre / the TP collectives."""
    def fn(h, w, conv_pool, ssm_pool, slot, start, nv):
        keep = (start > 0).to(torch.float32)
        conv = conv_pool[slot][0] * keep.to(conv_pool.dtype)
        ssm = ssm_pool[slot][0] * keep
        part, conv2, ssm2 = K.kda_prefill(h, w, conv, ssm, nv, impl=impl)
        conv_pool[slot] = conv2.unsqueeze(0)
        ssm_pool[slot] = ssm2.unsqueeze(0)
        return part
    return fn


def _front_fn(x, w, conv, nv):
    """The torch front of every token block of impl "nki" (`_in_conv` with NKI_BARRIERS), states chained."""
    T, Hl = x.shape[0], K.heads_of(w)
    tb = max(K.CHUNK, K.BLOCK_HT // Hl // K.CHUNK * K.CHUNK)
    outs, c = [], conv
    for t0 in range(0, T, tb):
        t1 = min(T, t0 + tb)
        yin, y, c = K._in_conv(x[t0:t1], w, c, torch.clamp(nv.reshape(1).to(torch.int64) - t0, 0, t1 - t0),
                               K.NKI_BARRIERS)
        outs += [yin, y]
    return tuple(outs) + (c,)


def _front_in_fn(x, w):
    """The in-projection GEMM + "in" barrier of every token block."""
    T, Hl = x.shape[0], K.heads_of(w)
    tb = max(K.CHUNK, K.BLOCK_HT // Hl // K.CHUNK * K.CHUNK)
    return tuple(K.fusion_barrier(torch.nn.functional.linear(x[t0:t0 + tb], w["w_in"])) for t0 in range(0, T, tb))


def _front_state1(x, w, conv, nv):
    """The conv state after the first token block (the second block's incoming state)."""
    T, Hl = x.shape[0], K.heads_of(w)
    tb = max(K.CHUNK, K.BLOCK_HT // Hl // K.CHUNK * K.CHUNK)
    if tb >= T:
        return conv
    return K._in_conv(x[0:tb], w, conv, torch.clamp(nv.reshape(1).to(torch.int64), 0, tb), K.NKI_BARRIERS)[2]


def _front_conv_fn(yin, w, conv, nv):
    """conv + SiLU (fp32) + "conv" barrier + one-hot conv state of every token block, from a given yin."""
    T, Hl = yin.shape[0], K.heads_of(w)
    tb = max(K.CHUNK, K.BLOCK_HT // Hl // K.CHUNK * K.CHUNK)
    outs, c = [], conv
    for t0 in range(0, T, tb):
        t1 = min(T, t0 + tb)
        nvb = torch.clamp(nv.reshape(1).to(torch.int64) - t0, 0, t1 - t0)
        qkv = yin[t0:t1, :w["conv"].shape[1]]
        full = torch.cat([c.to(qkv.dtype), qkv], 0)
        acc = w["conv"][0] * full[0:t1 - t0].float()
        for j in range(1, K.KCONV):
            acc = acc + w["conv"][j] * full[j:j + t1 - t0].float()
        outs.append(K.fusion_barrier(torch.nn.functional.silu(acc)))
        pos = torch.arange(t1 - t0 + K.KCONV - 1, device=yin.device, dtype=torch.int64)
        want = torch.arange(K.KCONV - 1, device=yin.device, dtype=torch.int64)[:, None] + nvb
        c = ((pos[None, :] == want).to(full.dtype) @ full).to(conv.dtype)
    return tuple(outs) + (c,)


def _blocks(T, Hl):
    tb = max(K.CHUNK, K.BLOCK_HT // Hl // K.CHUNK * K.CHUNK)
    return [(t0, min(T, t0 + tb)) for t0 in range(0, T, tb)]


def _front_nki_fn(impl):
    """Plan 22: the NKI front (`_in_conv_nki`: in-projection without barrier + the front kernel of `impl`) of every
    token block, states chained."""
    def fn(x, w, conv, nv):
        outs, c = [], conv
        for t0, t1 in _blocks(x.shape[0], K.heads_of(w)):
            yin, y, c = K._in_conv_nki(x[t0:t1], w, c, torch.clamp(nv.reshape(1).to(torch.int64) - t0, 0, t1 - t0),
                                       impl)
            outs += [yin, y]
        return tuple(outs) + (c,)
    return fn


def _front_kernel_fn(impl):
    """Plan 22: the front kernel of `impl` alone on a precomputed yin per token block (block b's incoming state: conv0,
    then the torch front's state after block 1)."""
    def fn(yin, w, conv0, conv1, nv):
        outs = []
        for b, (t0, t1) in enumerate(_blocks(yin.shape[0], K.heads_of(w))):
            nvb = torch.clamp(nv.reshape(1).to(torch.int64) - t0, 0, t1 - t0)
            outs += list(K.front_kernel(*K.front_kernel_args(yin[t0:t1], conv0 if b == 0 else conv1, w, nvb),
                                        impl=impl))
        return tuple(outs)
    return fn


def _kernel_fn(impl, blocks: bool):
    """The prefill kernel(s) alone on precomputed y / yin (per token block when `blocks`, the state chained). A
    conv-in-kernel impl reads yin and each block's incoming conv state (conv0, then the front's state after block 1)."""
    def fn(y, yin, w, ssm, nv, conv0, conv1):
        T, Hl = y.shape[0], ssm.shape[0]
        tb = max(K.CHUNK, K.BLOCK_HT // Hl // K.CHUNK * K.CHUNK) if blocks else T
        zs, S = [], ssm
        for b, t0 in enumerate(range(0, T, tb)):
            t1 = min(T, t0 + tb)
            nvb = torch.clamp(nv.reshape(1).to(torch.int64) - t0, 0, t1 - t0)
            if impl in K.CONV_IN_KERNEL:
                args = K.prefill_kernel_args3(yin[t0:t1], conv0 if b == 0 else conv1, w, S, nvb)
            else:
                args = K.prefill_kernel_args(y[t0:t1], yin[t0:t1], w, S, nvb)
            z, S = K.prefill_kernel(impl)(*args)
            zs.append(z)
        return torch.cat(zs, 0), S
    return fn


def _oproj_fn(z, w):
    return torch.nn.functional.linear(z, w["o_proj"]).float()


def _split_row(a, kind) -> bool:
    return not a.split_rows or kind in a.split_rows


def _bits(t):
    return t.contiguous().view(torch.uint8) if t.dtype in (torch.float32, torch.bfloat16) else t


def _bitwise(a, b) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(_bits(a), _bits(b)))


def _split_checks(a, T, tp, x, w, conv, ssm, dev, g):
    """Plan 22's check rows: per impl, 3 calls bitwise (determinism); partial / conv / ssm against every other impl
    (conv bitwise flag); isolation at n_valid nv_iso (rows >= nv_iso: two different junk fills -> bitwise the same
    valid partial rows, conv and ssm) and the same numerics against the other impls at nv_iso."""
    nv_iso = {2048: 1500, 4096: 3000}.get(T, T * 3 // 4)
    xj1, xj2 = x.cpu().clone(), x.cpu().clone()
    xj1[nv_iso:] = (torch.randn(T - nv_iso, x.shape[1], generator=g) * 3.0).to(x.dtype)
    xj2[nv_iso:] = (torch.randn(T - nv_iso, x.shape[1], generator=g) * 0.1).to(x.dtype)
    xj1, xj2 = xj1.to(dev), xj2.to(dev)
    nvT = torch.tensor(T, dtype=torch.int32).to(dev)
    nvI = torch.tensor(nv_iso, dtype=torch.int32).to(dev)
    full, iso = {}, {}
    for impl in a.impls:
        try:
            cf = rt.compile(PREFILL_FNS[impl])
            r = [[t.cpu() for t in cf(x, w, conv, ssm, nvT)] for _ in range(3)]
            det = all(_bitwise(p, q) for rr in r[1:] for p, q in zip(r[0], rr))
            i1 = [t.cpu() for t in cf(xj1, w, conv, ssm, nvI)]
            i2 = [t.cpu() for t in cf(xj2, w, conv, ssm, nvI)]
            isolated = (_bitwise(i1[0][:nv_iso], i2[0][:nv_iso]) and _bitwise(i1[1], i2[1])
                        and _bitwise(i1[2], i2[2]))
            full[impl], iso[impl] = r[0], i1
            row = dict(kind="kda_prefill_check3", impl=impl, tokens=T, tp=tp, deterministic3=det, n_valid_iso=nv_iso,
                       isolated=isolated)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            row = dict(kind="kda_prefill_check3", impl=impl, tokens=T, tp=tp, error=f"{type(e).__name__}: {e}"[:400])
        _emit_row(a, row)
    for impl in full:
        for ref in full:
            if ref == impl:
                continue
            (o1, c1, s1), (o2, c2, s2) = full[impl], full[ref]
            (p1, d1, t1), (p2, d2, t2) = iso[impl], iso[ref]
            _emit_row(a, dict(kind="kda_prefill_check3_vs", impl=impl, against=ref, tokens=T, tp=tp,
                              partial=_rel(o1.float(), o2.float()), conv=_rel(c1.float(), c2.float()),
                              ssm=_rel(s1, s2), conv_bitwise=_bitwise(c1, c2), n_valid_iso=nv_iso,
                              partial_iso=_rel(p1[:nv_iso].float(), p2[:nv_iso].float()), ssm_iso=_rel(t1, t2),
                              conv_bitwise_iso=_bitwise(d1, d2)))


def _emit_row(a, row):
    print(json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


def prefill_split(em, a, w, tp, dev, g):
    Hl = 64 // tp
    C, C3 = Hl * 128, 3 * Hl * 128
    for T in a.T:
        x = (torch.randn(T, 4096, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        conv = (torch.randn(3, C3, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        ssm = (torch.randn(Hl, 128, 128, generator=g) * 0.05).to(dev)
        nv = torch.tensor(T, dtype=torch.int32).to(dev)
        cpool = (torch.randn(DECODE_SLOTS, 3, C3, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        spool = (torch.randn(DECODE_SLOTS, Hl, 128, 128, generator=g) * 0.05).to(dev)
        slot = torch.tensor([5], dtype=torch.int32).to(dev)
        start = torch.tensor(T, dtype=torch.int32).to(dev)
        z = (torch.randn(T, C, generator=g)).to(torch.bfloat16).to(dev)
        fr = rt.compile(_front_fn)(x, w, conv, nv)
        y = torch.cat([fr[1], fr[3]], 0) if len(fr) == 5 else fr[1]
        yin = torch.cat([fr[0], fr[2]], 0) if len(fr) == 5 else fr[0]
        c1 = fr[4] if len(fr) == 5 else conv  # (a probe: the state after block 1 is the front's final one
        if _split_row(a, "front"):
            em.time("kda_prefill_front", "torch", "prefill", T, 1, tp, _front_fn, x, w, conv, nv)
        if _split_row(a, "oproj"):
            em.time("kda_prefill_oproj", "torch", "prefill", T, 1, tp, _oproj_fn, z, w)
        if _split_row(a, "front_in"):
            em.time("kda_prefill_front_in", "torch", "prefill", T, 1, tp, _front_in_fn, x, w)
        if _split_row(a, "front_conv"):
            em.time("kda_prefill_front_conv", "torch", "prefill", T, 1, tp, _front_conv_fn, yin, w, conv, nv)
        for fi in [i for i in a.impls if i in K.FRONT_IMPLS]:  # plan 22: the NKI front, whole and its kernel alone
            if _split_row(a, "front"):
                em.time("kda_prefill_front", fi, "prefill", T, 1, tp, _front_nki_fn(fi), x, w, conv, nv)
            if _split_row(a, "front_kernel"):
                em.time("kda_prefill_front_kernel", fi, "prefill", T, 1, tp, _front_kernel_fn(fi), yin, w, conv, c1,
                        nv)
        outs = {}
        for impl in a.impls:
            fn = PREFILL_FNS[impl]
            if _split_row(a, "composed"):
                em.time("kda_prefill", impl, "prefill", T, 1, tp, fn, x, w, conv, ssm, nv)
            if _split_row(a, "engine"):
                em.time("kda_prefill_engine", impl, "prefill", T, 1, tp, _engine_body(impl), x, w, cpool, spool,
                        slot, start, nv)
            if impl.startswith("nki") and impl not in K.FRONT_IMPLS:
                if _split_row(a, "kernel"):
                    em.time("kda_prefill_kernel", impl, "prefill", T, 1, tp, _kernel_fn(impl, True), y, yin, w, ssm,
                            nv, conv, c1)
                if _split_row(a, "kernel1"):
                    em.time("kda_prefill_kernel1", impl, "prefill", T, 1, tp, _kernel_fn(impl, False), y, yin, w,
                            ssm, nv, conv, c1)
            if a.split_rows and "check3" in a.split_rows:
                continue  # plan 22: the check rows below replace the two-call cross-check
            try:
                cf = rt.compile(fn)
                r1 = [t.cpu() for t in cf(x, w, conv, ssm, nv)]
                r2 = [t.cpu() for t in cf(x, w, conv, ssm, nv)]
                outs[impl] = (r1, all(torch.equal(p, q) for p, q in zip(r1, r2)))
            except Exception as e:  # noqa: BLE001
                print(f"kda_prefill {impl} T={T}: no cross-check output ({type(e).__name__}: {e})"[:400])
        base = a.impls[0]
        for impl in a.impls:
            if impl in outs and base in outs:
                (o1, c1, s1), det = outs[impl]
                o2, c2, s2 = outs[base][0]
                row = dict(kind="kda_prefill_check", impl=impl, against=base, tokens=T, tp=tp,
                           partial=_rel(o1.float(), o2.float()), conv=_rel(c1.float(), c2.float()), ssm=_rel(s1, s2),
                           deterministic=det)
                print(json.dumps(row), flush=True)
                with open(a.out, "a") as f:
                    f.write(json.dumps(row) + "\n")
        if a.split_rows and "check3" in a.split_rows:
            _split_checks(a, T, tp, x, w, conv, ssm, dev, g)


_NEFFS = []


def _hook_neffs():
    """Record the NEFF of every region this process loads (neuron-explorer needs it to decode a device profile)."""
    import libtorch_neuronx_lite.compile.native_backend as nb
    if getattr(nb, "_kda_bench_hooked", False):
        return
    orig = nb._resolve_neff

    def rec(artifact):
        r = orig(artifact)
        _NEFFS.append(r[0])
        return r
    nb._resolve_neff = rec
    nb._kda_bench_hooked = True


def _device_profile(cf, args, out_dir, tag, calls=2):
    """NTFF device profile of `calls` calls of the compiled region `cf`, summarized by neuron-explorer
    (summary-json, saved as <out_dir>/kprof_<tag>.json); returns the summary text."""
    import shutil
    import subprocess
    from pathlib import Path
    root = Path(out_dir) / f"prof_{tag}"
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        rt.wait(cf(*args))
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(root), ["system_profile", "device_profile"], [0], None, None)
    try:
        for _ in range(calls):
            rt.wait(cf(*args))
    finally:
        runtime.stop_profiling()
    sessions = sorted(p for p in root.glob("*/*") if p.is_dir())
    for n in dict.fromkeys(_NEFFS):
        shutil.copy(n, sessions[0] / os.path.basename(n))
    r = subprocess.run(["neuron-explorer", "view", "-d", str(sessions[0]), "--output-format", "summary-json",
                        "--disable-ui", "--force"], capture_output=True, text=True, timeout=900, cwd=str(root))
    (Path(out_dir) / f"kprof_{tag}.json").write_text(r.stdout)
    if r.returncode:
        print(f"neuron-explorer rc {r.returncode}: {r.stderr[-800:]}", flush=True)
    shutil.rmtree(root, ignore_errors=True)
    # one plain unprofiled call frees the profiler's device memory (round 18 HANDOFF)
    rt.wait(cf(*args))
    return r.stdout


def prefill_kprof(em, a, w, tp, dev, g):
    """Plan 5 kernel iteration: each prefill kernel impl alone (per token block, the state chained) and composed
    (kda_prefill), timed on the same inputs; the kernel outputs (z, the fp32 state) against the first impl's and
    run-to-run; with --prof an NTFF device profile summary of each kernel region."""
    Hl = 64 // tp
    C3 = 3 * Hl * 128
    for T in a.T:
        x = (torch.randn(T, 4096, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        conv = (torch.randn(3, C3, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        ssm = (torch.randn(Hl, 128, 128, generator=g) * 0.05).to(dev)
        for nvi in (T, T - 1500):  # full chunk and padding inside a chunk / token block
            nv = torch.tensor(nvi, dtype=torch.int32).to(dev)
            fr = rt.compile(_front_fn)(x, w, conv, nv)
            y = torch.cat([fr[1], fr[3]], 0) if len(fr) == 5 else fr[1]
            yin = torch.cat([fr[0], fr[2]], 0) if len(fr) == 5 else fr[0]
            c1 = rt.compile(_front_state1)(x, w, conv, nv)  # the conv state entering token block 2
            kargs = (y, yin, w, ssm, nv, conv, c1)
            outs = {}
            for impl in a.impls:
                kf = _kernel_fn(impl, True)
                if nvi == T:
                    em.time("kda_prefill_kernel", impl, "prefill", T, 1, tp, kf, *kargs)
                    em.time("kda_prefill", impl, "prefill", T, 1, tp, PREFILL_FNS[impl], x, w, conv, ssm, nv)
                try:
                    cf = rt.compile(kf)
                    r1 = [t.cpu() for t in cf(*kargs)]
                    r2 = [t.cpu() for t in cf(*kargs)]
                    outs[impl] = (r1, all(torch.equal(p, q) for p, q in zip(r1, r2)))
                    if a.prof and nvi == T:
                        txt = _device_profile(cf, kargs, os.path.dirname(a.out), f"{impl}_T{T}")
                        print(f"kprof {impl}: {txt[:3000]}", flush=True)
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    print(f"kda_prefill_kernel {impl} T={T}: no output ({type(e).__name__}: {e})"[:600])
            base = a.impls[0]
            for impl in a.impls:
                if impl in outs and base in outs:
                    (z1, s1), det = outs[impl]
                    z0, s0 = outs[base][0]
                    n = nvi
                    row = dict(kind="kda_prefill_kernel_check", impl=impl, against=base, tokens=T, n_valid=n, tp=tp,
                               z=_rel(z1[:n].float(), z0[:n].float()), ssm=_rel(s1, s0),
                               z_bitwise=bool(torch.equal(z1[:n], z0[:n])), ssm_bitwise=bool(torch.equal(s1, s0)),
                               finite=bool(z1[:n].float().isfinite().all() and s1.isfinite().all()), deterministic=det)
                    print(json.dumps(row), flush=True)
                    with open(a.out, "a") as f:
                        f.write(json.dumps(row) + "\n")


def prefill_selftest(a, tp, dev, ck):
    """Plan 5's on-device self-test rung: the startup self-test's KDA prefill checks (`glmflash.service.selftest`:
    kda_prefill against the fp32 CPU math, TOL; kda_vs_torch against the compiled torch block on device, score <= 1)
    on the production default (`kda.kda_prefill`, impl "nki") at the self-test's T 2048 (n_valid 2048 / 1500) and at
    the engine's chunk T 4096 (two token blocks; n_valid 4096 / 3096: padding inside the second block), on layer 4's
    rank shards, plus run-to-run determinism. Returns the number of failed cases."""
    from glmflash.service import selftest as st

    Hl = 64 // tp
    in_norm = ck.get(f"layers.{st.KDA_LAYER}.input_layernorm.weight")
    kda_fn, torch_fn = rt.compile(st._kda_region), rt.compile(st._kda_torch_region)
    fails = 0
    for rank in a.ranks:
        w_cpu = K.shard_kda(ck, st.KDA_LAYER, rank, tp)
        wd = to_device(w_cpu, dev)
        for T, nv in ((2048, 2048), (2048, 1500), (4096, 4096), (4096, 3096)):
            if T not in a.T:
                continue
            n = torch.tensor(nv, dtype=torch.int32)
            x, conv, ssm = st.kda_case_inputs(T, Hl, seed=7000 + nv, norm_w=in_norm)
            o1 = [t.cpu() for t in kda_fn(x.to(dev), wd, conv.to(dev), ssm.to(dev), n.to(dev))]
            o2 = [t.cpu() for t in kda_fn(x.to(dev), wd, conv.to(dev), ssm.to(dev), n.to(dev))]
            det = all(torch.equal(p, q) for p, q in zip(o1, o2))
            err = st.kda_check(x, w_cpu, conv, ssm, nv, *[t.float() for t in o1])
            xv, conv, ssm = st.kda_vs_torch_inputs(T, Hl, seed=7000 + nv, norm_w=in_norm)
            outs = [[t.cpu().float() for t in f(xv.to(dev), wd, conv.to(dev), ssm.to(dev), n.to(dev))]
                    for f in (kda_fn, torch_fn)]
            score, d = st.kda_vs_torch_check(nv, *outs)
            ok = det and err <= st.TOL and score <= 1.0
            fails += not ok
            row = dict(kind="kda_prefill_selftest", impl=K.PREFILL_IMPL, kernel=K.PREFILL_KERNEL, layer=st.KDA_LAYER,
                       rank=rank, tp=tp, tokens=T, n_valid=nv, kda_prefill_rel=err, tol=st.TOL,
                       kda_vs_torch_score=score, ssm_vs_torch=d["ssm"], out_vs_torch=d["out"],
                       conv_equal=d["conv_equal"], finite=d["finite"], deterministic=det, ok=ok)
            print(("SELFTEST PASS " if ok else "SELFTEST FAIL ") + json.dumps(row), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")
    return fails


def _rel(a, b) -> float:
    a, b = a.cpu().double(), b.cpu().double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


class Emitter:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.env = rt.env_summary()

    def time(self, kind, impl, phase, tokens, batch, tp, fn, *args, iters=30):
        row = dict(kind=kind, impl=impl, phase=phase, tokens=tokens, batch=batch, context=0, tp=tp, ep=1, dtype="bf16")
        try:
            cf = rt.compile(fn)
            t0 = time.time()
            rt.wait(cf(*args))
            row["first_call_s"] = round(time.time() - t0, 2)
            t = rt.bench(cf, *args, iters=iters, warm=3)
            row.update(latency_ms=t.latency_ms, pipelined_ms=t.pipelined_ms, p90_latency_ms=t.p90_latency_ms)
            try:
                db = rt.device_bench(cf, *args, iters=iters, warm=3)
                row["device_ms"] = db["total_median_ms"]
                row["device_p90_ms"] = db["p90_ms"]
            except Exception as e:  # noqa: BLE001
                row["device_ms"] = None
                row["device_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            i = msg.find("ERROR")
            row.update(latency_ms=None, pipelined_ms=None, p90_latency_ms=None, device_ms=None,
                       error=f"{type(e).__name__}: {(msg[i:] if i >= 0 else msg)[:600]}")
            traceback.print_exc()
        row["host_loadavg"] = os.getloadavg()[0]
        row["env"] = self.env
        print(json.dumps({k: v for k, v in row.items() if k != "env"}), flush=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")
        return row


# --------------------------------------------------------------------------------------------- plan 9: kernel alone


def _fused_case(ck, layer, tp, B, seed):
    """CPU inputs of one fused-kernel case: the self-test's (`selftest.kda_decode_vs_torch_inputs`: normed rows x10,
    fresh non-zero pools, distinct slots) on max(17, B + 1) slots, and the kernel's prepared arguments (CPU)."""
    from glmflash.service import selftest as ST

    Hl = 64 // tp
    S = _slots_for(B)
    norm_w = ck.get(f"layers.{layer}.input_layernorm.weight")
    x, cp, sp, sl = ST.kda_decode_vs_torch_inputs(B, Hl, S, seed=seed, norm_w=norm_w)
    return x, cp, sp, sl


def _runs(impl, B) -> bool:
    return B <= 32  # round 17's kernels (production and retained) stop at B 32 (B_MAX)


def _bits_equal(a, b) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a.view(torch.uint8) if a.dtype in (
        torch.float32, torch.bfloat16) else a, b.view(torch.uint8) if b.dtype in (torch.float32, torch.bfloat16) else b))


def _cmp_outputs(o, r) -> dict:
    """Kernel outputs (part [2, B, 4096] fp32, new_conv, new_ssm, yinx) of an impl against the reference impl's."""
    part_o, part_r = o[0][0] + o[0][1], r[0][0] + r[0][1]
    return dict(part_rel=_rel(part_o, part_r), part_bitwise=_bits_equal(o[0], r[0]),
                conv_bitwise=_bits_equal(o[1], r[1]), ssm_rel=_rel(o[2], r[2]), ssm_bitwise=_bits_equal(o[2], r[2]),
                yinx_bitwise=_bits_equal(o[3], r[3]), yinx_rel=_rel(o[3].float(), r[3].float()),
                finite=all(bool(t.float().isfinite().all()) for t in o))


def fused_phase(a, em, ck, tp, dev) -> int:
    """Plan 9: the fused decode kernel alone, every impl of --impls on the same device arguments per B. --check: each
    impl's outputs against the first impl's (twice: determinism) and, for the production kernel, the service
    self-test's comparison (the production region vs the compiled torch block from the kernel's yin, + the
    in-projection check) at every B; exits non-zero on any failure. Then --rounds interleaved timing rounds (device
    time of the kernel's NEFF), then the NTFF profiles of --profile-B."""
    from glmflash.service import selftest as ST

    w_cpu = K.shard_kda(ck, a.layer, 0, tp)
    w = to_device(w_cpu, dev)
    impls = [i for i in a.impls if i in FUSED_KERNELS]
    fails = []
    cases = {}
    for B in a.B:
        x, cp, sp, sl = _fused_case(ck, a.layer, tp, B, seed=9000 + B)
        args_cpu = K.decode_fused_args(x, w_cpu, cp, sp, sl)
        args = tuple(t.contiguous().to(dev) for t in args_cpu)
        cases[B] = (x, cp, sp, sl, args)
        if not a.check:
            continue
        outs = {}
        for impl in [i for i in impls if _runs(i, B)]:
            try:
                cf = rt.compile(_kernel_region(impl))
                o1 = [t.cpu() for t in cf(*args)]
                o2 = [t.cpu() for t in cf(*args)]
                ref = next(iter(outs), impl)
                outs[impl] = o1
                det = all(_bits_equal(p, q) for p, q in zip(o1, o2))
                row = dict(kind="kda_decode_kernel_check", impl=impl, ref=ref, B=B, tp=tp, layer=a.layer,
                           deterministic=det, **_cmp_outputs(o1, outs[ref]))
                ok = det and row["finite"] and row["conv_bitwise"] and row["yinx_bitwise"] and \
                    row["ssm_rel"] <= 1e-5 and row["part_rel"] <= 5e-4
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                row = dict(kind="kda_decode_kernel_check", impl=impl, B=B, error=f"{type(e).__name__}: {e}"[:600])
                ok = False
            row["ok"] = ok
            print("FUSED_CHECK", "PASS" if ok else "FAIL", json.dumps(row), flush=True)
            if not ok:
                fails.append(row)
        # the service self-test's comparison (production default = "nki") at this B, on the same inputs
        try:
            prod = rt.compile(ST._kda_decode_region)
            ref = rt.compile(ST._kda_decode_torch_region)
            o = prod(x.to(dev), w, cp.to(dev, copy=True), sp.to(dev, copy=True), sl.to(dev))
            nk = [t.cpu() for t in o]
            r = ref(x.to(dev), o[3], w, cp.to(dev, copy=True), sp.to(dev, copy=True), sl.to(dev))
            rf = [t.cpu() for t in r]
            inproj = ST.inproj_check(nk[3], rf[3], x, w_cpu["w_in"])
            score, d = ST.kda_decode_vs_torch_check([t.float() for t in nk[:3]], [t.float() for t in rf[:3]], inproj)
            row = dict(kind="kda_decode_selftest", B=B, score=score, detail=d, ok=bool(score <= 1.0))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            row = dict(kind="kda_decode_selftest", B=B, error=f"{type(e).__name__}: {e}"[:600], ok=False)
        print("FUSED_SELFTEST", "PASS" if row["ok"] else "FAIL", json.dumps(row, default=str), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        if not row["ok"]:
            fails.append(row)
    if fails:
        print(f"FUSED_CHECK FAILED: {len(fails)} failures; no timing", flush=True)
        return 3
    for r in range(a.rounds):
        for B in a.B:
            for impl in [i for i in (impls if r % 2 == 0 else impls[::-1]) if _runs(i, B)]:
                row = em.time("kda_decode_kernel", impl, "decode", B, B, tp, _kernel_region(impl), *cases[B][4])
                print("FUSED_TIME", json.dumps(dict(impl=impl, B=B, round=r, device_ms=row.get("device_ms"),
                                                    device_p90_ms=row.get("device_p90_ms"),
                                                    latency_ms=row.get("latency_ms"))), flush=True)
    rc = 0
    for B in a.profile_B:
        if B not in cases:
            x, cp, sp, sl = _fused_case(ck, a.layer, tp, B, seed=9000 + B)
            cases[B] = (x, cp, sp, sl, tuple(t.contiguous().to(dev) for t in K.decode_fused_args(x, w_cpu, cp, sp, sl)))
        for impl in a.profile_impls:
            rc |= profile_kernel(a, impl, B, cases[B][4])
    return rc


_NEFFS = []


def _hook_neffs():
    import libtorch_neuronx_lite.compile.native_backend as nb

    if getattr(nb, "_plan9_hooked", False):
        return
    orig = nb._resolve_neff

    def rec(artifact):
        r = orig(artifact)
        _NEFFS.append(r[0])
        return r

    nb._resolve_neff = rec
    nb._plan9_hooked = True


def profile_kernel(a, impl, B, args) -> int:
    """One NTFF device profile (NRT device_profile) of the kernel region at B (one call after warm-up), the NEFF(s)
    copied next to it, neuron-explorer summary-json and parquet ingest under --prof-dir/<impl>_B<B>. The parquet is
    analysed on the host (the image has no pyarrow)."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    _hook_neffs()
    out = Path(a.prof_dir) / f"{impl}_B{B}"
    out.mkdir(parents=True, exist_ok=True)
    try:
        _NEFFS.clear()
        f = rt.compile(_kernel_region(impl))
        for _ in range(3):
            rt.wait(f(*args))
        neffs = list(dict.fromkeys(_NEFFS))
        pdir = out / "session"
        pdir.mkdir(exist_ok=True)
        runtime = torch.classes.neuron.Runtime()
        runtime.start_profiling(str(pdir), ["system_profile", "device_profile"], [0], None, None)
        rt.wait(f(*args))
        runtime.stop_profiling()
        sessions = sorted(p for p in pdir.glob("*/*") if p.is_dir())
        ntff = sorted(str(p) for p in pdir.rglob("*.ntff"))
        print(f"PROFILE {impl} B{B}: sessions {[str(s) for s in sessions]} ntff {ntff[:4]} neffs {neffs}", flush=True)
        for n in neffs:
            shutil.copy(n, sessions[0] / os.path.basename(n))
        r = subprocess.run([rt.EXPLORER, "view", "-d", str(sessions[0]), "--output-format", "summary-json",
                            "--disable-ui", "--force"], capture_output=True, text=True, timeout=1200,
                           cwd=tempfile.mkdtemp())
        (out / "summary.json").write_text(r.stdout)
        print(f"PROFILE {impl} B{B}: summary rc {r.returncode} {r.stdout[:3000]} {r.stderr[-400:]}", flush=True)
        r2 = subprocess.run([rt.EXPLORER, "view", "-d", str(sessions[0]), "--ingest-only", "--data-path",
                             str(out / "parquet"), "--display-name", f"{impl}_B{B}", "--force"], capture_output=True,
                            text=True, timeout=1800, cwd=tempfile.mkdtemp())
        print(f"PROFILE {impl} B{B}: ingest rc {r2.returncode} {r2.stdout[-400:]} {r2.stderr[-600:]}", flush=True)
        size = sum(p.stat().st_size for p in pdir.rglob("*") if p.is_file())
        print(f"PROFILE {impl} B{B}: raw session {size / 2**20:.1f} MiB", flush=True)
        if size > 60 * 2**20:  # keep the job's outputs small: the parquet + summary are what the host analyses
            shutil.rmtree(pdir, ignore_errors=True)
        return 0 if r2.returncode == 0 else 1
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print(f"PROFILE {impl} B{B} ERROR {type(e).__name__}: {e}", flush=True)
        return 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--phase", nargs="+", default=["prefill", "decode"])
    ap.add_argument("--T", type=int, nargs="+", default=PREFILL_T)
    ap.add_argument("--B", type=int, nargs="+", default=DECODE_B)
    ap.add_argument("--impls", nargs="+", default=["nki", "torch"],
                    help="prefill: nki (default impl since round 9) | torch (the control) | torch_nobarrier; "
                         "decode: nki (default impl since round 11) | torch (the control) | torch_nobarrier")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--prof", action="store_true", help="prefill_kprof: NTFF device profile summary per kernel")
    ap.add_argument("--ranks", type=int, nargs="+", default=list(range(8)), help="prefill_selftest: rank shards")
    ap.add_argument("--out", default="logs/bench/kda.jsonl")
    ap.add_argument("--rounds", type=int, default=3, help="fused: interleaved timing rounds per (impl, B)")
    ap.add_argument("--check", action="store_true", help="fused: outputs vs the first impl + the self-test check")
    ap.add_argument("--profile-B", type=int, nargs="*", default=[], help="fused: NTFF device profile at these B")
    ap.add_argument("--profile-impls", nargs="*", default=["nki"])
    ap.add_argument("--split-rows", nargs="*", default=[],
                    help="prefill_split: only these rows (front oproj front_in front_conv front_kernel composed engine "
                         "kernel kernel1; check3 = plan 22's determinism / isolation / cross-impl rows); default all")
    ap.add_argument("--prof-dir", default=os.path.join(os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/bench"), "prof"))
    a = ap.parse_args(argv)
    torch.set_num_threads(8)
    em = Emitter(a.out)
    ck = Checkpoint(os.environ.get("GLM_MODEL_DIR", "/model"))
    dev = rt.device()
    g = torch.Generator().manual_seed(0)
    failed = 0
    for tp in a.tp:
        Hl = 64 // tp
        C3 = 3 * Hl * 128
        w = to_device(K.shard_kda(ck, a.layer, 0, tp), dev)
        if "prefill" in a.phase:
            for T in a.T:  # identical inputs for every impl
                x = (torch.randn(T, 4096, generator=g) * 0.5).to(torch.bfloat16).to(dev)
                conv = (torch.randn(3, C3, generator=g) * 0.5).to(torch.bfloat16).to(dev)
                ssm = (torch.randn(Hl, 128, 128, generator=g) * 0.05).to(dev)
                nv = torch.tensor(T, dtype=torch.int32).to(dev)
                outs = {}
                for impl in a.impls:
                    em.time("kda_prefill", impl, "prefill", T, 1, tp, PREFILL_FNS[impl], x, w, conv, ssm, nv)
                    try:  # one more call for the cross-check (the region is compiled and cached by now)
                        o, c, s = rt.compile(PREFILL_FNS[impl])(x, w, conv, ssm, nv)
                        outs[impl] = (o.cpu(), c.cpu(), s.cpu())
                    except Exception as e:  # noqa: BLE001
                        print(f"kda_prefill {impl} T={T}: no cross-check output ({type(e).__name__}: {e})"[:400])
                if "nki" in outs and "torch" in outs:
                    (o1, c1, s1), (o2, c2, s2) = outs["nki"], outs["torch"]
                    row = dict(kind="kda_prefill_check", tokens=T, tp=tp, partial=_rel(o1.float(), o2.float()),
                               conv=_rel(c1.float(), c2.float()), ssm=_rel(s1, s2))
                    print(json.dumps(row), flush=True)
                    with open(a.out, "a") as f:
                        f.write(json.dumps(row) + "\n")
        if "fused" in a.phase:
            rc = fused_phase(a, em, ck, tp, dev)
            if rc:
                return rc
        if "prefill_selftest" in a.phase:
            failed += prefill_selftest(a, tp, dev, ck)
        if "prefill_kprof" in a.phase:
            if a.prof:
                _hook_neffs()
            prefill_kprof(em, a, w, tp, dev, g)
        if "prefill_split" in a.phase:
            prefill_split(em, a, w, tp, dev, g)
        if "decode" in a.phase:
            for impl in a.impls:
                if impl not in DECODE_FNS:
                    continue
                fn = DECODE_FNS[impl]
                for B in a.B:
                    S = _slots_for(B)  # plan 9: B >= 17 on B + 1 slots (distinct slots for every row)
                    x = (torch.randn(B, 4096, generator=g) * 0.5).to(torch.bfloat16).to(dev)
                    conv = (torch.randn(S, 3, C3, generator=g) * 0.5).to(torch.bfloat16).to(dev)
                    ssm = (torch.randn(S, Hl, 128, 128, generator=g) * 0.05).to(dev)
                    slots = (torch.randperm(S - 1, generator=g)[:B] + 1).to(torch.int32).to(dev)
                    em.time("kda_decode", impl, "decode", B, B, tp, fn, x, w, conv, ssm, slots)
    if failed:
        print(f"SELFTEST: {failed} KDA prefill case(s) failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

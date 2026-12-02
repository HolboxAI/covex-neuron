"""Plan 20: the fused KDA decode kernel writing the new conv / ssm state into the pools in place (the production
`kda.kda_decode_in_place`, impl "ip" here), against plan 9's copy path ("copy": `kda.kda_decode` + `pool[slots] = new`).
Steps 1-2 (j90 / j93) also built source variants of the kernel (the write queue, the returned pools); kda.md "Plan 20".

Parts (one JSON row each, printed as `PROBE <json>` and appended to --out):
    alias     the NKI compile config's `operand_output_aliases` of prod / ip (`nki_hop._get_kernel_config`)
    check     per B: --steps chained steps from identical pools, copy path vs in-place: the whole pools bitwise after
              each step (every slot, the batch's and the untouched ones), the partials bitwise; the untouched slots
              unchanged; a repeat from fresh pools bitwise (deterministic)
    isolation slot s's state after a step is the same whatever other slots share the batch (row 0 = the same x and slot,
              rows 1.. different slots and x), in place and by the copy path
    padding   the engine's padding (rows past the live ones on scratch slot 0): live slots bitwise the copy path's
    readback  a region that reads `ssm_pool[slots]` after the in-place kernel (stale = XLA ordered the read before the
              hidden write)
    kout      (plan 8) the in-place kernels alone against the first of --ip, chained steps on the same device pools:
              part, yq, yinx and both pools bitwise after every step, deterministic
    time      composed decode phase per B: copy (kda_decode + pool writes), nowrite (kda_decode, outputs dropped), ip
              (in-place kernel); and the kernel alone (prod vs ip), interleaved rounds
    (i15 plan 20: the decode phase's glue around the served kernel; GLUE arms, usable in --ip of check / isolation /
    padding)
    auxcheck  `kda._decode_aux` computed on the device (a region as the head's per-call one) vs the load-time
              `kda.decode_aux_load` (device-built: must be bitwise) and vs the CPU's `_decode_aux` (j44: differs in the
              last ulps), for every KDA layer and tp-8 rank of the checkpoint
    gcheck    every --ip GLUE arm against "ip_head" (the head's phase), the same served kernel: --steps chained steps on
              the same device pools (partial, both whole pools bitwise after every step), deterministic (a repeat from
              fresh pools), the untouched slots unchanged; + the engine's padding (rows on scratch slot 0)
    gtime     phase per GLUE arm of --ip and the kernel alone ("kern": the served kernel on CPU-prepared arguments), --B,
              --rounds interleaved (run one process per round: --round0 sets the order)
    prof      one NTFF device profile of --prof-arm (a GLUE arm's phase region or "kern") at --B[0] (one per process)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import tempfile
import time
import traceback
from pathlib import Path

import torch

from glmflash.neuron import runtime as rt
from glmflash.neuron.bench.bench_kda import Emitter
from glmflash.neuron.ops import kda as K
from glmflash.neuron.ops.common import to_device
from glmflash.reference.weights import Checkpoint

TOL = dict(ssm=5e-8, part=4e-4)  # plan 8 stage B against stage A / the copy path (the plan's tolerances)
VARIANTS = {  # plan 8: source variants of an in-place kernel: name -> (function, {old: new})
    "ip_b_vec": ("kda_decode_fused_tkg_ip", {'O_SEL = "pe"': 'O_SEL = "vec"'}),  # stage B, o by VectorE (j22 ip_b)
    "ip_a0": ("kda_decode_fused_tkg_ip_a", {"READ_ROW = True": "READ_ROW = False",  # stage A as j13 measured it
                                            "CONV_EARLY = True": "CONV_EARLY = False"}),
}  # plan 20 step 2: "ip" is the production in-place kernel (`kda._FUSED_K_IP`); j90 / j93 measured the
#                queue variants and the returned-pool form (kda.md "Plan 20")
_K = {}
GLUE = {  # i15 plan 20: name -> (load-time dec_aux, flat partial add, slot clamp); the served kernel in each
    "ip_head": (False, False, True),  # the head's phase (f31ae49f): aux exp / cat per call, parts[0] + parts[1]
    "ip_glue0": (True, True, True),  # the new production phase (`kda.kda_decode_in_place`)
    "ip_aux0": (True, False, True),
    "ip_add0": (False, True, True),
    "ip_noclamp": (False, False, False),  # the head without the slot clamp (cost probe only: not served)
    "ip_glue0nc": (True, True, False),  # glue0 without the clamp (cost probe only)
}


def kernel(name):
    """GLUE arms: the served in-place kernel. wrap_nki caller of the production kernel ("prod") or a VARIANTS source variant (built outside any region)."""
    if name in GLUE:
        name = "ip"
    if name not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        if name == "prod":
            _K[name] = K._FUSED_K
        elif name == "ip":
            _K[name] = K._FUSED_K_IP
        elif name == "ip_p20":  # plan 8: plan 20's in-place kernel, retained (the control)
            _K[name] = K._FUSED_K_IP_P20
        elif name == "ip_a":  # plan 8: stage A, retained (bitwise the copy path)
            _K[name] = K._FUSED_K_IP_A
        elif name == "ip_b":  # plan 7 (glm-gpu-01): plan 8's stage B, the head's served kernel (= "ip" at the head)
            _K[name] = K._FUSED_K_IP
        elif name.startswith("ip_q"):  # plan 7: stage B's queue re-plan and its arms, each its own entry point
            _K[name] = K.ip_kernel(name)
        else:
            src = Path(K.__file__).with_name("kda_decode_fused_nki.py").read_text()
            fn, subs = VARIANTS[name]
            for a, b in subs.items():
                assert src.count(a) == 1, (name, a)
                src = src.replace(a, b)
            path = Path(tempfile.mkdtemp(prefix=f"kda_{name}_")) / f"kda_decode_fused_nki_{name}.py"
            path.write_text(src)
            spec = importlib.util.spec_from_file_location(f"kda_decode_fused_nki_{name}", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _K[name] = wrap_nki(nki.jit(getattr(mod, fn)))
    return _K[name]


def emit(out, row):
    print("PROBE", json.dumps(row, default=str), flush=True)
    with open(out, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def bits_equal(a, b) -> bool:
    a, b = a.cpu(), b.cpu()
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype in (torch.float32, torch.bfloat16):
        a, b = a.view(torch.int16 if a.dtype == torch.bfloat16 else torch.int32), b.view(
            torch.int16 if b.dtype == torch.bfloat16 else torch.int32)
    return bool(torch.equal(a, b))


# ----------------------------------------------------------------------------------------------------------- regions


def copy_region(x, w, conv_pool, ssm_pool, slots):
    part, conv2, ssm2 = K.kda_decode(x, w, conv_pool, ssm_pool, slots)
    conv_pool[slots] = conv2
    ssm_pool[slots] = ssm2
    return part


def nowrite_region(x, w, conv_pool, ssm_pool, slots):
    part, conv2, ssm2 = K.kda_decode(x, w, conv_pool, ssm_pool, slots)
    return part


def in_place_region(x, w, conv_pool, ssm_pool, slots):
    """The engine's in-place decode (`kda.kda_decode_in_place`, the production default since plan 20)."""
    return K.kda_decode_in_place(x, w, conv_pool, ssm_pool, slots)


def glue_region_for(name):
    aux, flat, clamp = GLUE[name]
    kern = K._FUSED_K_IP

    def fn(x, w, conv_pool, ssm_pool, slots):
        w_ = w if aux else {k: v for k, v in w.items() if k != "dec_aux"}
        args = list(K.decode_fused_args(x, w_, conv_pool, ssm_pool, slots))
        if not clamp:
            args[5] = slots.reshape(1, x.shape[0])
        parts = kern[K.DECODE_PROGS](*args)[0]
        return K.sum_parts(parts) if flat else parts[0] + parts[1]
    return fn


def ip_region_for(name):
    if name == "ip":
        return in_place_region
    if name in GLUE:
        return glue_region_for(name)
    kern = kernel(name)

    def fn(x, w, conv_pool, ssm_pool, slots):
        outs = kern[K.DECODE_PROGS](*K.decode_fused_args(x, w, conv_pool, ssm_pool, slots))
        parts = outs[0]
        return parts[0] + parts[1]
    return fn


def ip_readback_region_for(name):
    kern = kernel(name)

    def fn(x, w, conv_pool, ssm_pool, slots):
        outs = kern[K.DECODE_PROGS](*K.decode_fused_args(x, w, conv_pool, ssm_pool, slots))
        parts = outs[0]
        return parts[0] + parts[1], ssm_pool[slots].contiguous(), conv_pool[slots].contiguous()
    return fn


def kernel_region_for(name):
    kern = kernel(name)

    def fn(*args):
        return kern[K.DECODE_PROGS](*args)
    return fn


# ----------------------------------------------------------------------------------------------------------- inputs


def case(ck, layer, B, S, seed, Hl=8):
    from glmflash.service import selftest as ST

    norm_w = ck.get(f"layers.{layer}.input_layernorm.weight")
    return ST.kda_decode_vs_torch_inputs(B, Hl, S, seed=seed, norm_w=norm_w)


def run_steps(fn, xs, w, cp, sp, slots, dev):
    """Chained steps of a compiled region on device copies of the pools: [(part, conv_pool, ssm_pool)] per step."""
    cpd, spd = cp.to(dev, copy=True), sp.to(dev, copy=True)
    out = []
    for x in xs:
        p = fn(x.to(dev), w, cpd, spd, slots.to(dev))
        rt.wait(p)
        out.append((p.cpu(), cpd.cpu().clone(), spd.cpu().clone()))
    return out


# ----------------------------------------------------------------------------------------------------------- parts


def part_alias(a, w_cpu):
    from libtorch_neuronx_lite.nki import nki_hop

    rows = []
    x, cp, sp, sl = case(a.ck, a.layer, 8, 17, seed=1)
    args = K.decode_fused_args(x, w_cpu, cp, sp, sl)
    for name in ["prod", "ip"]:
        try:
            caller = kernel(name)
            res = nki_hop._get_kernel_config(caller.kernel_idx, (K.DECODE_PROGS,), args, caller.kernel_arg_names, -1)
            rows.append(dict(part="alias", impl=name, operand_output_aliases=res.operand_output_aliases,
                             outputs=[(str(d), list(s)) for d, s in res.return_types]))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            rows.append(dict(part="alias", impl=name, error=f"{type(e).__name__}: {e}"[:800]))
    return rows


def part_check(a, w, dev):
    rows, ok = [], True
    for B in a.B:
        S = max(17, B + 1)
        x, cp, sp, sl = case(a.ck, a.layer, B, S, seed=2000 + B)
        xs = [x] + [case(a.ck, a.layer, B, S, seed=3000 + 10 * B + i)[0] for i in range(a.steps - 1)]
        untouched = sorted(set(range(S)) - set(sl.tolist()))
        ref = run_steps(rt.compile(copy_region), xs, w, cp, sp, sl, dev)
        for name in a.ip:
            try:
                f = rt.compile(ip_region_for(name))
                got = run_steps(f, xs, w, cp, sp, sl, dev)
                rep = run_steps(f, xs, w, cp, sp, sl, dev)
                r = dict(part="check", impl=name, B=B, S=S, slots=sl.tolist(), untouched=untouched)
                for i, ((pr, cr, sr), (pg, cg, sg), (pq, cq, sq)) in enumerate(zip(ref, got, rep)):
                    r[f"step{i}"] = dict(
                        part_bitwise=bits_equal(pg, pr), conv_pool_bitwise=bits_equal(cg, cr),
                        ssm_pool_bitwise=bits_equal(sg, sr),
                        untouched_unchanged=bits_equal(cg[untouched], cp[untouched]) and bits_equal(
                            sg[untouched], sp[untouched]),
                        batch_slots_changed=not bits_equal(sg[sl.long()], sp[sl.long()]),
                        deterministic=bits_equal(pq, pg) and bits_equal(cq, cg) and bits_equal(sq, sg),
                        part_rel=rt.rel_err(pg.float(), pr.float()),
                        ssm_rel=rt.rel_err(sg[sl.long()], sr[sl.long()]))  # (plan 8: the batch slots)
                tol = name in a.tol_impls  # plan 8 stage B: the partial / state within TOL, the rest bitwise
                r["tol"] = TOL if tol else None
                r["ok"] = all(all(v for k, v in r[f"step{i}"].items() if not k.endswith("_rel")
                                  and not (tol and k in ("part_bitwise", "ssm_pool_bitwise")))
                              and (not tol or (r[f"step{i}"]["ssm_rel"] <= TOL["ssm"]
                                               and r[f"step{i}"]["part_rel"] <= TOL["part"]))
                              for i in range(a.steps))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                r = dict(part="check", impl=name, B=B, error=f"{type(e).__name__}: {e}"[:800], ok=False)
            ok &= r["ok"]
            rows.append(r)
    return rows, ok


def part_isolation(a, w, dev):
    """Slot 3's row (same x row, same slot) in two batches with different batch-mates, from the same pools."""
    rows, ok = [], True
    B, S = 8, 17
    x1, cp, sp, _ = case(a.ck, a.layer, B, S, seed=4001)
    x2 = case(a.ck, a.layer, B, S, seed=4002)[0].clone()
    x2[0] = x1[0]
    s1 = torch.tensor([3, 1, 2, 4, 5, 6, 7, 8], dtype=torch.int32)
    s2 = torch.tensor([3, 16, 15, 14, 13, 12, 11, 10], dtype=torch.int32)
    for name, fn in [("copy", copy_region)] + [(n, ip_region_for(n)) for n in a.ip]:
        try:
            f = rt.compile(fn)
            (p1, c1, q1), = run_steps(f, [x1], w, cp, sp, s1, dev)
            (p2, c2, q2), = run_steps(f, [x2], w, cp, sp, s2, dev)
            r = dict(part="isolation", impl=name, slot=3, conv_bitwise=bits_equal(c1[3], c2[3]),
                     ssm_bitwise=bits_equal(q1[3], q2[3]), row0_part_bitwise=bits_equal(p1[0], p2[0]))
            r["ok"] = r["conv_bitwise"] and r["ssm_bitwise"] and r["row0_part_bitwise"]
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            r = dict(part="isolation", impl=name, error=f"{type(e).__name__}: {e}"[:800], ok=False)
        ok &= r["ok"]
        rows.append(r)
    return rows, ok


def part_padding(a, w, dev):
    """The engine's decode padding: live rows on slots 1..5, rows 5..7 on scratch slot 0 (engine.decode_launch)."""
    rows, ok = [], True
    B, S = 8, 17
    x, cp, sp, _ = case(a.ck, a.layer, B, S, seed=5001)
    sl = torch.tensor([4, 1, 7, 2, 9, 0, 0, 0], dtype=torch.int32)
    live = [4, 1, 7, 2, 9]
    ref = run_steps(rt.compile(copy_region), [x], w, cp, sp, sl, dev)[0]
    for name in a.ip:
        try:
            f = rt.compile(ip_region_for(name))
            got = run_steps(f, [x], w, cp, sp, sl, dev)[0]
            rep = run_steps(f, [x], w, cp, sp, sl, dev)[0]
            others = [s for s in range(1, S) if s not in live]
            r = dict(part="padding", impl=name, live=live,
                     live_conv_bitwise=bits_equal(got[1][live], ref[1][live]),
                     live_ssm_bitwise=bits_equal(got[2][live], ref[2][live]),
                     live_part_bitwise=bits_equal(got[0][:5], ref[0][:5]),
                     others_unchanged=bits_equal(got[1][others], cp[others]) and bits_equal(got[2][others], sp[others]),
                     live_deterministic=bits_equal(rep[2][live], got[2][live]) and bits_equal(rep[0][:5], got[0][:5]),
                     scratch0_equals_copy_path=bits_equal(got[2][0], ref[2][0]) and bits_equal(got[1][0], ref[1][0]),
                     scratch0_deterministic=bits_equal(rep[2][0], got[2][0]),
                     live_ssm_rel=rt.rel_err(got[2][live], ref[2][live]),
                     live_part_rel=rt.rel_err(got[0][:5].float(), ref[0][:5].float()))
            if name in a.tol_impls:  # plan 8 stage B: the live state / partial within TOL, the rest bitwise
                r["tol"] = TOL
                r["ok"] = all(r[k] for k in ("live_conv_bitwise", "others_unchanged", "live_deterministic")) and \
                    r["live_ssm_rel"] <= TOL["ssm"] and r["live_part_rel"] <= TOL["part"]
            else:
                r["ok"] = all(r[k] for k in ("live_conv_bitwise", "live_ssm_bitwise", "live_part_bitwise",
                                             "others_unchanged", "live_deterministic"))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            r = dict(part="padding", impl=name, error=f"{type(e).__name__}: {e}"[:800], ok=False)
        ok &= r["ok"]
        rows.append(r)
    return rows, ok


def part_readback(a, w, dev):
    rows = []
    B, S = 8, 17
    x, cp, sp, sl = case(a.ck, a.layer, B, S, seed=6001)
    ref = run_steps(rt.compile(copy_region), [x], w, cp, sp, sl, dev)[0]
    for name in a.ip:
        try:
            f = rt.compile(ip_readback_region_for(name))
            cpd, spd = cp.to(dev, copy=True), sp.to(dev, copy=True)
            p, s_rb, c_rb = f(x.to(dev), w, cpd, spd, sl.to(dev))
            rt.wait(p)
            idx = sl.long()
            rows.append(dict(part="readback", impl=name,
                             readback_ssm_is_new=bits_equal(s_rb.cpu(), ref[2][idx]),
                             readback_ssm_is_old=bits_equal(s_rb.cpu(), sp[idx]),
                             readback_conv_is_new=bits_equal(c_rb.cpu(), ref[1][idx]),
                             pool_after_is_new=bits_equal(spd.cpu(), ref[2])))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            rows.append(dict(part="readback", impl=name, error=f"{type(e).__name__}: {e}"[:800]))
    return rows


def part_kout(a, w, dev):
    """Plan 8: every in-place kernel of --ip against the first one (the retained "ip_p20" in plan 8's runs), the
    kernel alone on identical arguments per B, --steps chained calls on the same slots: part, yq, yinx and both whole
    pools bitwise after every call; each kernel twice from fresh pools (deterministic). An impl in --tol-impls (plan 8
    stage B: the TensorE operand roles swapped) passes within TOL instead: conv pool, yq and yinx bitwise, the batch
    slots' state <= TOL["ssm"] rel, the partial <= TOL["part"] rel, the untouched slots unchanged, deterministic."""
    rows, ok = [], True
    for B in a.B:
        S = max(17, B + 1)
        x, cp, sp, sl = case(a.ck, a.layer, B, S, seed=8000 + B)
        xs = [x] + [case(a.ck, a.layer, B, S, seed=8100 + 10 * B + i)[0] for i in range(a.steps - 1)]
        untouched = sorted(set(range(S)) - set(sl.tolist()))

        def run(name):
            kern = kernel(name)

            def region(x_, w_, cp_, sp_, sl_):  # as ip_region_for, returning every kernel output
                parts, yq, yinx = kern[K.DECODE_PROGS](*K.decode_fused_args(x_, w_, cp_, sp_, sl_))
                return parts, yq, yinx
            f = rt.compile(region)
            cpd, spd = cp.to(dev, copy=True), sp.to(dev, copy=True)
            out = []
            for xi in xs:  # chained steps on the same device pools
                o = f(xi.to(dev), w, cpd, spd, sl.to(dev))
                rt.wait(o[0])
                out.append([t.cpu() for t in o] + [cpd.cpu().clone(), spd.cpu().clone()])
            return out
        ref = None
        for name in a.ip:
            try:
                o1, o2 = run(name), run(name)
                ref = ref or o1
                r = dict(part="kout", impl=name, ref=a.ip[0], B=B, steps=a.steps)
                for i, (g, q, e) in enumerate(zip(o1, o2, ref)):
                    r[f"step{i}"] = dict(zip(("part", "yq", "yinx", "conv_pool", "ssm_pool"),
                                             (bits_equal(u, v) for u, v in zip(g, e))))
                    r[f"step{i}"]["deterministic"] = all(bits_equal(u, v) for u, v in zip(g, q))
                    r[f"step{i}"]["ssm_rel"] = rt.rel_err(g[4][sl.long()], e[4][sl.long()])
                    r[f"step{i}"]["part_rel"] = rt.rel_err(g[0].float(), e[0].float())
                    r[f"step{i}"]["untouched"] = bits_equal(g[3][untouched], cp[untouched]) and bits_equal(
                        g[4][untouched], sp[untouched])
                tol = name in a.tol_impls
                r["tol"] = TOL if tol else None
                r["ok"] = all(all(v for k, v in r[f"step{i}"].items() if not k.endswith("_rel")
                                  and not (tol and k in ("part", "ssm_pool")))
                              and (not tol or (r[f"step{i}"]["ssm_rel"] <= TOL["ssm"]
                                               and r[f"step{i}"]["part_rel"] <= TOL["part"]))
                              for i in range(a.steps))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                r = dict(part="kout", impl=name, B=B, error=f"{type(e).__name__}: {e}"[:800], ok=False)
            ok &= r["ok"]
            rows.append(r)
    return rows, ok


def part_time(a, w, w_cpu, dev, em):
    rows = []
    cases = {}
    for B in a.B:
        S = max(17, B + 1)
        x, cp, sp, sl = case(a.ck, a.layer, B, S, seed=7000 + B)
        cases[B] = (x.to(dev), cp.to(dev, copy=True), sp.to(dev, copy=True), sl.to(dev),
                    tuple(t.contiguous().to(dev) for t in K.decode_fused_args(x, w_cpu, cp, sp, sl)),
                    tuple(t.contiguous().to(dev) for t in K.decode_fused_args(x, w_cpu, cp.clone(), sp.clone(), sl)))
    phase = [("copy", copy_region), ("nowrite", nowrite_region)] + [(n, ip_region_for(n)) for n in a.ip]
    for r in range(a.rounds):
        for B in a.B:
            x, cp, sp, sl, kargs, kargs_ip = cases[B]
            order = phase if r % 2 == 0 else phase[::-1]
            for name, fn in order:
                row = em.time("kda_decode_phase", name, "decode", B, B, 8, fn, x, w, cp, sp, sl)
                rows.append(dict(part="time", what="phase", impl=name, B=B, round=r, device_ms=row.get("device_ms"),
                                 device_p90_ms=row.get("device_p90_ms"), error=row.get("error")))
            for name in (["prod"] + a.ip if r % 2 == 0 else a.ip[::-1] + ["prod"]):
                args = kargs if name == "prod" else kargs_ip
                row = em.time("kda_decode_kernel", name, "decode", B, B, 8, kernel_region_for(name), *args)
                rows.append(dict(part="time", what="kernel", impl=name, B=B, round=r, device_ms=row.get("device_ms"),
                                 device_p90_ms=row.get("device_p90_ms"), error=row.get("error")))
    return rows


def part_auxcheck(a, dev):
    """The head's per-call aux (`_decode_aux` in the device region) vs the CPU load-time dec_aux, every KDA layer and
    tp-8 rank (A_log / dt_bias / o_norm only)."""
    from glmflash.reference.config import TextConfig

    cfg = TextConfig.from_model_dir(os.environ.get("GLM_MODEL_DIR", "/model"))
    Hl, D = 8, K.HEAD_DIM
    f = rt.compile(lambda w: K._decode_aux(w, Hl))
    bad, n, maxd, cpu_diff = [], 0, 0.0, 0
    for L in range(cfg.num_hidden_layers):
        if cfg.is_dsa(L):
            continue
        p = f"layers.{L}.self_attn."
        A, dtb = a.ck.raw(p + "A_log").float(), a.ck.raw(p + "dt_bias").float()
        onm = a.ck.raw(p + "o_norm.weight").to(torch.bfloat16)
        for r in range(8):
            w = {"A_log": A[r * Hl:(r + 1) * Hl].contiguous(), "dt_bias": dtb[r * Hl * D:(r + 1) * Hl * D].contiguous(),
                 "o_norm": onm.contiguous()}
            cpu = K._decode_aux(w, Hl)
            ref = K.decode_aux_load(w, Hl)
            got = f(to_device(w, dev)).cpu()
            n += 1
            cpu_diff += not bits_equal(got, cpu)
            if not bits_equal(got, ref):
                bad.append((L, r))
                maxd = max(maxd, float((got - ref).abs().max() / ref.abs().max()))
    return [dict(part="auxcheck", shards=n, load_vs_region_mismatched=bad, max_rel=maxd, cpu_vs_device_differ=cpu_diff,
                 ok=not bad)], not bad


def part_gcheck(a, w, dev):
    rows, ok = [], True
    ref_f = rt.compile(glue_region_for("ip_head"))
    for B in a.B:
        S = max(17, B + 1)
        x, cp, sp, sl = case(a.ck, a.layer, B, S, seed=2100 + B)
        xs = [x] + [case(a.ck, a.layer, B, S, seed=3100 + 10 * B + i)[0] for i in range(a.steps - 1)]
        untouched = sorted(set(range(S)) - set(sl.tolist()))
        ref = run_steps(ref_f, xs, w, cp, sp, sl, dev)
        for name in [n for n in a.ip if n != "ip_head"]:
            try:
                f = rt.compile(glue_region_for(name))
                got = run_steps(f, xs, w, cp, sp, sl, dev)
                rep = run_steps(f, xs, w, cp, sp, sl, dev)
                r = dict(part="gcheck", impl=name, ref="ip_head", B=B, S=S, steps=a.steps)
                for i, ((pr, cr, sr), (pg, cg, sg), (pq, cq, sq)) in enumerate(zip(ref, got, rep)):
                    r[f"step{i}"] = dict(part=bits_equal(pg, pr), conv_pool=bits_equal(cg, cr),
                                         ssm_pool=bits_equal(sg, sr),
                                         deterministic=bits_equal(pq, pg) and bits_equal(cq, cg) and bits_equal(sq, sg),
                                         untouched=bits_equal(cg[untouched], cp[untouched]) and bits_equal(
                                             sg[untouched], sp[untouched]))
                r["ok"] = all(all(r[f"step{i}"].values()) for i in range(a.steps))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                r = dict(part="gcheck", impl=name, B=B, error=f"{type(e).__name__}: {e}"[:800], ok=False)
            ok &= r["ok"]
            rows.append(r)
    # the engine's padding: live rows on 1.., the rest on scratch slot 0
    for B, live in ((8, [4, 1, 7, 2, 9]), (16, [3, 11, 5, 1, 16, 8, 2, 13, 6, 10, 9])):
        S = max(17, B + 1)
        x, cp, sp, _ = case(a.ck, a.layer, B, S, seed=5100 + B)
        sl = torch.tensor(live + [0] * (B - len(live)), dtype=torch.int32)
        nl = len(live)
        ref = run_steps(ref_f, [x, x.flip(0)], w, cp, sp, sl, dev)
        keep = [s for s in range(1, S)]
        for name in [n for n in a.ip if n != "ip_head"]:
            try:
                f = rt.compile(glue_region_for(name))
                got = run_steps(f, [x, x.flip(0)], w, cp, sp, sl, dev)
                r = dict(part="gcheck_padding", impl=name, B=B, live=live)
                r["ok"] = all(bits_equal(g[0][:nl], e[0][:nl]) and bits_equal(g[1][keep], e[1][keep])
                              and bits_equal(g[2][keep], e[2][keep]) for g, e in zip(got, ref))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                r = dict(part="gcheck_padding", impl=name, B=B, error=f"{type(e).__name__}: {e}"[:800], ok=False)
            ok &= r["ok"]
            rows.append(r)
    return rows, ok


def part_gtime(a, w, w_cpu, dev, em):
    rows = []
    for r in range(a.round0, a.round0 + a.rounds):
        for B in a.B:
            S = max(17, B + 1)
            x, cp, sp, sl = case(a.ck, a.layer, B, S, seed=7000 + B)
            xd, cpd, spd, sld = x.to(dev), cp.to(dev, copy=True), sp.to(dev, copy=True), sl.to(dev)
            kargs = tuple(t.contiguous().to(dev) for t in K.decode_fused_args(x, w_cpu, cp.clone(), sp.clone(), sl))
            arms = list(a.ip) + ["kern"]
            for name in (arms if r % 2 == 0 else arms[::-1]):
                if name == "kern":
                    row = em.time("kda_decode_kernel", "ip", "decode", B, B, 8, kernel_region_for("ip"), *kargs)
                else:
                    row = em.time("kda_decode_phase", name, "decode", B, B, 8, glue_region_for(name), xd, w, cpd, spd,
                                  sld)
                rows.append(dict(part="gtime", impl=name, B=B, round=r, device_ms=row.get("device_ms"),
                                 device_p90_ms=row.get("device_p90_ms"), error=row.get("error")))
    return rows


def part_prof(a, w, w_cpu, dev):
    """One NTFF device profile (NRT device_profile, one call after warm-up) of --prof-arm at B = --B[0], the NEFF(s)
    next to it, neuron-explorer parquet ingest under --prof-dir/<arm>_B<B> (analysed on the host)."""
    import shutil
    import subprocess

    from glmflash.neuron.bench import bench_kda as BK

    B, name = a.B[0], a.prof_arm
    S = max(17, B + 1)
    x, cp, sp, sl = case(a.ck, a.layer, B, S, seed=7000 + B)
    if name == "kern" or name.startswith("kern:"):  # plan 7: "kern:<kernel>" profiles that kernel alone
        f = rt.compile(kernel_region_for(name.partition(":")[2] or "ip"))
        args = tuple(t.contiguous().to(dev) for t in K.decode_fused_args(x, w_cpu, cp, sp, sl))
    else:
        f = rt.compile(glue_region_for(name))
        args = (x.to(dev), w, cp.to(dev, copy=True), sp.to(dev, copy=True), sl.to(dev))
    BK._hook_neffs()
    tag = name.replace(":", "_")
    out = Path(a.prof_dir) / f"{tag}_B{B}"
    out.mkdir(parents=True, exist_ok=True)
    BK._NEFFS.clear()
    for _ in range(3):
        rt.wait(f(*args))
    neffs = list(dict.fromkeys(BK._NEFFS))
    pdir = out / "session"
    pdir.mkdir(exist_ok=True)
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(pdir), ["system_profile", "device_profile"], [0], None, None)
    rt.wait(f(*args))
    runtime.stop_profiling()
    sessions = sorted(p for p in pdir.glob("*/*") if p.is_dir())
    print(f"PROFILE {name} B{B}: sessions {[str(s) for s in sessions]} neffs {neffs}", flush=True)
    for n in neffs:
        shutil.copy(n, sessions[0] / os.path.basename(n))
    r2 = subprocess.run([rt.EXPLORER, "view", "-d", str(sessions[0]), "--ingest-only", "--data-path",
                         str(out / "parquet"), "--display-name", f"{tag}_B{B}", "--force"], capture_output=True,
                        text=True, timeout=1800, cwd=tempfile.mkdtemp())
    print(f"PROFILE {name} B{B}: ingest rc {r2.returncode} {r2.stdout[-400:]} {r2.stderr[-600:]}", flush=True)
    if sum(p.stat().st_size for p in pdir.rglob("*") if p.is_file()) > 60 * 2**20:
        shutil.rmtree(pdir, ignore_errors=True)
    return 0 if r2.returncode == 0 else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="alias,check,isolation,padding,readback,time")
    ap.add_argument("--B", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--ip", nargs="+", default=["ip"])
    ap.add_argument("--layer", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=2, help="check: chained decode steps")
    ap.add_argument("--tol-impls", nargs="*", default=[], help="kout: impls judged within TOL, not bitwise")
    ap.add_argument("--out", default="logs/bench/kda_inplace.jsonl")
    ap.add_argument("--round0", type=int, default=0, help="gtime: the first round's index (its arm order)")
    ap.add_argument("--prof-arm", default="ip_head", help="prof: a GLUE arm or 'kern'")
    ap.add_argument("--prof-dir", default="logs/bench/kda_prof")
    a = ap.parse_args(argv)
    torch.set_num_threads(8)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    em = Emitter(a.out.replace(".jsonl", "_time.jsonl"))
    a.ck = Checkpoint(os.environ.get("GLM_MODEL_DIR", "/model"))
    dev = rt.device()
    w_cpu = K.shard_kda(a.ck, a.layer, 0, 8)
    w = to_device(w_cpu, dev)
    for name in ["prod"] + [n for n in a.ip if n not in GLUE]:
        kernel(name)  # build every kernel outside the regions
    parts = a.parts.split(",")
    rc = 0
    t0 = time.time()
    if "alias" in parts:
        for r in part_alias(a, w_cpu):
            emit(a.out, r)
    for nm, fn in (("check", part_check), ("isolation", part_isolation), ("padding", part_padding),
                   ("kout", part_kout)):
        if nm in parts:
            rows, ok = fn(a, w, dev)
            for r in rows:
                emit(a.out, r)
            print(f"PROBE_{nm.upper()}", "PASS" if ok else "FAIL", flush=True)
            rc |= 0 if ok else 3
    for nm, fn in (("auxcheck", lambda: part_auxcheck(a, dev)), ("gcheck", lambda: part_gcheck(a, w, dev))):
        if nm in parts:
            rows, ok = fn()
            for r in rows:
                emit(a.out, r)
            print(f"PROBE_{nm.upper()}", "PASS" if ok else "FAIL", flush=True)
            rc |= 0 if ok else 3
    if "gtime" in parts:
        for r in part_gtime(a, w, w_cpu, dev, em):
            emit(a.out, r)
    if "prof" in parts:
        rc |= part_prof(a, w, w_cpu, dev)
    if "readback" in parts:
        for r in part_readback(a, w, dev):
            emit(a.out, r)
    if "time" in parts:
        for r in part_time(a, w, w_cpu, dev, em):
            emit(a.out, r)
    print(f"PROBE_DONE rc {rc} in {time.time() - t0:.0f} s", flush=True)
    return rc


def selftest_kda(out, rank=0, world=32, tp=8, ip_kernel=None):
    """The service self-test's kda_decode_vs_torch cases (B 8 / 16: the copy region vs the compiled torch block from
    its yin, + plan 20's in-place region bitwise the copy region) on this core, with the rank's weights on device (an
    Engine stand-in: the attributes `selftest.device_cases` reads). ip_kernel (plan 7): `kda.DECODE_IP_KERNEL` for the
    in-place region. -> 0 when both cases pass."""
    if ip_kernel is not None:
        K.DECODE_IP_KERNEL = ip_kernel
    from glmflash.neuron.ops import dsa, mhc, moe
    from glmflash.reference.config import TextConfig
    from glmflash.service import selftest as ST
    from glmflash.service import settings

    class DevEngine:
        def __init__(self):
            self.cfg = TextConfig.from_model_dir(os.environ.get("GLM_MODEL_DIR", "/model"))
            ck = Checkpoint(self.cfg.model_dir)
            self.ecfg = settings.engine_config(world=world, tp=tp)
            self.tp, self.tp_rank, self.dev = tp, rank % tp, rt.device()
            L = ST.LAYER
            w = {L: {"ffn": moe.shard_ffn(ck, L, rank, world, self.cfg), "attn": dsa.shard_dsa(ck, L, rank % tp, tp),
                     "hc": mhc.shard_hc(ck, L)},
                 ST.KDA_LAYER: {"attn": K.shard_kda(ck, ST.KDA_LAYER, rank % tp, tp)}}
            self.w = to_device(w, self.dev)

    logs = []

    def log(s):
        logs.append(s)
        print(s, flush=True)

    cs = [c for c in ST.device_cases(DevEngine(), rank, world, log) if c.test == "kda_decode_vs_torch"]
    try:
        recs = ST.run(cs, log, exit=False)
        ok = len(recs) == len(cs) == 2 and all(r.get("ok", True) for r in recs)
    except ST.SelfTestExit as e:
        recs, ok = [dict(exit_code=e.code)], False
    emit(out, dict(part="selftest", ip_kernel=K.DECODE_IP_KERNEL, cases=[c.name for c in cs], records=recs, ok=ok,
                   in_place_lines=[ln for ln in logs if ln.startswith("selftest kda_decode_in_place")]))
    print("PROBE_SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return 0 if ok else 3


def plain(B=16, layer=4):
    """One plain (unprofiled) run of the copy region and the in-place region on this core (the job's last step)."""
    ck = Checkpoint(os.environ.get("GLM_MODEL_DIR", "/model"))
    dev = rt.device()
    w = to_device(K.shard_kda(ck, layer, 0, 8), dev)
    S = max(17, B + 1)
    from glmflash.service import selftest as ST

    nw = ck.get(f"layers.{layer}.input_layernorm.weight")
    x, cp, sp, sl = ST.kda_decode_vs_torch_inputs(B, 8, S, seed=1, norm_w=nw)
    for fn in (copy_region, ip_region_for("ip")):
        f = rt.compile(fn)
        cpd, spd = cp.to(dev, copy=True), sp.to(dev, copy=True)
        for _ in range(3):
            rt.wait(f(x.to(dev), w, cpd, spd, sl.to(dev)))
    print("PLAIN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

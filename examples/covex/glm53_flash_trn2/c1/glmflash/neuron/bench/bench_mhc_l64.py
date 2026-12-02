"""C1 plan 1 (mHC sub-step): the l64 decode mHC on ONE LNC2 core, parent against the new kernels / the fold, as one
command job. Everything runs on the same seeded inputs and layer weights in one process.

    python -m glmflash.neuron.bench.bench_mhc_l64 [--N 1,2,4] [--out $VIBESYS_ARTIFACTS_DIR]

  1. kernels: device ms (NRT device time per call, `runtime.device_bench` median) of each decode mHC kernel alone:
     hc_pre_norm, the boundary (hc_post_pre_norm) and hc_post, for the parent (fused20: `mhc.decode_kernels`) and the
     variants of `mhc_l64_nki` (l64: chunked fnT; l64p: + the Sinkhorn comb tile in PSUM), at N rows;
  2. block: `l64.r_block` itself on a 4-layer block (pattern D K K K, layer 4..7 mHC weights, the engine's mHC call
     sites) with stand-in attention / FFN partials (one elementwise op each: the real KDA / DSA / MoE kernels are not
     under test), one compiled region per arm: parent (MHC fused20, no fold) | fused20 + fold | l64 + fold |
     l64p + fold | l64 without fold. Per-layer mHC ~= (arm - the stand-in-only region) / 4, the stand-in-only region
     being the same block with every mHC call replaced by identity-shaped glue (reported as `standin_ms`);
  3. numerics on device: each variant's kernel outputs bitwise the parent's on the same inputs (h, streams, coef);
     every block arm's output bitwise the parent block's; 3-call determinism of the l64 + fold block;
  4. self-test hook: `selftest.l64_mhc_check` (the startup case `l64_mhc`) at N 1 / 2 / 4, attn and ffn orders;
  5. (--profile-one ARM N, its OWN process after the bench exits: j12 showed a child of the bench process cannot
     open the core the bench holds) one NTFF device profile of a block arm (system + device profile, 3 calls), the
     NEFFs copied into the session, summary-json written.
-> <out>/mhc_l64.json (+ its sha256 printed); exit 0 only if every numerics check and the self-test pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import torch

LAYERS = (4, 5, 6, 7)  # one D K K K block's mHC weights (any real layers: the mHC weights are per layer)
ARMS = (("parent", "fused20", False), ("fused20_fold", "fused20", True), ("l64_fold", "l64", True),
        ("l64p_fold", "l64p", True), ("l64_nofold", "l64", False))
EXPLORER = "/opt/aws/neuron/bin/neuron-explorer"


def _bits(a, b) -> bool:
    a, b = a.detach().cpu(), b.detach().cpu()
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    v = torch.int16 if a.element_size() == 2 else torch.int32
    return bool(torch.equal(a.contiguous().view(v), b.contiguous().view(v)))


def _dynamo_limits():
    """The arms compile the same lambda sites with other globals / shapes: allow the recompiles (no eager fallback)."""
    import torch._dynamo.config as dc

    for k in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit", "accumulated_recompile_limit"):
        if hasattr(dc, k):
            setattr(dc, k, 512)


def _standins(L):
    """Replace l64's attention / FFN partials by one elementwise op each (the mHC call sites stay the module's)."""

    def attn(streams, w, hcf):
        h, cf = hcf if hcf is not None else L._hc_pre(streams, w["hc"]["attn"], w["hc"]["in_norm"], "bf16", 1e-5)
        return h.float() * 0.25, L._comb(cf)  # C1 plan 2: as the real sites (identity unless MHC_SPLIT)

    L._kda = lambda streams, w, conv, ssm, slots, mix, eps, hcf=None: attn(streams, w, hcf)
    L._dsa = lambda streams, w, lat, ik, ig, pk, slots, start, n_valid, Cb, mix, eps, hcf=None: attn(streams, w, hcf)
    L._ffn_partial = lambda hn, w: hn.float() * 0.5
    L._gsum = lambda part, n=64: part


def _standin_only_block(streams, n_layers=4):
    """The block with every mHC kernel replaced by glue of the same shapes (the stand-ins' own cost)."""
    s = streams
    for _ in range(n_layers):
        h = s[:, 0, :]
        y = h.float() * 0.25
        yf = (y.to(torch.bfloat16)).float() * 0.5
        s = (s.float() + yf.unsqueeze(1)).to(torch.bfloat16)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", default="1,2,4")
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out", default=os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/bench/mhc_l64"))
    ap.add_argument("--profile-one", nargs=2, metavar=("ARM", "N"), help="one NTFF of a block arm (own process)")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.profile_one:
        return profile_one(a.profile_one[0], int(a.profile_one[1]), out)

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import mhc
    from glmflash.neuron.ops import mhc_l64_nki as ML
    from glmflash.neuron.ops.common import to_device
    from glmflash.reference.config import TextConfig
    from glmflash.reference.weights import Checkpoint
    from glmflash.service import selftest as S

    torch.set_num_threads(8)
    _dynamo_limits()
    for v in ("l64", "l64p"):
        ML.kernels(v)  # built outside any traced region
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    d = rt.device()
    eps = cfg.rms_norm_eps
    hc_c = {Lr: mhc.shard_hc(ck, Lr) for Lr in LAYERS}
    hc = {Lr: to_device(hc_c[Lr], d) for Lr in LAYERS}
    doc = dict(env=rt.env_summary(), layers=LAYERS, iters=a.iters, kernels={}, block={}, numerics={}, selftest={})
    ok = True

    def dev_ms(f, args):
        rt.wait(f(*args))
        db = rt.device_bench(f, *args, iters=a.iters, warm=3)
        return dict(device_ms=db["total_median_ms"], p90_ms=db["p90_ms"], n_launch=len(db["neffs"]))

    impls = {"fused20": mhc.decode_kernels("fused20")}
    for v in ("l64", "l64p"):
        impls[v] = (lambda st, w, nw, e, v=v: ML.pre_norm(st, w, nw, e, variant=v),
                    lambda yy, st, cf, w, nw, e, v=v: ML.post_pre_norm(yy, st, cf, w, nw, e, variant=v),
                    lambda yy, st, cf, v=v: ML.post(yy, st, cf, variant=v))
    w0 = hc[LAYERS[0]]
    for N in [int(x) for x in a.N.split(",")]:
        g = torch.Generator().manual_seed(1000 + N)
        s_c = (torch.randn(N, 4, cfg.hidden_size, generator=g) * 0.5).to(torch.bfloat16)
        y_c = torch.randn(N, cfg.hidden_size, generator=g) * 0.3
        s, y = s_c.to(d), y_c.to(d)
        # ---- 1. kernels alone, + 3. per-kernel numerics vs the parent
        res, outs = {}, {}
        for name, (pre, bnd, post) in impls.items():
            try:
                fp = rt.compile(lambda st, ww, nw, f=pre: f(st, ww, nw, eps))
                h, cf = fp(s, w0["attn"], w0["in_norm"])
                fb = rt.compile(lambda yy, st, cf, ww, nw, f=bnd: f(yy, st, cf, ww, nw, eps))
                bo = fb(y, s, cf, w0["ffn"], w0["post_norm"])
                fq = rt.compile(lambda yy, st, cf, f=post: f(yy, st, cf))
                po = fq(y, s, bo[2])
                outs[name] = [t.cpu() for t in (h, cf, *bo, po)]
                res[name] = dict(pre=dev_ms(fp, (s, w0["attn"], w0["in_norm"])),
                                 boundary=dev_ms(fb, (y, s, cf, w0["ffn"], w0["post_norm"])),
                                 post=dev_ms(fq, (y, s, bo[2])))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                res[name] = dict(error=f"{type(e).__name__}: {str(e)[:600]}")
                ok = False
            print(f"N {N} kernels {name}: {json.dumps(res[name])}", flush=True)
        doc["kernels"][N] = res
        nm = {}
        for v in ("l64", "l64p"):
            if v in outs and "fused20" in outs:
                nm[f"{v}_kernels_bitwise_parent"] = [_bits(x, z) for x, z in zip(outs[v], outs["fused20"])]
                ok &= all(nm[f"{v}_kernels_bitwise_parent"])
        # ---- 2. the block region per arm (+ 3. block numerics)
        ws = [{"hc": hc[Lr], "ffn": {}} for Lr in LAYERS]
        pools = [(None,) * 4] + [(None, None)] * 3
        blk, bout = {}, {}
        saved = (L.MHC, L.MHC_FOLD, L._kda, L._dsa, L._ffn_partial, L._gsum)
        try:
            _standins(L)
            for arm, impl, fold in ARMS:
                L.MHC, L.MHC_FOLD = impl, fold
                try:
                    f = rt.compile(lambda st, ws_, impl=impl, fold=fold: L.r_block("DKKK", st, ws_, pools, None, None,
                                                                                    None, 0, "bf16", eps))
                    bout[arm] = f(s, ws).cpu()
                    blk[arm] = dev_ms(f, (s, ws))
                    if arm == "l64_fold":
                        reps = [f(s, ws).cpu() for _ in range(3)]
                        nm["l64_fold_deterministic"] = all(_bits(r, bout[arm]) for r in reps)
                        ok &= nm["l64_fold_deterministic"]
                except Exception as e:  # noqa: BLE001
                    traceback.print_exc()
                    blk[arm] = dict(error=f"{type(e).__name__}: {str(e)[:600]}")
                    ok = False
                print(f"N {N} block {arm}: {json.dumps(blk[arm])}", flush=True)
        finally:
            L.MHC, L.MHC_FOLD, L._kda, L._dsa, L._ffn_partial, L._gsum = saved
        fs = rt.compile(_standin_only_block)
        blk["standin_ms"] = dev_ms(fs, (s,))
        base = blk["standin_ms"]["device_ms"]
        for arm, _, _ in ARMS:
            if "device_ms" in blk.get(arm, {}):
                blk[arm]["mhc_per_layer_us"] = round((blk[arm]["device_ms"] - base) / 4 * 1e3, 2)
        for arm in bout:
            nm[f"block_{arm}_bitwise_parent"] = _bits(bout[arm], bout["parent"]) if "parent" in bout else False
            ok &= nm[f"block_{arm}_bitwise_parent"]
        doc["block"][N] = blk
        doc["numerics"][N] = nm
        print(f"N {N} numerics: {json.dumps(nm)}", flush=True)
    # ---- 4. the self-test hook's check on device
    try:
        st = S.l64_mhc_cases_standalone(hc_c[LAYERS[0]], hc[LAYERS[0]], d, print)
        doc["selftest"] = st
        ok &= all(v <= S.TOL for v in st.values())
        print(f"selftest l64_mhc: {json.dumps(st)}", flush=True)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        doc["selftest"] = dict(error=f"{type(e).__name__}: {str(e)[:600]}")
        ok = False
    doc["ok"] = bool(ok)
    p = out / "mhc_l64.json"
    p.write_text(json.dumps(doc, indent=1, default=str))
    print(f"mhc_l64.json sha256 {hashlib.sha256(p.read_bytes()).hexdigest()} ok {ok}", flush=True)
    return 0 if ok else 1


def profile_one(arm: str, n: int, out_dir: Path) -> int:
    """One NTFF of a block arm at n rows (own process): compile + warm, 3 calls under the device profiler, the NEFFs
    copied into the session, summary-json; plain calls afterwards release the profiler's memory."""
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
    from glmflash.neuron.ops import mhc, mhc_l64_nki as ML
    from glmflash.neuron.ops.common import to_device
    from glmflash.reference.config import TextConfig
    from glmflash.reference.weights import Checkpoint

    impl, fold = {a_: (i_, f_) for a_, i_, f_ in ARMS}[arm]
    if impl != "fused20":
        ML.kernels(impl)
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    d = rt.device()
    ws = [{"hc": to_device(mhc.shard_hc(ck, Lr), d), "ffn": {}} for Lr in LAYERS]
    pools = [(None,) * 4] + [(None, None)] * 3
    g = torch.Generator().manual_seed(1000 + n)
    s = (torch.randn(n, 4, cfg.hidden_size, generator=g) * 0.5).to(torch.bfloat16).to(d)
    _standins(L)
    L.MHC, L.MHC_FOLD = impl, fold
    f = rt.compile(lambda st, ws_: L.r_block("DKKK", st, ws_, pools, None, None, None, 0, "bf16", cfg.rms_norm_eps))
    for _ in range(5):
        rt.wait(f(s, ws))
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime = torch.classes.neuron.Runtime()
    runtime.start_profiling(str(out_dir), ["system_profile", "device_profile"], [0], None, None)
    for _ in range(3):
        rt.wait(f(s, ws))
    runtime.stop_profiling()
    sessions = sorted(p for p in out_dir.glob("*/*") if p.is_dir())
    print(f"NTFF: {sorted(str(p) for p in out_dir.rglob('*.ntff'))}", flush=True)
    for nf in dict.fromkeys(neffs):
        for sdir in sessions:
            shutil.copy(nf, sdir / os.path.basename(nf))
    for _ in range(3):
        rt.wait(f(s, ws))
    for sdir in sessions[:1]:
        try:
            r = subprocess.run([EXPLORER, "view", "-d", str(sdir), "--output-format", "summary-json", "--disable-ui",
                                "--force"], capture_output=True, text=True, timeout=900, cwd=str(out_dir))
            (out_dir / "summary.json").write_text(r.stdout)
            print(f"neuron-explorer summary-json rc {r.returncode} ({len(r.stdout)} B) {r.stderr[-300:]}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"neuron-explorer failed: {e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

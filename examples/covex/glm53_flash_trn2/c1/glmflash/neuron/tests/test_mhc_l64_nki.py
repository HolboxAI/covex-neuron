"""CPU tests (no device) of the C1 plan 1 mHC sub-step: `ops/mhc_l64_nki.py` and the mHC call sites of `engine/l64.py`.

    python3 -m pytest -q glmflash/neuron/tests/test_mhc_l64_nki.py

(a) NKI simulator: hc_pre_norm21 / hc_post_pre_norm21 (variants l64: chunked fnT; l64p: + the Sinkhorn tile in PSUM)
    against round 19's fused20 kernels on the same inputs, N 1, 2, 3, 4 (synthetic weights; real layers 3 / 44 when
    the checkpoint is mounted): h, the new streams and the coefficient tensor [128, N, 24] bit for bit;
(b) l64.r_block's mHC chain with the fold (MHC_FOLD: the FFN block's hc_post inside the next layer's boundary kernel)
    for every kernel set, on a 4-layer block (D K K K) with stand-in attention / FFN partials (a fixed function of the
    block input h; the real KDA / DSA / MoE kernels are not under test here): the block output bitwise the parent's
    (fused20, unfolded), and the fold runs 2 mHC launches per layer + 1;
(c) neuronx-cc NEFF + BIRSim of both kernels of both variants (and C1 plan 2's z kernels + comb20) at N 1, 2, 4
    against fused20's kernels under BIRSim on the same inputs: every output bit for bit;
(d) C1 plan 2 (MHC_SPLIT): the z kernels (fused20 minus the Sinkhorn) + comb20 == fused20's kernels bit for bit
    (simulator, N 1-4), and r_block with the split (and the fold) == the parent block, each comb20 before its _gsum.
(e) C1 plan 3 (MHC_GATHER): the gather kernels (in-kernel AG + the deferred Sinkhorn + the sum + hc_post [+ the next
    hc_pre_norm without its Sinkhorn]) with a 1-rank gather (the simulator's default communicator) == the z kernels +
    comb20 + y path bit for bit (N 1, 2, both gather modes); with 4 simulated ranks (threads, LNC2): the sum is
    rank-independent (every rank bitwise equal), sums exactly-representable partials of ranks 0..n-1 exactly, and
    the gather kernel equals the z path on the in-kernel sum; r_block with the gather == the parent block (the 1-rank
    sum is the identity); neuronx-cc NEFFs of every gather kernel at world 64, n 32 / 64, both modes; the self-test's
    gather arm (pass, and inf on faults).
One JSON row per case in logs/mhc/l64.jsonl (or $GLM_MHC_ROWS).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from glmflash.neuron.engine import l64 as _L64  # noqa: E402
from glmflash.neuron.ops import mhc  # noqa: E402

_GATHER_DEFAULTS = (_L64.MHC_GATHER, _L64.GATHER_MODE)  # the module's defaults, before the fixture below patches them


@pytest.fixture(autouse=True)
def _gather_off(monkeypatch):
    """C1 plan 3 made MHC_GATHER the default (at R 1): the tests of the other paths run without it; the gather tests
    set it themselves. C1 plan 8 made the rs-folded projection (RSF "1") the gather kernels' default at N 1: the
    bitwise tests against the z path / the parent run RSF "0"; the rsf tests pass or patch it themselves."""
    from glmflash.neuron.ops import mhc_l64_nki as ML

    monkeypatch.setattr(_L64, "MHC_GATHER", False)
    monkeypatch.setattr(ML, "RSF", "0")
    monkeypatch.setattr(ML, "NORM", "0")
    monkeypatch.setattr(ML, "NX", False)  # plan 5 of c1-mtp: the N > 1 forms (their own tests set it)


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get("GLM_MHC_ROWS", ROOT / "logs/mhc/l64.jsonl"))
MODEL_DIR = os.environ.get("GLM_MODEL_DIR", "/model")
VARIANTS = ("l64", "l64p")


def _record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, test="test_mhc_l64_nki")
    with OUT.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def bits(a, b) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    v = torch.int16 if a.element_size() == 2 else torch.int32
    return bool(torch.equal(a.contiguous().view(v), b.contiguous().view(v)))


def wset(g):
    fn = (torch.randn(24, 16384, generator=g) * 0.02).to(torch.bfloat16)
    w = dict(fn=fn, base=torch.randn(24, generator=g) * 0.5, scale=torch.rand(3, generator=g) + 0.5)
    w.update(mhc.kernel_layout(w["fn"], w["base"], w["scale"]))
    return w


def streams_like(N: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(N, 1, 4096, generator=g)
    s = base * torch.tensor([1.0, 0.7, -0.4, 1.3]).view(1, 4, 1) + 0.1 * torch.randn(N, 4, 4096, generator=g)
    return s.to(torch.bfloat16)


def _weight_sets():
    """[(name, w_a, nw_a, w_b, nw_b)]: synthetic, plus layers 3 / 44 (attn -> ffn) when the checkpoint is mounted."""
    g = torch.Generator().manual_seed(7)
    out = [("synthetic", wset(g), (torch.rand(4096, generator=g) * 2).to(torch.bfloat16), wset(g),
            (torch.rand(4096, generator=g) * 2).to(torch.bfloat16))]
    if Path(MODEL_DIR, "config.json").exists():
        from glmflash.reference.config import TextConfig
        from glmflash.reference.weights import Checkpoint

        ck = Checkpoint(TextConfig.from_model_dir(MODEL_DIR).model_dir)
        for L in (3, 44):
            w = mhc.shard_hc(ck, L)
            out.append((f"layer{L}", w["attn"], w["in_norm"], w["ffn"], w["post_norm"]))
    return out


@pytest.fixture(scope="module")
def weight_sets():
    return _weight_sets()


@pytest.mark.parametrize("N", [1, 2, 3, 4])
def test_kernels_bitwise_fused20(weight_sets, N):
    from glmflash.neuron.ops import mhc_l64_nki as ML

    for name, wa, nwa, wb, nwb in weight_sets:
        s = streams_like(N, seed=100 + N)
        y = 0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(200 + N))  # fp32: the AG + sum
        h0, c0 = mhc.hc_pre_norm20_fused(s, wa, nwa)
        s0, hh0, cc0 = mhc.hc_post_pre_norm20_fused(y, s, c0, wb, nwb)
        for v in VARIANTS:
            h1, c1 = ML.pre_norm(s, wa, nwa, variant=v)
            s1, hh1, cc1 = ML.post_pre_norm(y, s, c0, wb, nwb, variant=v)
            ok = dict(h=bits(h0, h1), coef=bits(c0, c1), streams=bits(s0, s1), h2=bits(hh0, hh1), coef2=bits(cc0, cc1))
            _record(dict(kind="sim_vs_fused20", weights=name, N=N, variant=v, **ok))
            assert all(ok.values()), (name, v, ok)


def _fake_attn_ffn(monkeypatch, L):
    """Stand-ins for the attention / FFN partials inside r_block (deterministic functions of the block input h); the
    mHC calls (_hc_pre / _hc_boundary / _hc_post) are the module's own."""
    calls = []

    def attn(streams, w, *a, hcf=None, **k):
        h, cf = hcf if hcf is not None else L._hc_pre(streams, w["hc"]["attn"], w["hc"]["in_norm"], "bf16", 1e-5)
        y = h.float() * 0.25 + 0.01
        cf = L._comb(cf)  # as the real sites: comb20 after the attention kernel, before its AG + sum (MHC_SPLIT)
        return L._gsum(y, 32), cf

    monkeypatch.setattr(L, "_kda", lambda streams, w, conv, ssm, slots, mix, eps, tpm=None, hcf=None, kslots=None:
                        attn(streams, w, hcf=hcf))
    monkeypatch.setattr(L, "_dsa", lambda streams, w, lat, ik, ig, pk, slots, start, n_valid, Cb, mix, eps, tpm=None,
                        hcf=None: attn(streams, w, hcf=hcf))
    monkeypatch.setattr(L, "_ffn_partial", lambda hn, w: hn.float() * w["k"])
    monkeypatch.setattr(L, "_gsum", lambda part, n=64: part * 0.5)
    for name in ("_hc_pre", "_hc_boundary", "_hc_post", "_comb"):
        real = getattr(L, name)

        def rec(*a, _r=real, _n=name, **k):
            calls.append(_n)
            return _r(*a, **k)

        monkeypatch.setattr(L, name, rec)
    return calls


@pytest.mark.parametrize("N", [1, 2, 4])
def test_r_block_fold_bitwise_parent(monkeypatch, weight_sets, N):
    from glmflash.neuron.engine import l64 as L

    name, wa, nwa, wb, nwb = weight_sets[-1]
    ws = [{"hc": {"attn": wa if i % 2 == 0 else wb, "ffn": wb if i % 2 == 0 else wa, "in_norm": nwa,
                  "post_norm": nwb}, "ffn": {"k": 0.1 + 0.05 * i}} for i in range(4)]  # alternating weight sets
    pools = [(None,) * 4, (None, None), (None, None), (None, None)]
    s = streams_like(N, seed=500 + N)
    outs = {}
    for mhc_impl, fold in [("fused20", False), ("fused20", True)] + [(v, True) for v in VARIANTS] + [("l64", False)]:
        monkeypatch.setattr(L, "MHC", mhc_impl)
        monkeypatch.setattr(L, "MHC_FOLD", fold)
        with monkeypatch.context() as m:
            calls = _fake_attn_ffn(m, L)
            outs[(mhc_impl, fold)] = L.r_block("DKKK", s, ws, pools, None, None, None, 0, "bf16", 1e-5)
            n_launch = len(calls)
        n_launch -= calls.count("_comb")  # MHC off: _comb is the identity
        exp = 4 * 2 + 1 if fold else 4 * 3
        _record(dict(kind="r_block_fold", weights=name, N=N, mhc=mhc_impl, fold=fold, mhc_launches=n_launch,
                     bitwise_parent=bits(outs[(mhc_impl, fold)], outs[("fused20", False)])))
        assert n_launch == exp, (mhc_impl, fold, n_launch)
        assert bits(outs[(mhc_impl, fold)], outs[("fused20", False)]), (mhc_impl, fold)


@pytest.mark.parametrize("N", [1, 2, 3, 4])
def test_split_kernels_bitwise_fused20(weight_sets, N):
    """C1 plan 2: the z kernels (fused20 minus the Sinkhorn) + comb20 == fused20's kernels bit for bit (h, the new
    streams, the coefficient tensor), and the z kernels' pre | post columns already equal fused20's."""
    from glmflash.neuron.ops import mhc_l64_nki as ML

    for name, wa, nwa, wb, nwb in weight_sets:
        s = streams_like(N, seed=300 + N)
        y = 0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(400 + N))
        h0, c0 = mhc.hc_pre_norm20_fused(s, wa, nwa)
        s0, hh0, cc0 = mhc.hc_post_pre_norm20_fused(y, s, c0, wb, nwb)
        h1, z1 = ML.pre_norm_z(s, wa, nwa)
        c1 = ML.comb20(z1)
        s1, hh1, zz1 = ML.post_pre_norm_z(y, s, c1, wb, nwb)
        cc1 = ML.comb20(zz1)
        ok = dict(h=bits(h0, h1), coef=bits(c0, c1), streams=bits(s0, s1), h2=bits(hh0, hh1), coef2=bits(cc0, cc1),
                  prepost=bits(c0[:, :, :8], z1[:, :, :8]), raw_differs=not bits(c0, z1))
        _record(dict(kind="split_sim_vs_fused20", weights=name, N=N, **ok))
        assert all(ok.values()), (name, ok)


@pytest.mark.parametrize("N", [1, 2, 4])
def test_r_block_split_bitwise_parent(monkeypatch, weight_sets, N):
    """C1 plan 2: r_block with MHC_SPLIT (+ the fold) == the parent block bitwise; per layer 2 z kernels + 2 comb20
    (+ the block's last hc_post), every comb20 issued before its site's _gsum."""
    from glmflash.neuron.engine import l64 as L

    name, wa, nwa, wb, nwb = weight_sets[-1]
    ws = [{"hc": {"attn": wa if i % 2 == 0 else wb, "ffn": wb if i % 2 == 0 else wa, "in_norm": nwa,
                  "post_norm": nwb}, "ffn": {"k": 0.1 + 0.05 * i}} for i in range(4)]
    pools = [(None,) * 4, (None, None), (None, None), (None, None)]
    s = streams_like(N, seed=700 + N)
    outs = {}
    for split, fold in ((False, False), (False, True), (True, True), (True, False)):
        monkeypatch.setattr(L, "MHC", "fused20")
        monkeypatch.setattr(L, "MHC_FOLD", fold)
        monkeypatch.setattr(L, "MHC_SPLIT", split)
        with monkeypatch.context() as m:
            calls = _fake_attn_ffn(m, L)
            order = []
            real_gsum = L._gsum
            m.setattr(L, "_gsum", lambda part, n=64, _g=real_gsum: (order.append("gsum"), _g(part, n))[1])
            real_comb = L._comb
            m.setattr(L, "_comb", lambda cf, _c=real_comb: (order.append("comb"), _c(cf))[1])
            outs[(split, fold)] = L.r_block("DKKK", s, ws, pools, None, None, None, 0, "bf16", 1e-5)
        n_mhc = sum(c != "_comb" for c in calls)
        ok = dict(bitwise_parent=bits(outs[(split, fold)], outs[(False, False)]),
                  launches=n_mhc == (4 * 2 + 1 if fold else 4 * 3),
                  comb_before_each_gsum=order == ["comb", "gsum"] * 8)
        _record(dict(kind="r_block_split", weights=name, N=N, split=split, fold=fold, mhc_launches=n_mhc, **ok))
        assert all(ok.values()), (split, fold, ok, order)


_COMPILE = r"""
import os, sys, tempfile, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from glmflash.neuron.ops.mhc_nki import hc_pre_norm20_tkg, hc_post_pre_norm20_tkg
from glmflash.neuron.ops import mhc_l64_nki as ML
from glmflash.neuron.tests.test_mhc_l64_nki import wset, streams_like
N = int(sys.argv[2])
g = torch.Generator().manual_seed(N)
wa, wb = wset(g), wset(g)
nw = (torch.rand(4096, generator=g) * 2).to(torch.bfloat16)
s = streams_like(N, seed=N)
y = 0.3 * torch.randn(N, 4096, generator=g)
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
def birsim(func, ins):
    art = tempfile.mkdtemp(prefix=f"mhcl64_{func.__name__}_N{N}_")
    k = CompileKernel(func=func, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
    opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
    nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                                enable_cache=False)
    return [np.ascontiguousarray(np.asarray(o)) for o in _compile_bir_to_neff(nir, opts, ins).birsim_outputs]
def same(a, b):
    return all(x.tobytes() == y.tobytes() for x, y in zip(a, b))
pi = dict(streams=bf(s), fnT=bf(wa["fnT"]), cst=wa["cst128"].numpy(), nw=bf(nw))
o20 = birsim(hc_pre_norm20_tkg, pi)
c20 = torch.from_numpy(np.asarray(o20[1], dtype=np.float32).copy()).reshape(128, N, 24)
bi = dict(y=y.numpy(), streams=bf(s), coef_in=c20.numpy(), fnT=bf(wb["fnT"]), cst=wb["cst128"].numpy(), nw=bf(nw))
b20 = birsim(hc_post_pre_norm20_tkg, bi)
res = []
for v, kw in ML.VARIANTS.items():
    pre, bnd = ML.make_kernels(**kw)
    res += [v, int(same(birsim(pre, pi), o20)), int(same(birsim(bnd, bi), b20))]
# C1 plan 2: the z kernels + comb20 (BIRSim) against fused20's kernels (BIRSim): every output bit for bit
zp = birsim(ML.hc_pre_norm20z_tkg, pi)
cp = birsim(ML.comb20_tkg, dict(coefz=np.asarray(zp[1], dtype=np.float32).reshape(128, N, 24)))
zb = birsim(ML.hc_post_pre_norm20z_tkg, bi)
cb = birsim(ML.comb20_tkg, dict(coefz=np.asarray(zb[2], dtype=np.float32).reshape(128, N, 24)))
res += ["split", int(same([zp[0], cp[0]], o20)), int(same([zb[0], zb[1], cb[0]], b20))]
print("RESULT", N, *res)
"""


@pytest.mark.parametrize("N", [1, 2, 4])
def test_neff_compile_and_birsim_bitwise_fused20(N, tmp_path):
    pytest.importorskip("neuronxcc")
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _COMPILE, str(ROOT), str(N)], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=3600)
    res = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
    assert p.returncode == 0 and res, p.stdout[-3000:] + p.stderr[-3000:]
    f = res[0].split()[2:]
    rows = {f[i]: (int(f[i + 1]), int(f[i + 2])) for i in range(0, len(f), 3)}
    for v, (pre_ok, bnd_ok) in rows.items():
        _record(dict(kind="neff_birsim_vs_fused20", N=N, variant=v, pre_bitwise=bool(pre_ok),
                     boundary_bitwise=bool(bnd_ok)))
    assert all(a and b for a, b in rows.values()), rows


@pytest.mark.parametrize("split", [False, True, "gather"])
@pytest.mark.parametrize("fault", [None, "post_skipped", "coef_perturbed"])
def test_selftest_l64_mhc_cases(monkeypatch, weight_sets, fault, split):
    """The startup self-test's l64_mhc cases (selftest.l64_mhc_cases, CPU: compile = identity, the simulator) pass
    at <= TOL on the latency decode's kernels (C1 plan 2: + the split arm, MHC_SPLIT), and score inf when the kernels'
    outputs are broken."""
    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import mhc_l64_nki as ML
    from glmflash.service import selftest as S

    gather = split == "gather"
    monkeypatch.setattr(L, "MHC_SPLIT", split is True)
    monkeypatch.setattr(L, "MHC_GATHER", gather)
    monkeypatch.setattr(ML, "GATHER_WORLD", 1)  # the simulator's 1-rank communicator

    name, wa, nwa, wb, nwb = weight_sets[-1]
    w = {"attn": wa, "ffn": wb, "in_norm": nwa, "post_norm": nwb}
    if fault == "post_skipped" and gather:
        monkeypatch.setattr(ML, "gpost", lambda part, streams, coefz, n, mode="sbuf": streams.clone())
    elif fault == "coef_perturbed" and gather:  # the in-kernel Sinkhorn input off by 1e-4: streams no longer match
        real_g = ML.gpost_pre_norm_z
        monkeypatch.setattr(ML, "gpost_pre_norm_z", lambda part, s, cz, *a, **k: real_g(part, s, cz * (1 + 1e-4), *a, **k))
    elif fault == "post_skipped":
        monkeypatch.setattr(ML, "post", lambda y, streams, coef, variant="l64": streams.clone())
    elif fault == "coef_perturbed" and split:
        real_c = ML.comb20
        monkeypatch.setattr(ML, "comb20", lambda cz: real_c(cz) * (1 + 1e-4))
    elif fault == "coef_perturbed":
        real = ML.pre_norm

        def pre(*a, **k):
            h, cf = real(*a, **k)
            return h, cf * (1 + 1e-4)

        monkeypatch.setattr(ML, "pre_norm", pre)
    cases = S.l64_mhc_cases(w, print, compile_fn=lambda f: f, w_cpu=w, dev=torch.device("cpu"))
    vals = {c.name: c.fn() for c in cases if c.name.endswith(("n1_attn", "n2_ffn"))}
    _record(dict(kind="selftest_l64_mhc", weights=name, fault=fault, split=split, values=vals))
    if fault is not None and gather:  # a fault in the gather kernels shows in every case that runs them
        assert all(v > S.TOL for v in vals.values()), vals
        return
    if fault is None:
        assert all(v <= S.TOL for v in vals.values()), vals
    else:
        assert all(v > S.TOL for v in vals.values()), vals


def test_l64_defaults_and_kernel_build_outside_regions():
    """The l64 call sites default to what the bench accepted (fused20's kernels + the fold); the kernel set of a
    variant builds once (outside any traced region)."""
    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import mhc_l64_nki as ML

    if not any(k in os.environ for k in ("GLM_L64_MHC", "GLM_L64_MHC_FOLD", "GLM_L64_MHC_SPLIT", "GLM_L64_MHC_GATHER",
                                         "GLM_L64_MHC_GATHER_MODE")):
        assert (L.MHC, L.MHC_FOLD) == ("fused20", True)  # j12 / j14: fused20's kernels with the fold
        assert L.MHC_SPLIT is False  # C1 plan 2: off until its composed A/B accepts it
        assert _GATHER_DEFAULTS == (True, "ar")  # C1 plan 3: on, in-kernel all_reduce (j25), used at R 1 only
    assert ML.kernels("l64") is ML.kernels("l64") and len(ML.kernels("l64p")) == 3
    assert ML.split_kernels() == ML.split_kernels() and len(ML.split_kernels()) == 3


# ------------------------------------------------------------------------------------------- C1 plan 3: gather


def test_gather_applies_at_one_row_only(monkeypatch):
    """C1 plan 3 integration: the in-kernel sums serve R 1 (C1) only, with fused20 + the fold and no split; R > 1 (C2 /
    C4: C4 plan 2's all_reduce sums) and the CPU fake world keep `_xsum`."""
    L = _L64
    for k, v in dict(MHC_GATHER=True, MHC="fused20", MHC_FOLD=True, MHC_SPLIT=False).items():
        monkeypatch.setattr(L, k, v)
    assert L._gather(1) and not L._gather(2) and not L._gather(4)
    with monkeypatch.context() as m:
        m.setitem(L._W, "fake", True)
        assert not L._gather(1)
    for k, v in dict(MHC_FOLD=False, MHC_SPLIT=True, MHC="l64", MHC_GATHER=False).items():
        with monkeypatch.context() as m:
            m.setattr(L, k, v)
            assert not L._gather(1), k
    seen = []
    monkeypatch.setattr(L, "_xsum", lambda part, n, tpm: seen.append(n) or part * 2)
    p = torch.ones(1, L.D)
    assert L._site_sum(p, L.TP) is p and seen == []  # R 1: the raw partial for the next boundary kernel
    assert torch.equal(L._site_sum(torch.ones(2, L.D), L.TP, torch.ones(1)), torch.full((2, L.D), 2.0))
    assert seen == [L.TP]

@pytest.mark.parametrize("mode", ["sbuf", "hbm", "ar"])
@pytest.mark.parametrize("N", [1, 2])
def test_gather_kernels_world1_bitwise_z_path(monkeypatch, weight_sets, N, mode):
    """With a 1-rank gather the sum is the partial: gpost_pre_norm_z / gpost / gsum == the z kernels + comb20 + y path
    (pre_norm_z -> comb20 -> post_pre_norm_z -> comb20 -> post) bit for bit; the deferred Sinkhorn is comb20's."""
    from glmflash.neuron.ops import mhc_l64_nki as ML

    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    for name, wa, nwa, wb, nwb in weight_sets:
        s = streams_like(N, seed=900 + N)
        y = 0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(901 + N))
        y3 = 0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(902 + N))
        h0, z0 = ML.pre_norm_z(s, wa, nwa)
        s1, h1, z1 = ML.post_pre_norm_z(y, s, ML.comb20(z0), wb, nwb)
        s3 = ML.post(y3, s1, ML.comb20(z1))
        g1, gh1, gz1 = ML.gpost_pre_norm_z(y, s, z0, wb, nwb, 32, mode=mode)
        g3 = ML.gpost(y3, s1, z1, 64, mode=mode)
        ok = dict(streams=bits(s1, g1), h=bits(h1, gh1), coefz=bits(z1, gz1), post=bits(s3, g3),
                  gsum=bits(y, ML.gsum(y, 64, mode=mode)))
        _record(dict(kind="gather_world1_vs_z_path", weights=name, N=N, mode=mode, **ok))
        assert all(ok.values()), (name, ok)


@pytest.mark.parametrize("vec", ["1", "s"])
@pytest.mark.parametrize("N", [1, 2])
def test_gather_vec_vs_current(monkeypatch, weight_sets, N, vec):
    """C1 plan 7: the boundary / block-end gather kernels with the post-AR chain on VectorE vs today's kernels (vec
    "0": _collapse_g + _norm_rows_g), 1-rank gather, mode ar as l64 runs it. "s" (_collapse20 + _norm_rows_s, the
    y-independent post-mix products first): bit for bit on streams / h / coefz / the block end. "1" (+ round 17's
    _norm_rows, exact fp32 squares): streams / coefz / block end bitwise; h within ~1 bf16 ulp in a few elements
    (the simulator's GpSimd square is bf16-precision, VectorE's exact)."""
    from glmflash.neuron.ops import mhc_l64_nki as ML

    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    for name, wa, nwa, wb, nwb in weight_sets:
        s = streams_like(N, seed=970 + N)
        y = 0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(971 + N))
        y3 = 0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(972 + N))
        _, z0 = ML.pre_norm_z(s, wa, nwa)
        a = ML.gpost_pre_norm_z(y, s, z0, wb, nwb, 32, mode="ar", vec="0")
        b = ML.gpost_pre_norm_z(y, s, z0, wb, nwb, 32, mode="ar", vec=vec)
        a3 = ML.gpost(y3, a[0], a[2], 64, mode="ar", vec="0")
        b3 = ML.gpost(y3, a[0], a[2], 64, mode="ar", vec=vec)
        ok = dict(streams=bits(a[0], b[0]), coefz=bits(a[2], b[2]), post=bits(a3, b3))
        hb = bits(a[1], b[1])
        row = dict(kind="gather_vec_vs_current", weights=name, N=N, vec=vec, h_bitwise=hb, **ok)
        if not hb:
            d = (a[1].float() - b[1].float()).abs()
            row.update(h_ndiff=int((a[1] != b[1]).sum()), h_max_abs=float(d.max()),
                       h_max_ulp=float((d / a[1].float().abs().clamp_min(1e-30) * 128).max()))
        _record(row)
        assert all(ok.values()), (name, row)
        if vec == "s":
            assert hb, (name, row)
        else:
            assert hb or row["h_max_ulp"] <= 2.0, (name, row)


def test_gather_vec_names_and_default():
    """Each vec variant names itself (distinct NKI cache keys, j23); GLM_L64_MHC_VEC selects the default."""
    from glmflash.neuron.ops import mhc_l64_nki as ML

    names = {f.__qualname__ for v in ML.VEC_MODES for f in ML.make_gather_kernels(32, 64, "ar", v)[:2]}
    assert len(names) == 2 * len(ML.VEC_MODES), names
    assert ML.VEC in ML.VEC_MODES


# ----------------------------------------------------------------------- C1 plan 8: the rs-folded projection (RSF)


def _rsf_errors(s, y, z0, wb, nwb, vec, rsf):
    """The N 1 boundary kernel (1-rank gather, mode ar) with rsf against the fp32 reference (`reference.ops`) on ITS
    OWN new streams: {metric: (norm rel err, max elementwise rel err |d| / max(|ref|, 1e-2))} for the raw comb logits
    z, pre, post, the comb after the next Sinkhorn (comb20) and h; plus the outputs."""
    from glmflash.neuron.ops import mhc_l64_nki as ML
    from glmflash.reference import ops as R

    out, h, cz = ML.gpost_pre_norm_z(y, s, z0, wb, nwb, 32, mode="ar", vec=vec, rsf=rsf)
    x = out.float()  # [N, 4, D]
    N = x.shape[0]
    flat = R.unweighted_rms_norm(x.reshape(N, -1), 1e-5)
    mix = torch.nn.functional.linear(flat, wb["fn"].float())
    sc = torch.cat([wb["scale"][0].expand(4), wb["scale"][1].expand(4), wb["scale"][2].expand(16)]).float()
    z_r = mix * sc + wb["base"].float()
    pre_r, post_r, comb_r = R.hc_weights(x, wb["fn"].float(), wb["base"], wb["scale"], eps_norm=1e-5, hc_eps=1e-6,
                                         iters=20)
    h_r = R.rms_norm(R.hc_collapse(x, pre_r), nwb.float(), 1e-5)
    cf = ML.comb20(cz)[0].float()  # [N, 24]: pre | post | comb [i, j]
    c0 = cz[0].float()

    def e(a, b):
        a, b = a.double(), b.double()
        return (float((a - b).norm() / b.norm().clamp_min(1e-30)), float(((a - b).abs() / b.abs().clamp_min(1e-2)).max()))

    errs = dict(z=e(c0[:, 8:], z_r[:, 8:]), pre=e(c0[:, 0:4], pre_r), post=e(c0[:, 4:8], post_r),
                comb=e(cf[:, 8:].reshape(N, 4, 4), comb_r), h=e(h.float(), h_r.float()))
    return errs, (out, h, cz)


RSF_SEEDS = tuple(range(24))  # h's error is bf16-rounding noise: per-seed sums need enough seeds


@pytest.mark.parametrize("rsf", ["1", "b", "c", "bc"])
def test_gather_rsf_error_vs_fp32(monkeypatch, weight_sets, rsf):
    """C1 plan 8 CPU gate (NKI simulator, N 1, vec "s", 1-rank gather, synthetic + layers 3 / 44, several seeds): the
    rsf kernel's error against the fp32 reference (norm rel err summed over the seeds) is <= today's (rsf "0") on every
    output (z, pre, post, comb, h); the new streams are bitwise today's ("1" / "c": the post-mix is untouched; "b":
    bf16 x fp32 products on GpSimd); the coefficient difference to today's kernel (selftest `mhc_coef_diff`'s measure)
    is logged against the self-test's MHC_COEF_LIMIT."""
    from glmflash.neuron.ops import mhc_l64_nki as ML

    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    for name, wa, nwa, wb, nwb in weight_sets:
        tot = {}
        cdiff = 0.0
        sbits = True
        hbits = True
        for sd in RSF_SEEDS:
            s = streams_like(1, seed=1300 + sd)
            y = 0.3 * torch.randn(1, 4096, generator=torch.Generator().manual_seed(1400 + sd))
            _, z0 = ML.pre_norm_z(s, wa, nwa)
            ea, oa = _rsf_errors(s, y, z0, wb, nwb, "s", "0")
            eb, ob_ = _rsf_errors(s, y, z0, wb, nwb, "s", rsf)
            sbits &= bits(oa[0], ob_[0])
            hbits &= bits(oa[1], ob_[1])
            ca, cb = ML.comb20(oa[2])[0].double(), ML.comb20(ob_[2])[0].double()
            cdiff = max(cdiff, float(((ca - cb).abs() / ca.abs().clamp_min(1e-2)).max()))
            for k in ea:
                ta = tot.setdefault(k, [0.0, 0.0, 0.0, 0.0])
                ta[0] += ea[k][0]
                ta[1] += eb[k][0]
                ta[2] = max(ta[2], ea[k][1])
                ta[3] = max(ta[3], eb[k][1])
        row = dict(kind="gather_rsf_vs_fp32", weights=name, rsf=rsf, seeds=len(RSF_SEEDS), streams_bitwise=sbits,
                   h_bitwise=hbits, coef_diff_vs_rsf0=cdiff,
                   **{f"{k}_rel_sum_0": v[0] for k, v in tot.items()}, **{f"{k}_rel_sum_new": v[1] for k, v in tot.items()},
                   **{f"{k}_max_0": v[2] for k, v in tot.items()}, **{f"{k}_max_new": v[3] for k, v in tot.items()})
        _record(row)
        assert sbits, row
        bad = [k for k, v in tot.items() if v[1] > v[0] * (1 + 1e-9) and not (k == "h" and hbits)]
        assert not bad, (bad, row)


@pytest.mark.parametrize("fault", [None, "coef2_perturbed"])
@pytest.mark.parametrize("rsf", ["1", "bc"])
def test_selftest_l64_mhc_rsf(monkeypatch, weight_sets, rsf, fault):
    """The startup self-test's l64_mhc gather arm with the rs-folded kernels (ML.RSF): passes at <= TOL (cf2 checked
    against the fp32 coefficients of the production streams2: no farther than the round-4 kernel's + MHC_COEF_LIMIT),
    and scores inf when the boundary kernel's output coefficients are off by 1e-4 (the streams stay consistent)."""
    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import mhc_l64_nki as ML
    from glmflash.service import selftest as S

    monkeypatch.setattr(L, "MHC_SPLIT", False)
    monkeypatch.setattr(L, "MHC_GATHER", True)
    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    monkeypatch.setattr(ML, "RSF", rsf)
    name, wa, nwa, wb, nwb = weight_sets[-1]
    w = {"attn": wa, "ffn": wb, "in_norm": nwa, "post_norm": nwb}
    if fault:
        real_g = ML.gpost_pre_norm_z

        def g(*a, **k):
            s2, h2, cz2 = real_g(*a, **k)
            return s2, h2, cz2 * (1 + 1e-4)

        monkeypatch.setattr(ML, "gpost_pre_norm_z", g)
    logs = []
    cases = S.l64_mhc_cases(w, lambda m: (logs.append(m), print(m)), compile_fn=lambda f: f, w_cpu=w,
                            dev=torch.device("cpu"))
    vals = {c.name: c.fn() for c in cases}
    _record(dict(kind="selftest_l64_mhc_rsf", weights=name, rsf=rsf, fault=fault, values=vals))
    assert any(f"rsf {rsf}" in m and "coef2 vs fp32" in m for m in logs), logs
    if fault is None:
        assert all(v <= S.TOL for v in vals.values()), vals
    else:
        assert all(v > S.TOL for v in vals.values()), vals


@pytest.mark.parametrize("fault", [None, "h2_scaled"])
@pytest.mark.parametrize("norm", ["g", "gt8"])
def test_selftest_l64_mhc_norm(monkeypatch, weight_sets, norm, fault):
    """C1 plan 9: the startup self-test's l64_mhc gather arm with the Gram-form block norm (ML.NORM, rsf 1): passes
    at <= TOL (h2 is checked within MHC_NORM_H_LIMIT of the torch norm and against fp32, never bitwise), and scores
    inf when the boundary kernel's h2 is 3% off."""
    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import mhc_l64_nki as ML
    from glmflash.service import selftest as S

    monkeypatch.setattr(L, "MHC_SPLIT", False)
    monkeypatch.setattr(L, "MHC_GATHER", True)
    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    monkeypatch.setattr(ML, "RSF", "1")
    monkeypatch.setattr(ML, "NORM", norm)
    name, wa, nwa, wb, nwb = weight_sets[-1]
    w = {"attn": wa, "ffn": wb, "in_norm": nwa, "post_norm": nwb}
    if fault:
        real_g = ML.gpost_pre_norm_z

        def g(*a, **k):
            s2, h2, cz2 = real_g(*a, **k)
            return s2, (h2.float() * 1.03).to(h2.dtype), cz2

        monkeypatch.setattr(ML, "gpost_pre_norm_z", g)
    logs = []
    cases = S.l64_mhc_cases(w, lambda m: (logs.append(m), print(m)), compile_fn=lambda f: f, w_cpu=w,
                            dev=torch.device("cpu"))
    vals = {c.name: c.fn() for c in cases}
    _record(dict(kind="selftest_l64_mhc_norm", weights=name, norm=norm, fault=fault, values=vals))
    assert any(f"norm {norm}" in m for m in logs), logs
    if fault is None:
        assert all(v <= S.TOL for v in vals.values()), vals
    else:
        assert all(v > S.TOL for v in vals.values()), vals


def test_gather_rsf_n2_unchanged(monkeypatch, weight_sets):
    """rsf applies at N 1 only: at N 2 the rsf kernels are bitwise today's."""
    from glmflash.neuron.ops import mhc_l64_nki as ML

    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    name, wa, nwa, wb, nwb = weight_sets[0]
    s = streams_like(2, seed=1500)
    y = 0.3 * torch.randn(2, 4096, generator=torch.Generator().manual_seed(1501))
    _, z0 = ML.pre_norm_z(s, wa, nwa)
    a = ML.gpost_pre_norm_z(y, s, z0, wb, nwb, 32, mode="ar", vec="s", rsf="0")
    b = ML.gpost_pre_norm_z(y, s, z0, wb, nwb, 32, mode="ar", vec="s", rsf="1")
    assert all(bits(u, v) for u, v in zip(a, b))


def test_gather_rsf_names_and_default():
    from glmflash.neuron.ops import mhc_l64_nki as ML

    names = {f.__qualname__ for r in ML.RSF_MODES for f in ML.make_gather_kernels(32, 64, "ar", "s", r)[:2]}
    assert len(names) == 2 * len(ML.RSF_MODES), names
    if "GLM_L64_MHC_RSF" not in os.environ:
        import importlib.util

        src = Path(importlib.util.find_spec("glmflash.neuron.ops.mhc_l64_nki").origin).read_text()
        assert 'RSF = os.environ.get("GLM_L64_MHC_RSF", "1")' in src  # j39: default "1" (the fixture patches ML.RSF)


# ------------------------------------------------------------------ C1 plan 9: the Gram-form block norm (NORM)
NORM_SEEDS = tuple(range(24))


@pytest.mark.parametrize("norm", ["g", "gt", "g8", "gt8"])
def test_gather_norm_vs_rsf1(monkeypatch, weight_sets, norm):
    """C1 plan 9 CPU gate (NKI simulator, N 1, vec s, rsf 1 = e4b43a63's kernel, 1-rank gather, 24 seeds, synthetic +
    layers 3 / 44): the new streams bitwise; coefz bitwise for "g" (the projection is untouched) and within 1.25 x
    rsf 1's error vs fp32 otherwise (fp32 rounding only, ~1e-7); h within 1 bf16 ulp of rsf 1's in >= 99.5% of the
    elements (max 3 ulp: r differs by ~1e-4 relative, xn and hb round twice) and its norm rel error against the
    fp32 reference (seed mean) within 0.5% of rsf 1's (240-seed paired run, "g" - rsf 1: synthetic +0.005% (t
    +0.12), layer 3 -0.16% (t -1.40), layer 44 +0.05% (t +0.70): rounding-flip noise)."""
    from glmflash.neuron.ops import mhc_l64_nki as ML

    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    for name, wa, nwa, wb, nwb in weight_sets:
        tot0, tot1, coef_ok, sb, cb = {}, {}, True, True, True
        n_el = n_gt1 = 0
        max_ulp = 0.0
        for sd in NORM_SEEDS:
            s = streams_like(1, seed=1300 + sd)
            y = 0.3 * torch.randn(1, 4096, generator=torch.Generator().manual_seed(1400 + sd))
            _, z0 = ML.pre_norm_z(s, wa, nwa)
            monkeypatch.setattr(ML, "NORM", "0")
            ea, oa = _rsf_errors(s, y, z0, wb, nwb, "s", "1")
            monkeypatch.setattr(ML, "NORM", norm)
            eb, ob_ = _rsf_errors(s, y, z0, wb, nwb, "s", "1")
            sb &= bits(oa[0], ob_[0])
            cb &= bits(oa[2], ob_[2])
            d = (oa[1].float() - ob_[1].float()).abs() / bf16_ulp_t(oa[1].float())
            n_el += d.numel()
            n_gt1 += int((d > 1.0).sum())
            max_ulp = max(max_ulp, float(d.max()))
            for k in ea:
                tot0[k] = tot0.get(k, 0.0) + ea[k][0]
                tot1[k] = tot1.get(k, 0.0) + eb[k][0]
        n = len(NORM_SEEDS)
        row = dict(kind="gather_norm_vs_rsf1", weights=name, norm=norm, seeds=n, streams_bitwise=sb, coefz_bitwise=cb,
                   h_frac_gt1ulp=n_gt1 / n_el, h_max_ulp=max_ulp, **{f"{k}_rel_0": v / n for k, v in tot0.items()},
                   **{f"{k}_rel_new": v / n for k, v in tot1.items()})
        _record(row)
        assert sb, row
        assert cb or norm != "g", row
        assert all(tot1[k] <= tot0[k] * 1.25 for k in ("z", "pre", "post", "comb")), row  # fp32 rounding (~1e-7)
        assert tot1["h"] <= tot0["h"] * 1.005, row
        assert n_gt1 / n_el <= 0.005 and max_ulp <= 3.0, row


def bf16_ulp_t(x):
    """The bf16 ulp of |x| (floor 2^-133)."""
    e = torch.floor(torch.log2(x.abs().clamp_min(2.0 ** -126)))
    return torch.pow(2.0, e - 7)


def _gram_r_case(seed, cancel):
    """(|col| / |x|, r rel err vs the fp64 RMS of the fp32 col, r replicated) of `gram_norm_tkg` on 4 bf16 streams with
    random pre in (0.05, 0.95); cancel: x_3 chosen so that col = sum_j pre_j x_j ~ cancel * |x| (|col| << |x|)."""
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from glmflash.neuron.ops import mhc_l64_nki as ML

    D = 4096
    g = torch.Generator().manual_seed(seed)
    pre = torch.rand(4, generator=g) * 0.9 + 0.05
    x = torch.randn(4, D, generator=g) * torch.tensor([1.0, 0.7, 0.4, 1.3]).view(4, 1)
    if cancel is not None:
        r = torch.randn(D, generator=g) * cancel * x.norm() / D ** 0.5
        x[3] = (r - pre[0] * x[0] - pre[1] * x[1] - pre[2] * x[2]) / pre[3]
    xb = x.to(torch.bfloat16)
    cfz = torch.zeros(128, 1, 24)
    cfz[:, 0, 0:4] = pre
    nw = (torch.rand(D, generator=g) * 2).to(torch.bfloat16)
    _, rk = wrap_nki(nki.jit(ML.gram_norm_tkg))[1](xb.unsqueeze(0), cfz, nw)
    col = (pre.double().unsqueeze(1) * xb.double()).sum(0)
    rref = float(1 / torch.sqrt((col ** 2).mean() + 1e-5))
    return float(col.norm() / xb.double().norm()), abs(float(rk[0, 0]) / rref - 1), bool((rk == rk[0, 0]).all())


@pytest.mark.parametrize("cancel", [None, 1e-1, 3e-2])
def test_gram_norm_r_error(cancel):
    """C1 plan 9: r = rsqrt(pre^T G pre / D + eps) against the fp64 RMS of the fp32 collapsed row: <= 1e-6 relative on
    ordinary streams; <= 1e-4 when the streams cancel in the collapse down to |col| / |x| ~ 3e-2 (the quadratic form's
    fp32 cancellation: the error grows ~ (|x| / |col|)^2 x 2^-24; CPU probe: 1.5e-4 at |col| / |x| ~ 1e-2, 7e-4 at
    3e-3, while r from bf16(col) is itself ~1e-4 from it). mHC's streams are positive mixes (sigmoid pre, Sinkhorn
    comb, the same expanded input), so the collapse does not cancel in the model."""
    rows = [_gram_r_case(500 + sd, cancel) for sd in range(4)]
    _record(dict(kind="gram_norm_r_error", cancel=cancel, col_rel=[r[0] for r in rows], r_err=[r[1] for r in rows]))
    assert all(r[2] for r in rows), rows
    assert max(r[1] for r in rows) <= (1e-6 if cancel is None else 1e-4), rows


def test_gather_norm_n2_and_rsf0_unchanged(monkeypatch, weight_sets):
    """norm applies at N 1 with rsf 1 only: at N 2, and with rsf 0, the norm kernels are bitwise the norm 0 ones."""
    from glmflash.neuron.ops import mhc_l64_nki as ML

    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    name, wa, nwa, wb, nwb = weight_sets[0]
    for N, rsf in ((2, "1"), (1, "0")):
        s = streams_like(N, seed=1600 + N)
        y = 0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(1601 + N))
        _, z0 = ML.pre_norm_z(s, wa, nwa)
        a = ML.gpost_pre_norm_z(y, s, z0, wb, nwb, 32, mode="ar", vec="s", rsf=rsf, norm="0")
        b = ML.gpost_pre_norm_z(y, s, z0, wb, nwb, 32, mode="ar", vec="s", rsf=rsf, norm="gt8")
        assert all(bits(u, v) for u, v in zip(a, b)), (N, rsf)


def test_gather_norm_names_and_default():
    from glmflash.neuron.ops import mhc_l64_nki as ML

    names = {f.__qualname__ for m in ML.NORM_MODES for f in ML.make_gather_kernels(32, 64, "ar", "s", "1", m)[:2]}
    assert len(names) == 2 * len(ML.NORM_MODES), names
    assert ML.NORM in ML.NORM_MODES
    if "GLM_L64_MHC_NORM" not in os.environ:
        import importlib.util

        src = Path(importlib.util.find_spec("glmflash.neuron.ops.mhc_l64_nki").origin).read_text()
        assert 'NORM = os.environ.get("GLM_L64_MHC_NORM", "gt8")' in src  # j41: default "gt8" (the fixture patches it)


def _multi_rank(kern, args_per_rank, W):
    import nki
    from nki._simulator import simulate_kernel_multi_rank

    import numpy as np

    res = simulate_kernel_multi_rank(nki.jit(kern), args_per_rank, [{} for _ in range(W)], W, lnc=2)
    return [tuple(np.asarray(o) for o in r) if isinstance(r, tuple) else (np.asarray(r),) for r in res]


@pytest.mark.parametrize("mode", ["sbuf", "hbm", "ar"])
def test_gather_multi_rank_sim(monkeypatch, mode):
    """4 simulated ranks (threads, LNC2): gsum of exactly-representable partials == the exact sum of ranks 0..n-1
    (n 1, 2, 4: the right ranks in the sum), random fp32 partials -> every rank bitwise equal (rank-independent fixed
    order) and within fp32 rounding of torch's sum."""
    import numpy as np

    from glmflash.neuron.ops import mhc_l64_nki as ML

    W = 4
    ints = [np.tile((np.arange(4096) % 7 + 1).astype(np.float32) * 8 ** r, (1, 1)) for r in range(W)]  # sums exact
    rnd = [np.random.RandomState(r).randn(1, 4096).astype(np.float32) for r in range(W)]
    for n in (1, 2, 4):
        _, _, gs = ML.make_gather_kernels(n, W, mode)
        if mode == "ar":  # per-group all_reduce: ranks r and r + n hold the same partial (as the l64 TP32 halves)
            ints = [ints[r % n] for r in range(W)]
            rnd = [rnd[r % n] for r in range(W)]
        ex = _multi_rank(gs, [(p,) for p in ints], W)
        exact = all(r[0].tobytes() == np.sum(ints[:n], axis=0).astype(np.float32).tobytes() for r in ex)
        rr = _multi_rank(gs, [(p,) for p in rnd], W)
        eq = all(r[0].tobytes() == rr[0][0].tobytes() for r in rr)
        err = float(np.abs(rr[0][0] - torch.from_numpy(np.stack(rnd[:n])).sum(0).numpy()).max())
        _record(dict(kind="gather_multi_rank_sim", mode=mode, W=W, n=n, exact_subset=exact, ranks_equal=eq,
                     max_abs_vs_torch=err))
        assert exact and eq and err <= 1e-5, (n, exact, eq, err)


def test_gather_multi_rank_kernel_vs_z_path(monkeypatch, weight_sets):
    """4 simulated ranks, N 1: gpost_pre_norm20z (n 2) on per-rank partials == the z path on the in-kernel sum (gsum's
    output) bit for bit on every rank, and every rank's outputs equal."""
    import ml_dtypes
    import numpy as np

    from glmflash.neuron.ops import mhc_l64_nki as ML

    W, n, N = 4, 2, 1
    name, wa, nwa, wb, nwb = weight_sets[0]
    s = streams_like(N, seed=950)
    bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)  # noqa: E731
    parts = [(0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(960 + r))).numpy() for r in range(W)]
    _, z0 = ML.pre_norm_z(s, wa, nwa)
    kp, _, gs = ML.make_gather_kernels(n, W, "sbuf")
    outs = _multi_rank(kp, [(p, bf(s), z0.numpy(), bf(wb["fnT"]), wb["cst128"].numpy(), bf(nwb)) for p in parts], W)
    y = torch.from_numpy(_multi_rank(gs, [(p,) for p in parts], W)[0][0].copy())
    s1, h1, z1 = ML.post_pre_norm_z(y, s, ML.comb20(z0), wb, nwb)
    as_t = lambda a, ref: torch.from_numpy(np.ascontiguousarray(a).view(np.uint16 if ref.dtype == torch.bfloat16  # noqa
                                                                         else np.float32).copy()).view(ref.dtype).reshape(ref.shape)
    ok = dict(ranks_equal=all(all(a.tobytes() == b.tobytes() for a, b in zip(o, outs[0])) for o in outs),
              streams=bits(as_t(outs[0][0], s1), s1), h=bits(as_t(outs[0][1], h1), h1),
              coefz=bits(as_t(outs[0][2], z1), z1))
    _record(dict(kind="gather_multi_rank_kernel_vs_z_path", W=W, n=n, **ok))
    assert all(ok.values()), ok


def _fake_attn_ffn_gather(monkeypatch, L):
    """Stand-ins as _fake_attn_ffn, but the sites go through `_site_sum` (the MHC_GATHER call sites): with the gather
    the partial goes to the next boundary kernel; without, `_gsum` (here the identity, the 1-rank sum)."""
    calls = []

    def attn(streams, w, *a, hcf=None, **k):
        h, cf = hcf if hcf is not None else L._hc_pre(streams, w["hc"]["attn"], w["hc"]["in_norm"], "bf16", 1e-5)
        y = h.float() * 0.25 + 0.01
        return L._site_sum(y, 32), L._comb(cf)

    monkeypatch.setattr(L, "_kda", lambda streams, w, conv, ssm, slots, mix, eps, tpm=None, hcf=None, kslots=None:
                        attn(streams, w, hcf=hcf))
    monkeypatch.setattr(L, "_dsa", lambda streams, w, lat, ik, ig, pk, slots, start, n_valid, Cb, mix, eps, tpm=None,
                        hcf=None: attn(streams, w, hcf=hcf))
    monkeypatch.setattr(L, "_ffn_partial", lambda hn, w: hn.float() * w["k"])
    monkeypatch.setattr(L, "_gsum", lambda part, n=64: (calls.append("_gsum"), part)[1])
    for name in ("_hc_pre", "_hc_boundary", "_hc_post"):
        real = getattr(L, name)

        def rec(*a, _r=real, _n=name, **k):
            calls.append(_n)
            return _r(*a, **k)

        monkeypatch.setattr(L, name, rec)
    return calls


@pytest.mark.parametrize("N", [1, 2])
def test_r_block_gather_bitwise_parent(monkeypatch, weight_sets, N):
    """r_block with MHC_GATHER (1-rank gather) == the parent fold block (fused20, _gsum = the 1-rank identity) bit for
    bit; 2 mHC launches per layer + 1, no _gsum in the graph. At 2 rows the gather does not apply (R 1 only): the
    block is the parent's, call for call."""
    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import mhc_l64_nki as ML

    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    name, wa, nwa, wb, nwb = weight_sets[-1]
    ws = [{"hc": {"attn": wa if i % 2 == 0 else wb, "ffn": wb if i % 2 == 0 else wa, "in_norm": nwa,
                  "post_norm": nwb}, "ffn": {"k": 0.1 + 0.05 * i}} for i in range(4)]
    pools = [(None,) * 4, (None, None), (None, None), (None, None)]
    s = streams_like(N, seed=980 + N)
    outs, ncalls = {}, {}
    for gather in (False, True):
        monkeypatch.setattr(L, "MHC", "fused20")
        monkeypatch.setattr(L, "MHC_FOLD", True)
        monkeypatch.setattr(L, "MHC_SPLIT", False)
        monkeypatch.setattr(L, "MHC_GATHER", gather)
        with monkeypatch.context() as m:
            calls = _fake_attn_ffn_gather(m, L)
            outs[gather] = L.r_block("DKKK", s, ws, pools, None, None, None, 0, "bf16", 1e-5)
        ncalls[gather] = calls
    if N > 1:
        ok = dict(bitwise_parent=bits(outs[True], outs[False]), parent_calls=ncalls[True] == ncalls[False],
                  parent_gsums=ncalls[False].count("_gsum") == 8)
    else:
        ok = dict(bitwise_parent=bits(outs[True], outs[False]),
                  launches=sum(c != "_gsum" for c in ncalls[True]) == 4 * 2 + 1,
                  no_gsum=ncalls[True].count("_gsum") == 0, parent_gsums=ncalls[False].count("_gsum") == 8)
    _record(dict(kind="r_block_gather", weights=name, N=N, **ok))
    assert all(ok.values()), (ok, ncalls)


_COMPILE_GATHER = r"""
import os, sys, tempfile, time, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from glmflash.neuron.ops import mhc_l64_nki as ML
from glmflash.neuron.tests.test_mhc_l64_nki import wset, streams_like
N = int(sys.argv[2])
g = torch.Generator().manual_seed(N)
wa = wset(g)
nw = (torch.rand(4096, generator=g) * 2).to(torch.bfloat16)
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
s = streams_like(N, 1)
part, cz = np.zeros((N, 4096), np.float32), np.zeros((128, N, 24), np.float32)
ins = (dict(part=part, streams=bf(s), coefz_prev=cz, fnT=bf(wa["fnT"]), cst=wa["cst128"].numpy(), nw=bf(nw)),
       dict(part=part, streams=bf(s), coefz_prev=cz), dict(part=part))
vec = sys.argv[3] if len(sys.argv) > 3 else "0"
rsf = sys.argv[5] if len(sys.argv) > 5 else "0"
norm = sys.argv[6] if len(sys.argv) > 6 else "0"
spread = len(sys.argv) > 7 and sys.argv[7] == "1"
for mode in (sys.argv[4].split(",") if len(sys.argv) > 4 else ML.GATHER_MODES):
    for n in (32, 64):
        for f, i in zip(ML.make_gather_kernels(n, 64, mode, vec, rsf, norm, spread), ins):
            art = tempfile.mkdtemp()
            k = CompileKernel(func=f, lnc=2, target="trn2", artifacts_dir=art)
            opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
            nir = compile_kernel_to_nir(k, inputs=i, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                                        enable_cache=False)
            _compile_bir_to_neff(nir, opts, i)
            print("NEFF", f.__name__, os.path.getsize(os.path.join(art, "kernel.neff")), flush=True)
print("RESULT ok")
"""


@pytest.mark.parametrize("N", [1])
def test_gather_kernels_neff_world64(N, tmp_path):
    from glmflash.neuron.ops.mhc_l64_nki import GATHER_MODES as ML_MODES

    """Every gather kernel (n 32 / 64, both modes) compiles to a NEFF with its 64-rank all_gather at LNC2."""
    pytest.importorskip("neuronxcc")
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _COMPILE_GATHER, str(ROOT), str(N)], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=3600)
    names = [ln.split()[1] for ln in p.stdout.splitlines() if ln.startswith("NEFF")]
    _record(dict(kind="gather_neff_world64", N=N, neffs=names, ok=p.returncode == 0))
    assert p.returncode == 0 and "RESULT ok" in p.stdout and len(names) == 6 * len(ML_MODES), p.stdout[-3000:] + p.stderr[-3000:]


@pytest.mark.parametrize("vec", ["1", "s"])
def test_gather_vec_neff_world64(vec, tmp_path):
    """C1 plan 7: the vec gather kernels (mode ar, n 32 / 64) compile to NEFFs with their 64-rank all_reduce at LNC2."""
    pytest.importorskip("neuronxcc")
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _COMPILE_GATHER, str(ROOT), "1", vec, "ar"], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=3600)
    names = [ln.split()[1] for ln in p.stdout.splitlines() if ln.startswith("NEFF")]
    _record(dict(kind="gather_vec_neff_world64", vec=vec, neffs=names, ok=p.returncode == 0))
    assert p.returncode == 0 and "RESULT ok" in p.stdout and len(names) == 6, p.stdout[-3000:] + p.stderr[-3000:]
    assert all(nm.endswith(f"v{vec}_tkg") for nm in names if not nm.startswith("gsum")), names


@pytest.mark.parametrize("rsf", ["1", "bc"])
def test_gather_rsf_neff_world64(rsf, tmp_path):
    """C1 plan 8: the rs-folded gather kernels (vec s, mode ar, n 32 / 64, N 1) compile to NEFFs at LNC2."""
    pytest.importorskip("neuronxcc")
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _COMPILE_GATHER, str(ROOT), "1", "s", "ar", rsf], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=3600)
    names = [ln.split()[1] for ln in p.stdout.splitlines() if ln.startswith("NEFF")]
    _record(dict(kind="gather_rsf_neff_world64", rsf=rsf, neffs=names, ok=p.returncode == 0))
    assert p.returncode == 0 and "RESULT ok" in p.stdout and len(names) == 6, p.stdout[-3000:] + p.stderr[-3000:]
    assert all(nm.endswith(f"vsr{rsf}_tkg") for nm in names if not nm.startswith("gsum")), names


@pytest.mark.parametrize("norm", ["g", "gt8"])
def test_gather_norm_neff_world64(norm, tmp_path):
    """C1 plan 9: the Gram-form block-norm gather kernels (vec s, rsf 1, mode ar, n 32 / 64, N 1) compile to NEFFs."""
    pytest.importorskip("neuronxcc")
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _COMPILE_GATHER, str(ROOT), "1", "s", "ar", "1", norm], env=env,
                       cwd=tmp_path, capture_output=True, text=True, timeout=3600)
    names = [ln.split()[1] for ln in p.stdout.splitlines() if ln.startswith("NEFF")]
    _record(dict(kind="gather_norm_neff_world64", norm=norm, neffs=names, ok=p.returncode == 0))
    assert p.returncode == 0 and "RESULT ok" in p.stdout and len(names) == 6, p.stdout[-3000:] + p.stderr[-3000:]
    assert all(nm.endswith(f"vsr1n{norm}_tkg") for nm in names), names


@pytest.mark.parametrize("N", [2, 3, 4])
def test_gather_spread_bitwise(monkeypatch, weight_sets, N):
    """Plan 4 of glm-8k1k-c1-mtp: the spread Sinkhorn (`_sinkhorn20_spread`: rows on partition groups, exact selection
    broadcast) gives the gather kernels' outputs bit for bit the replicated `_sinkhorn20`'s (1-rank gather, the l64
    defaults vec s / rsf 1 / norm gt8, mode ar); N 1 ignores it."""
    from glmflash.neuron.ops import mhc_l64_nki as ML

    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    for name, wa, nwa, wb, nwb in weight_sets:
        s = streams_like(N, seed=2100 + N)
        y = 0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(2101 + N))
        y3 = 0.3 * torch.randn(N, 4096, generator=torch.Generator().manual_seed(2102 + N))
        _, z0 = ML.pre_norm_z(s, wa, nwa)
        a = ML.gpost_pre_norm_z(y, s, z0, wb, nwb, 32, mode="ar", spread=False)
        b = ML.gpost_pre_norm_z(y, s, z0, wb, nwb, 32, mode="ar", spread=True)
        a3 = ML.gpost(y3, a[0], a[2], 64, mode="ar", spread=False)
        b3 = ML.gpost(y3, a[0], a[2], 64, mode="ar", spread=True)
        ok = dict(streams=bits(a[0], b[0]), h=bits(a[1], b[1]), coefz=bits(a[2], b[2]), post=bits(a3, b3))
        _record(dict(kind="gather_spread_bitwise", weights=name, N=N, **ok))
        assert all(ok.values()), (name, N, ok)


def test_gather_spread_names():
    """The spread kernels name themselves ("sp": distinct NKI cache keys); N 1 calls never select them."""
    from glmflash.neuron.ops import mhc_l64_nki as ML

    names = [f.__name__ for f in ML.make_gather_kernels(32, 64, "ar", "s", "1", "gt8", True)]
    assert all(nm.endswith("sp_tkg") for nm in names), names
    one = torch.zeros(1, 4, 8)
    assert not ML._spread_of(one, True) and ML._spread_of(torch.zeros(4, 4, 8), True)


def test_gather_spread_neff_world64(tmp_path):
    """Plan 4 (c1-mtp): the spread gather kernels (vec s, rsf 1, norm gt8, mode ar, n 32 / 64) compile to NEFFs with
    their 64-rank all_reduce at LNC2 for the verify's N 4."""
    pytest.importorskip("neuronxcc")
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _COMPILE_GATHER, str(ROOT), "4", "s", "ar", "1", "gt8", "1"], env=env,
                       cwd=tmp_path, capture_output=True, text=True, timeout=3600)
    names = [ln.split()[1] for ln in p.stdout.splitlines() if ln.startswith("NEFF")]
    _record(dict(kind="gather_spread_neff_world64", neffs=names, ok=p.returncode == 0))
    assert p.returncode == 0 and "RESULT ok" in p.stdout and len(names) == 6, p.stdout[-3000:] + p.stderr[-3000:]


def test_collective_detection_flags_gather_kernels():
    """j19: a region whose only collective sits inside a wrap_nki kernel must be lowered / loaded with collective
    context; install_collective_detection makes lite's detector report the gather kernels (and only them)."""
    import torch.fx as fx

    from libtorch_neuronx_lite._compiler.neuron_dynamo_backend import backend as B
    from libtorch_neuronx_lite.nki import nki_hop as H

    from glmflash.neuron.ops import mhc_l64_nki as ML

    ML.install_collective_detection()
    ML.install_collective_detection()  # idempotent
    assert getattr(B._has_collectives_in_graph, "_glm_cc", False)

    def gm_with(func):
        idx = H.kernel_registry.add(func, ["part"])
        g = fx.Graph()
        x = g.placeholder("x")
        n = g.call_function(H.nki_kernel_wrapper, (), dict(kernel_idx=idx, args=[x]))
        g.output(n)
        return fx.GraphModule(torch.nn.Module(), g)

    _, _, gs = ML.make_gather_kernels(64, 64, "sbuf")
    ok = dict(gather=B._has_collectives_in_graph(gm_with(gs)),
              plain=not B._has_collectives_in_graph(gm_with(ML.comb20_tkg)))
    _record(dict(kind="collective_detection", **ok))
    assert all(ok.values()), ok


_TREE = r"""
import os, sys, tempfile, numpy as np
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
import nki.isa as nisa, nki.language as nl
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from glmflash.neuron.ops.mhc_l64_nki import _tree_sum
W, N, Q = 64, 1, 32
ok = []
for n in (1, 32, 64):
    def k(g):
        t = nl.ndarray((128, W * N * Q), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=t, src=g)
        ys = nl.ndarray((128, N, Q), dtype=nl.float32, buffer=nl.sbuf)
        _tree_sum(t, n, N * Q, ys)
        y = nl.ndarray((128, N * Q), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=y, src=ys.reshape((128, N * Q)))
        return y
    k.__name__ = f"tree{n}"
    g = np.random.RandomState(n).randn(128, W * N * Q).astype(np.float32)
    art = tempfile.mkdtemp()
    ck = CompileKernel(func=k, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
    opts = replace(ck._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
    nir = compile_kernel_to_nir(ck, inputs=dict(g=g), compile_opts=opts, frontend=ck._frontend_cls(enable_backend_opt=False),
                                enable_cache=False)
    out = np.asarray(_compile_bir_to_neff(nir, opts, dict(g=g)).birsim_outputs[0]).reshape(128, Q)
    blk = g.reshape(128, W, Q)[:, :n]
    while blk.shape[1] > 1:
        h = blk.shape[1] // 2
        blk = blk[:, :h] + blk[:, h:2 * h]
    ok.append(out.tobytes() == blk[:, 0].tobytes())
print("RESULT", *map(int, ok))
"""


def test_tree_sum_birsim(tmp_path):
    """j22: the gather kernels sum the rank blocks with `_tree_sum` (contiguous-slice adds), not a tensor_reduce over a
    permuted rank axis (block 0 alone on device). NEFF + BIRSim at LNC2, n 1 / 32 / 64: bitwise the same pairwise tree
    in numpy."""
    pytest.importorskip("neuronxcc")
    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    p = subprocess.run([sys.executable, "-c", _TREE, str(ROOT)], env=env, cwd=tmp_path, capture_output=True, text=True,
                       timeout=1800)
    res = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
    _record(dict(kind="tree_sum_birsim", result=res))
    assert p.returncode == 0 and res == ["RESULT 1 1 1"], p.stdout[-2000:] + p.stderr[-2000:]


def test_factory_variants_have_distinct_nki_cache_keys():
    """j23: lite's NKI compile-cache key covers the entry's __qualname__ and source, not its closure; every factory
    variant (gather n / mode, ag_sink arms, l64 / l64p) must name itself (`_name`: __qualname__ too) or it silently
    reuses the first variant compiled (j19 / j21 / j23: every gsum ran the n 1 kernel)."""
    import torch as T

    from libtorch_neuronx_lite.nki.nki_cache import create_nki_cache_key

    from glmflash.neuron.ops import mhc_l64_nki as ML

    part = T.zeros(1, 4096)
    keys = {}
    for mode in ML.GATHER_MODES:
        for n in (1, 32, 64):
            gs = ML.make_gather_kernels(n, 64, mode)[2]
            keys[gs.__qualname__] = create_nki_cache_key(gs, {"part": part}, (2,), frontend_name="TracerFrontend")
    for g_ in (0, 1):
        for s_ in (0, 1):
            k = ML.make_ag_sink_kernel(64, "sbuf", bool(g_), bool(s_))
            keys[k.__qualname__] = create_nki_cache_key(k, {"part": part, "coefz": T.zeros(128, 1, 24)}, (2,),
                                                        frontend_name="TracerFrontend")
    st = T.zeros(1, 4, 4096, dtype=T.bfloat16)
    for v, kw in ML.VARIANTS.items():
        k = ML.make_kernels(**kw)[0]
        keys[k.__qualname__] = create_nki_cache_key(k, {"streams": st, "fnT": T.zeros(128, 3072, dtype=T.bfloat16),
                                                        "cst": T.zeros(128, 48), "nw": T.zeros(4096, dtype=T.bfloat16)},
                                                    (2,), frontend_name="TracerFrontend")
    _record(dict(kind="factory_cache_keys", n=len(keys), distinct=len(set(keys.values()))))
    assert len(keys) == 3 * len(ML.GATHER_MODES) + 4 + len(ML.VARIANTS) and len(set(keys.values())) == len(keys), keys


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))


@pytest.mark.parametrize("nx", [False, True])
@pytest.mark.parametrize("fault", [None, "spread_coef_perturbed"])
def test_selftest_l64_mhc_spread(monkeypatch, weight_sets, fault, nx):
    """Plan 5 of glm-8k1k-c1-mtp: the startup self-test l64_mhc_spread (the gather boundary kernels at the verify's
    N 4 with the spread Sinkhorn vs the replicated one, bitwise) passes at <= TOL in the simulator, and scores inf when
    the spread kernels' Sinkhorn input is off by 1e-6 relative (only the spread arm)."""
    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import mhc_l64_nki as ML
    from glmflash.service import selftest as S

    monkeypatch.setattr(L, "MHC_SPLIT", False)
    monkeypatch.setattr(L, "MHC_GATHER", True)
    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    monkeypatch.setattr(ML, "RSF", "1")
    monkeypatch.setattr(ML, "NORM", "gt8")
    monkeypatch.setattr(ML, "NX", nx)
    name, wa, nwa, wb, nwb = weight_sets[-1]
    w = {"attn": wa, "ffn": wb, "in_norm": nwa, "post_norm": nwb}
    if fault:
        real_g, real_p = ML.gpost_pre_norm_z, ML.gpost

        def g(part, s, cz, *a, spread=None, **k):
            return real_g(part, s, cz * (1 + 1e-6) if spread else cz, *a, spread=spread, **k)

        def gp(part, s, cz, *a, spread=None, **k):
            return real_p(part, s, cz * (1 + 1e-6) if spread else cz, *a, spread=spread, **k)

        monkeypatch.setattr(ML, "gpost_pre_norm_z", g)
        monkeypatch.setattr(ML, "gpost", gp)
    logs = []
    cases = S.l64_mhc_spread_cases(w, lambda m: (logs.append(m), print(m)), 4, compile_fn=lambda f: f, w_cpu=w,
                                   dev=torch.device("cpu"))
    vals = {c.name: c.fn() for c in cases}
    _record(dict(kind="selftest_l64_mhc_spread", weights=name, fault=fault, nx=nx, values=vals))
    assert len(vals) == 2 and any("l64_mhc_spread N 4" in m for m in logs), logs
    if fault is None:
        assert all(v <= S.TOL for v in vals.values()), vals
    else:
        assert all(v == float("inf") for v in vals.values()), vals


@pytest.mark.parametrize("fault", [None, "coef2_perturbed", "h2_scaled"])
def test_selftest_l64_mhc_nx(monkeypatch, weight_sets, fault):
    """Plan 5 of glm-8k1k-c1-mtp (NX): the startup self-test's l64_mhc gather arm at N 2 / 3 / 4 with the N > 1 forms
    (rs-folded projection, block 16 two-stage diagonal, Gram-form block norm; rsf 1 / norm gt8 / spread) passes at
    <= TOL on every weight set (cf2 against the fp32 coefficients of the production streams2: plan 8's check; h within
    MHC_NORM_H_LIMIT of the torch norm; streams bitwise the round-4 hc_post), and scores inf when the boundary
    kernel's coefficients are off by 1e-4 or its h2 by 3%."""
    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import mhc_l64_nki as ML
    from glmflash.service import selftest as S

    monkeypatch.setattr(L, "MHC_SPLIT", False)
    monkeypatch.setattr(L, "MHC_GATHER", True)
    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    monkeypatch.setattr(ML, "RSF", "1")
    monkeypatch.setattr(ML, "NORM", "gt8")
    monkeypatch.setattr(ML, "NX", True)
    if fault:
        real_g = ML.gpost_pre_norm_z

        def g(*a, **k):
            s2, h2, cz2 = real_g(*a, **k)
            if fault == "h2_scaled":
                return s2, (h2.float() * 1.03).to(h2.dtype), cz2
            return s2, h2, cz2 * (1 + 1e-4)

        monkeypatch.setattr(ML, "gpost_pre_norm_z", g)
    for name, wa, nwa, wb, nwb in weight_sets if fault is None else weight_sets[-1:]:
        w = {"attn": wa, "ffn": wb, "in_norm": nwa, "post_norm": nwb}
        logs = []
        cases = S.l64_mhc_cases(w, lambda m: (logs.append(m), print(m)), compile_fn=lambda f: f, w_cpu=w,
                                dev=torch.device("cpu"), rows=(2, 3, 4))
        vals = {c.name: c.fn() for c in cases}
        _record(dict(kind="selftest_l64_mhc_nx", weights=name, fault=fault, values=vals,
                     logs=[m for m in logs if "coef2 vs fp32" in m]))
        assert len(vals) == 6, vals
        if fault is None:
            assert all(v <= S.TOL for v in vals.values()), (name, vals)
        else:
            assert all(v > S.TOL for v in vals.values()), (name, vals)


@pytest.mark.parametrize("N", [2, 4])
def test_nx_streams_bitwise_and_closer_to_fp32(weight_sets, N, monkeypatch):
    """Plan 5 (NX): the N > 1 boundary kernel (1-rank gather) with the N > 1 forms vs without (plan 4's kernel): the
    new streams bitwise; h and the coefficients no farther from the fp32 reference (computed on the kernel's own
    input) than the NX-off kernel's, up to bf16 rounding noise (h: rel <= 1.05 x off + 1e-4; coefficients: cf2 vs
    fp32 <= off's)."""
    from glmflash.neuron.ops import mhc_l64_nki as ML
    from glmflash.reference import ops as R

    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    for name, wa, nwa, wb, nwb in weight_sets:
        s = streams_like(N, 300 + N)
        g = torch.Generator().manual_seed(N)
        part = 0.3 * torch.randn(N, 4096, generator=g)
        cz = (torch.randn(1, N, 24, generator=g) * 0.5).expand(128, N, 24).contiguous()
        outs = {}
        for nx in (False, True):
            outs[nx] = ML.gpost_pre_norm_z(part, s, cz, wb, nwb, 1, mode="ar", rsf="1", norm="gt8", spread=True,
                                           nx=nx)
        assert bits(outs[False][0], outs[True][0]), name
        s2 = outs[True][0].float()
        kw = dict(eps_norm=1e-5, hc_eps=1e-6, iters=20)
        pre, post, comb = R.hc_weights(s2, wb["fn"].float(), wb["base"], wb["scale"], **kw)
        h_r = R.rms_norm(R.hc_collapse(s2, pre), nwb.float(), 1e-5)
        err = {}
        for nx, (s2x, hx, czx) in outs.items():
            c0 = czx[0].float()
            err[nx] = dict(h=float((hx.float() - h_r).norm() / h_r.norm()),
                           pre=float((c0[:, 0:4] - pre).norm() / pre.norm()),
                           post=float((c0[:, 4:8] - post).norm() / post.norm()))
        _record(dict(kind="nx_vs_fp32", N=N, weights=name, off=err[False], nx=err[True]))
        assert err[True]["h"] <= 1.05 * err[False]["h"] + 1e-4, (name, err)
        assert err[True]["pre"] <= err[False]["pre"] and err[True]["post"] <= err[False]["post"], (name, err)

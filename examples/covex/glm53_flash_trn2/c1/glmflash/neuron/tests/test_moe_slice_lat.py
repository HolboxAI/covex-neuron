"""CPU tests (NKI simulator, no device) of C1 plan 10's latency variants of the fused R-1 router + packed k-64 slice
kernel (`moe_slice_nki._make_route_lat`, GLM_L64_MOE_LAT): every variant's output parts are BITWISE today's kernel's
(`moe_route_slice64_tkg`) on random rows and on routing edge cases (ties across the 8th / 9th choice, all-equal
choices, experts 0 and 287 selected). Synthetic FP8 slices with per-block scales (5 distinct slices tiled over the 288
experts + the shared / pad rows), a random bf16 router.

    python3 -m pytest -q glmflash/neuron/tests/test_moe_slice_lat.py     (from a temp working directory)
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from glmflash.neuron.ops import moe_slice as MS  # noqa: E402
from glmflash.neuron.ops.common import Fp8W  # noqa: E402

H, I, E = 4096, 2048, 288
MODES = ("e", "s", "eh", "shp", "ehpa", "shpa", "ehqa", "shqa", "1", "shab", "shac", "shb", "ehab", "shabg", "shabo", "shabgo")


def expert(g):
    def w(o, i):
        return Fp8W((torch.randn(o, i, generator=g) * 0.4).to(torch.float8_e4m3fn),
                    torch.rand(o // 128, i // 128, generator=g) * 0.02 + 0.005)
    return w(I, H), w(I, H), w(H, I)


@pytest.fixture(scope="module")
def table():
    g = torch.Generator().manual_seed(1)
    rows = [MS.slice64_layout(*expert(g), 5) for _ in range(6)]
    tab = [rows[e % 5] for e in range(E)] + [rows[5], rows[5]]
    gate = (torch.randn(E, H, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(E, generator=g) * 0.01
    return MS.stack64(tab), gate, bias


def x_row(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, H, generator=g).to(torch.bfloat16)


def bits(a, b):
    return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def edge_cases(gate, bias):
    """(name, gate, bias): ties at the 8th / 9th place (experts 3..12 share one router row and bias), all-equal choices
    (zero router, zero bias: experts 0..7 by the lower-id rule), expert 287 forced in (and expert 0)."""
    g1, b1 = gate.clone(), bias.clone()
    g1[3:13] = g1[3]
    b1[3:13] = 2.0  # 10 tied leaders: the 8 lowest ids win
    g2, b2 = torch.zeros_like(gate), torch.zeros_like(bias)
    g3, b3 = gate.clone(), bias.clone()
    b3[287], b3[0] = 3.0, 2.9
    return [("tie8_9", g1, b1), ("all_equal", g2, b2), ("ids_0_287", g3, b3)]


@pytest.mark.skipif(MS._ROUTE64_K is None, reason="needs nki")
@pytest.mark.parametrize("mode", MODES)
def test_lat_bitwise_today(table, mode):
    tab, gate, bias = table
    cases = [(f"x{s}", gate, bias, x_row(s)) for s in (11, 12, 13)]
    cases += [(n, g, b, x_row(7)) for n, g, b in edge_cases(gate, bias)]
    for name, g, b, x in cases:
        gkp = MS.gate_kp(g)
        ref = MS.route_parts(x, gkp, b, tab, "0")
        out = MS.route_parts(x, gkp, b, tab, mode)
        assert bits(out, ref), (mode, name, float((out - ref).abs().max()))


@pytest.mark.skipif(MS._ROUTE64_K is None, reason="needs nki")
def test_today_matches_reference_routing(table):
    """Sanity of the fixture: today's fused kernel equals the torch router + packed kernel within bf16-rounding noise (the edge
    cases select the expected experts)."""
    tab, gate, bias = table
    for name, g, b in edge_cases(gate, bias):
        x = x_row(7)
        sc = torch.sigmoid(MS.router_logits(x, g, "bf16out"))
        ids = torch.sort(sc + b.float(), dim=-1, descending=True, stable=True).indices[:, :8]  # ties: lower id
        wts = sc.gather(1, ids)
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * 2.5
        if name == "tie8_9":
            assert sorted(ids[0].tolist()) == list(range(3, 11)), ids
        if name == "all_equal":
            assert sorted(ids[0].tolist()) == list(range(8)), ids
        if name == "ids_0_287":
            assert {0, 287} <= set(ids[0].tolist()), ids
        it, af = MS.pair_items(wts, ids, E, E + 1)
        ref = MS.slice64_partial(x, tab, it, af)
        y = MS.route_slice64_partial(x, MS.gate_kp(g), b, tab, "0")
        assert float((y - ref).norm() / ref.norm()) < 2e-3, name  # logit sum order -> rare bf16 flips of h


@pytest.mark.skipif(MS._ROUTE64_K is None, reason="needs nki")
@pytest.mark.parametrize("fault", [False, True])
def test_selftest_l64_moe_lat_cases(table, monkeypatch, fault):
    """The startup self-test's bitwise arm (selftest.l64_moe_lat_cases; CPU: compile = identity, the simulator): 0 on
    every case for the default variant, inf when the variant's output is off by one ulp."""
    from glmflash.service import selftest as S

    tab, gate, bias = table
    w = {"gkp": MS.gate_kp(gate), "bias": bias.float(), "tab": tab}
    if fault:
        real = MS.route_parts

        def bad(x, g, b, t, lat=None):
            out = real(x, g, b, t, lat)
            if lat != "0":
                out = out.clone()
                out.view(-1)[5] = torch.nextafter(out.view(-1)[5], torch.tensor(1e30))
            return out
        monkeypatch.setattr(MS, "route_parts", bad)
    cases = S.l64_moe_lat_cases(w, "cpu", "1", None, lambda *a: None, rt_compile=lambda f: f)
    vals = [c.fn() for c in cases[:2]]
    assert vals == ([float("inf")] * 2 if fault else [0.0, 0.0]), vals


_COMPILE = r"""
import os, sys, tempfile, time, numpy as np, ml_dtypes, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from nki.framework.compiled import CompileKernel, compile_kernel_to_nir
from nki.compiler.driver import _compile_bir_to_neff
from glmflash.neuron.ops import moe_slice as MS, moe_slice_nki as MN
from glmflash.neuron.tests import test_moe_slice_lat as T
g = torch.Generator().manual_seed(1)
rows = [MS.slice64_layout(*T.expert(g), 5) for _ in range(6)]
tab = MS.stack64([rows[e % 5] for e in range(T.E)] + [rows[5], rows[5]])
gate = (torch.randn(T.E, T.H, generator=g) * 0.02).to(torch.bfloat16)
bias = torch.randn(T.E, generator=g) * 0.01
bf = lambda t: t.contiguous().view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
def birsim(func, ins):
    art = tempfile.mkdtemp(prefix=f"lat_{func.__name__}_")
    k = CompileKernel(func=func, lnc=2, target="trn2", artifacts_dir=art, _enable_simulation=True)
    opts = replace(k._compile_opts(), artifacts_dir=art, output_path=os.path.join(art, "kernel.neff"))
    t0 = time.time()
    nir = compile_kernel_to_nir(k, inputs=ins, compile_opts=opts, frontend=k._frontend_cls(enable_backend_opt=False),
                                enable_cache=False)
    out = [np.ascontiguousarray(np.asarray(o)) for o in _compile_bir_to_neff(nir, opts, ins).birsim_outputs]
    print("BIRSIM", func.__name__, round(time.time() - t0, 1), "s", flush=True)
    return out
cases = [("x11", gate, bias)] + [(n, gg, bb) for n, gg, bb in T.edge_cases(gate, bias)[:1]]
res = []
for name, gg, bb in cases:
    ins = dict(x=bf(T.x_row(11)), gate_kp=bf(MS.gate_kp(gg)), bias=bb.float().reshape(1, -1).numpy(),
               tab=tab.numpy())
    ref = birsim(MN.moe_route_slice64_tkg, ins)
    for m in sys.argv[2].split(","):
        out = birsim(MN._make_route_lat(m), ins)
        res += [f"{name}:{m}", int(all(a.tobytes() == b.tobytes() for a, b in zip(out, ref)))]
print("RESULT", *res)
"""


@pytest.mark.parametrize("modes", ["shpa,ehpa,ehqa", "shab,shac", "shabg,shabo,shabgo"])
def test_neff_compile_and_birsim_bitwise_today(modes, tmp_path):
    """neuronx-cc NEFF + BIRSim (NOTES.md: the simulator misses PSUM / engine rules) of today's kernel and the variants
    on a random row and the 8th / 9th tie case: every output bit for bit."""
    pytest.importorskip("neuronxcc")
    import subprocess
    import sys
    from pathlib import Path

    env = dict(os.environ, NKI_DISABLE_COMPILE_CACHE="1", NEURON_PLATFORM_TARGET_OVERRIDE="trn2",
               NEURON_LOGICAL_NC_CONFIG="2", TMPDIR=str(tmp_path))
    env.pop("NKI_SIMULATOR", None)
    root = Path(__file__).resolve().parents[3]
    p = subprocess.run([sys.executable, "-c", _COMPILE, str(root), modes], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=7200)
    res = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
    assert p.returncode == 0 and res, p.stdout[-3000:] + p.stderr[-3000:]
    f = res[0].split()[1:]
    rows = {f[i]: int(f[i + 1]) for i in range(0, len(f), 2)}
    assert all(rows.values()), rows

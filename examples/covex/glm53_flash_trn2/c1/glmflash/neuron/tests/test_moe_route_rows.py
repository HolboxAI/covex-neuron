"""CPU tests (NKI simulator, no device) of plan 4's (glm-8k1k-c1-mtp) fused router + packed k-64 slice kernel for
R > 1 rows (`moe_slice_nki._make_route_rows`, `moe_slice.route_rows_parts`): every row's output parts are BITWISE the
R-1 latency kernel's (`route_parts(x[r:r+1])`, GLM_L64_MOE_LAT's default) on random rows and on the routing edge cases,
for R 2 / 4 and the batch sizes 4 / 8 / 16, and a row's parts do not depend on its mates or its position.

    python3 -m pytest -q glmflash/neuron/tests/test_moe_route_rows.py     (from a temp working directory)
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from glmflash.neuron.ops import moe_slice as MS  # noqa: E402
from glmflash.neuron.tests.test_moe_slice_lat import E, H, bits, edge_cases, expert, x_row  # noqa: E402,F401


@pytest.fixture(scope="module")
def table():
    g = torch.Generator().manual_seed(1)
    rows = [MS.slice64_layout(*expert(g), 5) for _ in range(6)]
    tab = [rows[e % 5] for e in range(E)] + [rows[5], rows[5]]
    gate = (torch.randn(E, H, generator=g) * 0.02).to(torch.bfloat16)
    bias = torch.randn(E, generator=g) * 0.01
    return MS.stack64(tab), gate, bias


def rows_of(parts, R):
    """[2, 128, 32 R] -> R parts [2, 128, 32] (column (m, c, r) -> row r's (m, c))."""
    return [parts.view(2, 128, 32, R)[..., r].contiguous() for r in range(R)]


@pytest.mark.skipif(MS._ROUTE64_K is None, reason="needs nki")
@pytest.mark.parametrize("R,gb", [(2, 4), (2, 8), (4, 8), (4, 16), (4, 4)])
def test_rows_bitwise_one_row_kernel(table, R, gb):
    tab, gate, bias = table
    cases = [("rand", gate, bias, torch.cat([x_row(20 + r) for r in range(R)]))]
    for n, g, b in edge_cases(gate, bias):
        cases.append((n, g, b, torch.cat([x_row(7)] + [x_row(30 + r) for r in range(R - 1)])))
    for name, g, b, x in cases:
        gkp = MS.gate_kp(g)
        out = rows_of(MS.route_rows_parts(x, gkp, b, tab, gb), R)
        for r in range(R):
            ref = MS.route_parts(x[r:r + 1], gkp, b, tab)
            assert bits(out[r], ref), (name, R, gb, r, float((out[r] - ref).abs().max()))


@pytest.mark.skipif(MS._ROUTE64_K is None, reason="needs nki")
def test_rows_mate_and_position_independent(table):
    tab, gate, bias = table
    gkp = MS.gate_kp(gate)
    a = torch.cat([x_row(40), x_row(41), x_row(42), x_row(43)])
    b = torch.cat([x_row(50), x_row(40), x_row(51), x_row(52)])  # row 40 at position 1 with other mates
    pa = rows_of(MS.route_rows_parts(a, gkp, bias, tab), 4)
    pb = rows_of(MS.route_rows_parts(b, gkp, bias, tab), 4)
    assert bits(pa[0], pb[1])
    y = MS.route_rows_partial(a, gkp, bias, tab)
    for r in range(4):
        assert bits(y[r:r + 1], MS.route_slice64_partial(a[r:r + 1], gkp, bias, tab))


@pytest.mark.skipif(MS._ROUTE64_K is None, reason="needs nki")
@pytest.mark.parametrize("fault", [False, True])
def test_selftest_l64_moe_rows_cases(table, monkeypatch, fault):
    """The startup self-test's rows arm (selftest.l64_moe_rows_cases; CPU: compile = identity, the simulator): 0 on
    every case, inf when one row's parts are off by one ulp."""
    from glmflash.service import selftest as S

    tab, gate, bias = table
    w = {"gkp": MS.gate_kp(gate), "bias": bias.float(), "tab": tab}
    if fault:
        real = MS.route_rows_parts

        def bad(x, g, b, t, gb=None):
            out = real(x, g, b, t, gb).clone()
            out.view(-1)[7] = torch.nextafter(out.view(-1)[7], torch.tensor(1e30))
            return out
        monkeypatch.setattr(MS, "route_rows_parts", bad)
    cases = S.l64_moe_rows_cases(w, "cpu", None, lambda *a: None, rt_compile=lambda f: f)
    vals = [c.fn() for c in cases[:2]]
    assert vals == ([float("inf")] * 2 if fault else [0.0, 0.0]), vals

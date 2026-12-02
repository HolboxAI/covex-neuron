"""CPU tests (NKI simulator, no device) of the C1 plan 1 expert-slice decode MoE kernels (`ops/moe_slice_nki.py`):
the generic kernel (k 64 / 16 / 8) and the packed k-64 kernel against the fp32 CPU reference of one rank's slice
partial (`moe_slice.reference`), the packed kernel against the generic one, and the slicing identity (the 64 slices'
references sum to the unsliced expert MLP). Synthetic FP8 weights with per-block scales.

    python3 -m pytest -q glmflash/neuron/tests/test_moe_slice.py     (from a temp working directory)
"""

from __future__ import annotations

import os

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from glmflash.neuron.ops import moe_slice as MS  # noqa: E402
from glmflash.neuron.ops.common import Fp8W, dequant  # noqa: E402

H, I = 4096, 2048


def expert(g):
    def w(o, i):
        return Fp8W((torch.randn(o, i, generator=g) * 0.4).to(torch.float8_e4m3fn),
                    torch.rand(o // 128, i // 128, generator=g) * 0.02 + 0.005)
    return w(I, H), w(I, H), w(H, I)


@pytest.fixture(scope="module")
def experts():
    g = torch.Generator().manual_seed(1)
    return [expert(g) for _ in range(5)]


def case(experts, R, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(R, H, generator=g).to(torch.bfloat16)
    wts = torch.rand(R, 3, generator=g)
    rows = torch.randint(0, len(experts), (R, 3), generator=g)
    return x, wts, rows


def rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.skipif(MS._SLICE_K is None, reason="needs nki")
@pytest.mark.parametrize("k,R", [(64, 1), (64, 4), (16, 1), (16, 3), (8, 2)])
def test_generic_kernel_vs_reference(experts, k, R):
    x, wts, rows = case(experts, R, seed=k + R)
    tab = MS.stack_table([MS.slice_layout(*e, I // k, 1) for e in experts])
    ids, aff = MS.pair_items(wts, rows, 0, 0)
    y = MS.slice_partial(x, tab, ids, aff)
    assert rel(y, MS.reference(x, tab, ids, aff)) < 1e-4  # fp32 sum order; rare 1-ulp flips of bf16 h


@pytest.mark.skipif(MS._SLICE64_K is None, reason="needs nki")
@pytest.mark.parametrize("R", [1, 2, 5])
def test_packed_kernel_vs_generic(experts, R):
    x, wts, rows = case(experts, R, seed=100 + R)
    j = 3
    tab = MS.stack_table([MS.slice_layout(*e, 32, j) for e in experts])
    tab64 = MS.stack64([MS.slice64_layout(*e, j) for e in experts])
    ids, aff = MS.pair_items(wts, rows, 2, 4)
    y64 = MS.slice64_partial(x, tab64, ids, aff)
    assert rel(y64, MS.reference(x, tab, ids, aff)) < 1e-5
    assert rel(y64, MS.slice_partial(x, tab, ids, aff)) < 1e-6


def test_slices_sum_to_the_expert(experts):
    """sum over the 64 slices of the per-slice reference == the unsliced clamped-SwiGLU MLP (h rounded to bf16 per
    slice, as the kernels do: within bf16 rounding of h)."""
    g = torch.Generator().manual_seed(9)
    x = torch.randn(2, H, generator=g).to(torch.bfloat16)
    e = experts[0]
    ids, aff = torch.tensor([0, 0]), torch.tensor([[0.7, 0.0], [0.0, 1.3]])
    tot = sum(MS.reference(x, MS.stack_table([MS.slice_layout(*e, 32, j)]), ids, aff) for j in range(64))
    G, U, Dn = (dequant(w.w, w.s, torch.float32) for w in e)
    xf = x.float()
    h = torch.nn.functional.silu((xf @ G.t()).clamp(max=10.0)) * (xf @ U.t()).clamp(-10.0, 10.0)
    full = (h @ Dn.t()) * torch.tensor([[0.7], [1.3]])
    assert rel(tot, full) < 5e-3


def test_pair_items_layout():
    wts = torch.tensor([[0.5, 0.25], [1.0, 2.0]])
    rows = torch.tensor([[3, 1], [2, 3]])
    ids, aff = MS.pair_items(wts, rows, 9, 7)
    assert ids.tolist() == [3, 1, 2, 3, 9, 7]
    assert aff.tolist() == [[0.5, 0], [0.25, 0], [0, 1.0], [0, 2.0], [1, 1], [0, 0]]

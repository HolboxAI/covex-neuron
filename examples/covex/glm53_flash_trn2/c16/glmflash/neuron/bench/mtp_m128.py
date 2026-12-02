"""glm-8k1k-i15-gpu plan 12 stage 1 (probe only; the served path never imports this): the decode MoE at more than 64
gathered rows per rank, as the MTP k = 1 / 2 verify step would run it (32 / 48 rows per DP group -> M 128 / 192).

  split   (S) today's kernels in row-disjoint M <= 64 chunks: the routing kernel + routed kernel per chunk (plan 4's
          owner choice per chunk), the shared expert once over all M rows (plan 39's arm S)
  native  (N) one routing-kernel call and one routed-kernel call at M 128: `moe_route_own_tkg_m128` (the served
          routing kernel's text with M_MAX 128, loaded from a generated copy under its own file name and qualname)
          and `moe_fp8_m128_nki.moe_fp8_rows_tkg_m128`; M in (128, 192]: native M 128 on rows [0, 128) + today's M 64
          call on the rest (the routing kernel's item table W = E_L x ceil(M / 16) + 1 <= 128 rows: E_L 12 x 12 = 144
          does not fit at M 192)

The owner choice (plan 4) counts the rows of ONE call: native counts all 128 rows (as a native verify step would),
split counts each 64-row chunk. Either way each row's routed partial is computed exactly once over the replica.
`install(mode)` replaces `moe.ffn_auto` (the engine's decode FFN dispatch at impl "auto") for M > 64 and leaves
M <= 64 calls unchanged; `widen_bias(engine)` adds the 128-row bias block the M 128 routing kernel reads.
"""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

import torch

from ..ops import moe

ROUTE_M = 128  # the native routing / routed kernels' row limit
_K: dict = {}


def _route_module():
    """The served routing kernel's module text with M_MAX 128 and every entry renamed *_m128, written under its own
    file name (the NKI compile cache keys a kernel by file basename + qualname + source) and imported."""
    if "route" in _K:
        return _K["route"]
    from ..ops import moe_route_nki as RN

    src = Path(RN.__file__).read_text()
    import re

    src, n = re.subn(r"M_MAX = \d+  # `moe.ACTIVE_MAX_M`[^\n]*", f"M_MAX = {ROUTE_M}  # plan 12 probe copy", src)
    assert n == 1, "moe_route_nki.M_MAX line moved"
    for name in ("moe_route_own_tkg_debug", "moe_route_own_tkg", "moe_route_tkg_debug", "moe_route_tkg"):
        n = src.count(f"def {name}(")
        assert n == 1, (name, n)
        src = src.replace(f"def {name}(", f"def {name}_m128(")
    f = Path(tempfile.mkdtemp(prefix="p12_route_")) / "moe_route_m128_nki.py"
    f.write_text(src)
    spec = importlib.util.spec_from_file_location("moe_route_m128_nki", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _K["route"] = mod
    return mod


def kernels():
    """(route own, route own debug, routed M 128) as `wrap_nki(nki.jit(...))` callers (built once, before tracing)."""
    if "k" not in _K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from ..ops.moe_fp8_m128_nki import moe_fp8_rows_tkg_m128

        rm = _route_module()
        _K["k"] = (wrap_nki(nki.jit(rm.moe_route_own_tkg_m128)), wrap_nki(nki.jit(rm.moe_route_own_tkg_debug_m128)),
                   wrap_nki(nki.jit(moe_fp8_rows_tkg_m128)))
    return _K["k"]


def widen_bias(eng) -> int:
    """Every MoE layer's shard gets bias_r128 [128, E] fp32 (the routing kernel reads row t of the bias on partition
    t; the load-time bias_r has moe.ACTIVE_MAX_M = 64 rows). -> bytes added on this rank."""
    n = 0
    for w in eng.w.values():
        f = w["ffn"]
        if "bias_r" in f and "bias_r128" not in f:
            b = f["bias_r"]
            # built on the host (an eager device .contiguous() of an expanded view fails on neuron: j36)
            f["bias_r128"] = b[0:1].cpu().expand(ROUTE_M, b.shape[1]).contiguous().to(b.device)
            n += f["bias_r128"].numel() * 4
    return n


def route_tables_m128(x, w, keep=None, debug: bool = False):
    """`moe.route_tables` (owner form) at 0 < M <= 128 with the M 128 routing kernel copy."""
    M = x.shape[0]
    assert 0 < M <= ROUTE_M and moe.owner_on(w), (M, moe.owner_on(w))
    if keep is None:
        keep = torch.ones(M, 1, dtype=torch.float32, device=x.device)
    br = w["bias_r128"] if "bias_r128" in w else w["bias_r"]
    k_own, k_dbg, _ = kernels()
    args = (x.contiguous(), w["gate_kpx"], w["oh_kp"], br, keep.contiguous(), w["own_hs"], w["own_po"])
    return (k_dbg if debug else k_own)[moe.KERNEL_PROGS](*args)


def routed_m128(x, w, keep=None):
    """The routed partial of rows x [M <= 128, H] (owner form, the 13-row stack): routing kernel + routed kernel at
    M 128. -> fp32 [M, H]."""
    tables = route_tables_m128(x, w, keep)
    _, _, k_fp8 = kernels()
    parts = k_fp8[moe.KERNEL_PROGS](x.contiguous(), *moe.stack_weights(w), *tables)
    return parts.sum(0).t()


def _chunks(M: int, mode: str) -> list[tuple[int, int]]:
    step = moe.ACTIVE_MAX_M if mode == "split" else ROUTE_M
    return [(a, min(M, a + step)) for a in range(0, M, step)]


def ffn(x_all, w, keep=None, mode: str = "native"):
    """The decode FFN partial at M > 64 (MoE layers): routed per chunk (`_chunks`), shared expert once."""
    M = x_all.shape[0]
    if keep is None:
        keep = torch.ones(M, 1, dtype=torch.float32, device=x_all.device)
    ys = []
    for a, b in _chunks(M, mode):
        if b - a > moe.ACTIVE_MAX_M:
            ys.append(routed_m128(x_all[a:b], w, keep[a:b]))
        else:
            ys.append(moe.routed_fp8_active_fused(x_all[a:b], w, keep[a:b]))
    return torch.cat(ys, 0) + moe.shared_partial(x_all, w)


def install(mode: str):
    """moe.ffn_auto -> `ffn(mode)` for MoE calls with M > 64 (M <= 64 and dense layers: the served dispatch)."""
    assert mode in ("split", "native"), mode
    orig = moe.ffn_auto
    if mode == "native":
        kernels()  # build the nki.jit wrappers now: defining one while dynamo traces fails

    def ffn_auto_p12(x_all, w, keep=None):
        if "gate" not in w or x_all.shape[0] <= moe.ACTIVE_MAX_M:
            return orig(x_all, w) if keep is None else orig(x_all, w, keep=keep)
        return ffn(x_all, w, keep, mode)

    moe.ffn_auto = ffn_auto_p12
    moe.IMPLS["ffn_partial"]["auto"] = ffn_auto_p12
    return orig

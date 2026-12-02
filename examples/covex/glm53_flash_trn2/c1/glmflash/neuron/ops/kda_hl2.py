"""C1 plan 1 (stage 1 bench, stage 2 latency engine): the fused KDA decode kernels (`ops/kda_decode_fused_nki.py`) at Hl 2 heads per rank (TP32: one
head per LNC program), as a bench-only variant of the module: there NT = 2 + 3 Hp = 5 in-projection tiles, fewer than
the ring's RING = 6 slots, so the variant sets RING = 5 (every tile has its own slot; x staged in the last one, which
its tile refills after the transposes) and loads the o_proj^T heads right behind that last tile (the production body
loads them behind the last ring refill, which never happens when NT == RING). Every compute instruction is the
production kernel's. Written to a temp file (nki.jit reads the kernel's source)."""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

REPL = {
    "RING = 6  #": "RING = 5  #",
    "    load_tile(RING - 1)  # into the staging slot, after the transposes read it\n":
        "    load_tile(RING - 1)  # into the staging slot, after the transposes read it\n"
        "    if OPROJ_EARLY and NT == RING:  # C1 plan 1: no ring refill follows; o_proj^T right behind the last tile\n"
        "        for i in range(Hp):\n"
        "            load_oproj(i)\n",
    # B odd (the 1-row bucket): bf16 PSUM transposes must start 4-byte aligned -> pad x^T's PSUM columns to even
    "    pxT = nl.ndarray((PMAX, KT, B), dtype=bf16, buffer=nl.psum)\n    for kt in range(KT):\n"
    "        nisa.nc_transpose(dst=pxT[:, kt, :], data=ring[0:B, XS, kt * D:(kt + 1) * D], engine=tens)\n"
    "    xT = nl.ndarray((PMAX, KT, B), dtype=bf16, buffer=nl.sbuf)  # [k, kt, b] = x[b, 128 kt + k]\n"
    "    nisa.tensor_copy(dst=xT, src=pxT, engine=vec)\n":
        "    pxT = nl.ndarray((PMAX, KT, B + B % 2), dtype=bf16, buffer=nl.psum)\n    for kt in range(KT):\n"
        "        nisa.nc_transpose(dst=pxT[:, kt, 0:B], data=ring[0:B, XS, kt * D:(kt + 1) * D], engine=tens)\n"
        "    xT = nl.ndarray((PMAX, KT, B), dtype=bf16, buffer=nl.sbuf)  # [k, kt, b] = x[b, 128 kt + k]\n"
        "    nisa.tensor_copy(dst=xT, src=pxT[:, :, 0:B], engine=vec)\n",
}
_MOD = None


def module():
    global _MOD
    if _MOD is None:
        from . import kda_decode_fused_nki as KF

        src = Path(KF.__file__).read_text()
        cut = src.index("def kda_decode_fused_tkg_r17(")  # round 17's retained kernel (kept last) stays as it is
        body, tail = src[:cut], src[cut:]
        for a, b in REPL.items():
            assert body.count(a) == 1, a
            body = body.replace(a, b)
        src = body + tail
        path = Path(tempfile.mkdtemp(prefix="kda_hl2_")) / "kda_decode_fused_nki_hl2.py"
        path.write_text(src)
        spec = importlib.util.spec_from_file_location("kda_decode_fused_nki_hl2", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MOD = mod
    return _MOD


def kernels():
    """(copy kernel, in-place stage-A kernel) of the variant as wrap_nki callers (grid [2]). Stage B (the engine's Hl 8
    kernel) assumes Hp 4 (its selector matmuls contract over 32 Hp partitions); at Hp 1 the in-place form is stage A
    (bitwise the copy path at Hl 8, device j13 / j22)."""
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    m = module()
    return wrap_nki(nki.jit(m.kda_decode_fused_tkg)), wrap_nki(nki.jit(m.kda_decode_fused_tkg_ip_a))


_KERNELS = None


def ip_kernel():
    """The in-place (stage A) Hl-2 kernel as a wrap_nki caller, built once (outside any traced region)."""
    global _KERNELS
    if _KERNELS is None:
        _KERNELS = kernels()
    return _KERNELS[1]


_CHAIN = None


def chain_kernel():
    """Plan 13 (C1 MTP verify): the Hl-2 stage-A kernel in chain mode (`kda_decode_fused_tkg_ip_a_chain`: the rows are
    consecutive tokens of one request; per-row state snapshots into slots_out) as a wrap_nki caller, built once."""
    global _CHAIN
    if _CHAIN is None:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        _CHAIN = wrap_nki(nki.jit(module().kda_decode_fused_tkg_ip_a_chain))
    return _CHAIN


def chain_args(x, w, conv_pool, ssm_pool, slot_in, slots_out):
    """The chain kernel's inputs (`kda.decode_fused_args` with every row's read slot = slot_in [1] int32 and the
    per-row write slots slots_out [B] int32, both clamped to [0, S - 1])."""
    from . import kda

    B = x.shape[0]
    a = kda.decode_fused_args(x, w, conv_pool, ssm_pool, slot_in.view(1).expand(B))
    S = conv_pool.shape[0]
    return a[:6] + (kda.decode_slots(slots_out, S, B),) + a[6:]

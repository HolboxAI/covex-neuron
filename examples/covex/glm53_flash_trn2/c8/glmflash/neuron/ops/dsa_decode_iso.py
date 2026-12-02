"""C2 / C4 plan 1: a row-position-independent variant of the sparse DSA decode attention kernel
(`dsa_decode_nki.dsa_decode_tkg`) for the multi-row latency decode (engine/l64.py at R > 1).

Why: the production kernel puts row b's open-pool tail tokens on partitions 4 b'..4 b' + 3 of its program (b' = b's
index within the program) and sums each partition's 17 score blocks (16 selection blocks + the tail block) before the
partition sum, so the softmax denominator of a row adds its tail weights into different partitions' partial sums
depending on b': the same row's output differs in the last bits between program-local index 0 and 1 (device j13: at
4 rows, rows 1 and 3 differed from the same rows decoded alone, rows 0 and 2 were equal). Here the per-partition sum
covers the 16 selection blocks only (the tail block is zeroed in E after P = bf16(E) was taken, an exact +0.0), and
the tail weights get their own exact 3-way bf16 split and partition sum on TensorE, accumulated into the same PSUM
denominator after the selection's: every value a row's denominator adds is then independent of b' (the tail's
nonzero weights sit at the row's own 4 partitions, every other partition holds an exact 0). Every other instruction
is the production kernel's; the result differs from it only in the rounding of the denominators.

Built by source replacement of the production module (as ops/kda_hl2.py): the production kernel's source and NEFFs
are untouched. Written to a temp file (nki.jit reads the kernel's source).
"""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

REPL = {
    "        rs = nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf)\n"
    "        nisa.tensor_reduce(dst=rs, op=nl.add, data=E.permute((0, 1, 3, 2)), axis=3)\n"
    "        parts = [nl.ndarray((PMAX, G, Hl), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]\n"
    "        _split3(parts, rs, nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf))\n"
    "        ps_d = nl.ndarray((Hl, G), dtype=f32, buffer=nl.psum)  # denominators [h, row]\n"
    "        for i in range(G):\n"
    "            for k in range(3):\n"
    "                nisa.nc_matmul(dst=ps_d[:, i:i + 1], stationary=parts[k][:, i, :], moving=ones_col)  # inferred\n":
    "        et = nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf)  # ISO: the tail weights, summed on their own\n"
    "        nisa.tensor_copy(dst=et, src=E[:, :, NTOK, :], engine=nisa.engine.vector)\n"
    "        nisa.memset(dst=E[:, :, NTOK, :], value=0.0)  # P was taken: the per-partition sums skip the tail\n"
    "        rs = nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf)\n"
    "        nisa.tensor_reduce(dst=rs, op=nl.add, data=E.permute((0, 1, 3, 2)), axis=3)\n"
    "        parts = [nl.ndarray((PMAX, G, Hl), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]\n"
    "        _split3(parts, rs, nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf))\n"
    "        tparts = [nl.ndarray((PMAX, G, Hl), dtype=bf16, buffer=nl.sbuf) for _ in range(3)]\n"
    "        _split3(tparts, et, nl.ndarray((PMAX, G, Hl), dtype=f32, buffer=nl.sbuf))\n"
    "        ps_d = nl.ndarray((Hl, G), dtype=f32, buffer=nl.psum)  # denominators [h, row]\n"
    "        for i in range(G):\n"
    "            for k in range(3):\n"
    "                nisa.nc_matmul(dst=ps_d[:, i:i + 1], stationary=parts[k][:, i, :], moving=ones_col)  # inferred\n"
    "            for k in range(3):\n"
    "                nisa.nc_matmul(dst=ps_d[:, i:i + 1], stationary=tparts[k][:, i, :], moving=ones_col)  # inferred\n",
}
_MOD = None
_KERNEL = None


def module():
    global _MOD
    if _MOD is None:
        from . import dsa_decode_nki as K

        src = Path(K.__file__).read_text()
        for a, b in REPL.items():
            assert src.count(a) == 1, a
            src = src.replace(a, b)
        path = Path(tempfile.mkdtemp(prefix="dsa_iso_")) / "dsa_decode_nki_iso.py"
        path.write_text(src)
        spec = importlib.util.spec_from_file_location("dsa_decode_nki_iso", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MOD = mod
    return _MOD


def kernel():
    """The variant as a `wrap_nki` caller (grid [2]), built once, outside any traced region; None without nki /
    libtorch_neuronx_lite (CPU-only host)."""
    global _KERNEL
    if _KERNEL is None:
        try:
            import nki
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        except ImportError:
            return None
        _KERNEL = wrap_nki(nki.jit(module().dsa_decode_tkg))
    return _KERNEL

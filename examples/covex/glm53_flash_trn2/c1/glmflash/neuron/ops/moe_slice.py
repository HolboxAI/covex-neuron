"""C1 plan 1 (stage 1): torch side of the expert-slice decode MoE kernel (`moe_slice_nki.moe_slice_tkg`): load-time
slice layouts, the kernel's per-call arguments, the program sum, and an fp32 CPU reference of one rank's partial.

Slicing: expert e's intermediate [0, 2048) is cut into k slices of Is = 2048 / k features; slice j covers features
[j Is, (j + 1) Is). A rank of the 64-rank latency layout holds slice j = rank % k of every expert of its EP group
(k 64: every expert, slice = rank). The shared expert (2048 wide) is sliced 64-way the same way (Is 32). The sum over
the k slices of an expert of each slice's partial is the expert's output (exact math; fp32 partial sums).
"""

from __future__ import annotations

import os

import torch

from .common import Fp8W, load

PMAX = 128
I_EXPERT = 2048
LIMIT = 10.0


def expert_weights(ck, layer: int, e) -> tuple[Fp8W, Fp8W, Fp8W]:
    """(gate, up, down) of routed expert e (int) or of the shared expert (e == "shared"), Trainium e4m3 (`load`)."""
    p = f"layers.{layer}.mlp." + ("shared_experts." if e == "shared" else f"experts.{e}.")
    return tuple(load(ck, p + n + ".weight") for n in ("gate_proj", "up_proj", "down_proj"))


def _u8(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def slice_layout(gate: Fp8W, up: Fp8W, down: Fp8W, Is: int, j: int) -> dict:
    """One slice's kernel rows (see moe_slice_nki docstring): w_gu [128*KB*2*Is] (fp8 bytes as uint8), gu_sc
    [Pf*NF*2*KB] fp32, w_dn [Pf*NF*H] uint8, dn_sc [128*NF*NOB] fp32."""
    I, H = gate.w.shape
    KB, NOB = H // PMAX, H // PMAX
    NF = max(1, Is // PMAX)
    Pf = Is // NF
    i0 = j * Is
    assert I % Is == 0 and 0 <= i0 < I
    gu = []
    for W in (gate, up):
        ws = _u8(W.w)[i0:i0 + Is]  # [Is, H]
        gu.append(ws.view(Is, KB, PMAX).permute(2, 1, 0))  # [k, kb, i]
    w_gu = torch.stack(gu, 2).contiguous()  # [k, kb, g, i]
    feat = i0 + torch.arange(Is).view(NF, Pf)  # [jt, p] global feature
    gs = torch.stack([gate.s[feat // PMAX], up.s[feat // PMAX]], 2)  # [jt, p, g, kb]
    gu_sc = gs.permute(1, 0, 2, 3).contiguous().float()  # [p, jt, g, kb]
    w_dn = _u8(down.w)[:, i0:i0 + Is].t().contiguous().view(NF, Pf, H).permute(1, 0, 2).contiguous()  # [p, jt, o]
    ib = (i0 + Pf * torch.arange(NF)) // PMAX  # [jt]
    dsc = down.s[:, ib].t().contiguous().float()  # [jt, ob]
    dn_sc = dsc.view(1, NF, NOB).expand(PMAX, NF, NOB).contiguous()
    return dict(w_gu=w_gu.reshape(-1), gu_sc=gu_sc.reshape(-1), w_dn=w_dn.reshape(-1), dn_sc=dn_sc.reshape(-1))


def stack_table(rows: list[dict]) -> dict:
    """Stack slice rows into the kernel's 2-D tables (fp8 tables as float8_e4m3fn: the bytes the device reads)."""
    out = {k: torch.stack([r[k] for r in rows]).contiguous() for k in ("w_gu", "gu_sc", "w_dn", "dn_sc")}
    out["w_gu"] = out["w_gu"].view(torch.float8_e4m3fn)
    out["w_dn"] = out["w_dn"].view(torch.float8_e4m3fn)
    return out


def dims(table: dict, H: int = 4096) -> tuple[int, int, int]:
    """(Is, NF, Pf) of a table."""
    Is = table["w_gu"].shape[1] // (PMAX * (H // PMAX) * 2)
    NF = max(1, Is // PMAX)
    return Is, NF, Is // NF


def pair_items(wts: torch.Tensor, rows: torch.Tensor, shared_row: int | None, pad_row: int):
    """Items of a k-64 rank (every expert's slice local): one item per (row, routed expert) pair (8R items; a later
    stage may merge equal experts), + the shared slice (aff 1 on every row) when shared_row is given, padded to an even
    count with a zero-affinity item on pad_row. wts [R, 8] fp32 routing weights, rows [R, 8] int64 table rows.
    -> (ids [NI] int64, aff [NI, R] fp32). Works in-graph (static shapes)."""
    R, K = wts.shape
    eye = torch.eye(R, dtype=wts.dtype, device=wts.device)
    aff = (wts.reshape(R, K, 1) * eye.reshape(R, 1, R)).reshape(R * K, R)
    ids = rows.reshape(R * K)
    if shared_row is not None:
        aff = torch.cat([aff, torch.ones(1, R, dtype=wts.dtype, device=wts.device)])
        ids = torch.cat([ids, torch.full((1,), shared_row, dtype=ids.dtype, device=ids.device)])
    if ids.shape[0] % 2:
        aff = torch.cat([aff, torch.zeros(1, R, dtype=wts.dtype, device=wts.device)])
        ids = torch.cat([ids, torch.full((1,), pad_row, dtype=ids.dtype, device=ids.device)])
    return ids, aff


def kernel_args(x, table: dict, ids, aff):
    """The kernel's arguments: x [R, H] bf16, the table, ids [1, NI] int32 (clamped), aff [Pf, NI*R] fp32."""
    Is, NF, Pf = dims(table, x.shape[1])
    ES = table["w_gu"].shape[0]
    NI, R = aff.shape
    idk = ids.to(torch.int32).clamp(0, ES - 1).reshape(1, NI)
    affk = aff.float().reshape(1, NI * R).expand(Pf, NI * R).contiguous()
    return (x.contiguous(), table["w_gu"], table["gu_sc"], table["w_dn"], table["dn_sc"], idk, affk)


def _psum(parts: torch.Tensor) -> torch.Tensor:
    y = parts[0]
    for i in range(1, parts.shape[0]):
        y = y + parts[i]  # program 0 + program 1, fp32
    return y


def sum_parts(parts: torch.Tensor) -> torch.Tensor:
    """Generic kernel: [nprog, 128, NOB * R] fp32 ([q, (ob, r)] = output 128 ob + q) -> y [R, H] fp32."""
    y = _psum(parts)
    P, F = y.shape
    NOB = 32  # H / 128 (H = 4096)
    R = F // NOB
    return y.view(P, NOB, R).permute(2, 1, 0).reshape(R, NOB * P)


def sum_parts64(parts: torch.Tensor) -> torch.Tensor:
    """Packed k-64 kernel: [nprog, 128, 8 * 4 * R] fp32 ([q, (m, c, r)] = output 1024 c + 128 m + q) -> y [R, H]."""
    y = _psum(parts)
    P, F = y.shape
    R = F // 32
    return y.view(P, 8, 4, R).permute(3, 2, 1, 0).reshape(R, 32 * P)


def reference(x: torch.Tensor, table: dict, ids, aff) -> torch.Tensor:
    """fp32 CPU reference of the kernel's y [R, H]: per item the slice's dequantized gate / up (fp32 sums), the clamped
    SwiGLU x routing weight rounded once to bf16, the dequantized down slice, fp32 accumulation."""
    H = x.shape[1]
    Is, NF, Pf = dims(table, H)
    KB, NOB = H // PMAX, H // PMAX
    xf = x.float()
    y = torch.zeros(x.shape[0], H)
    f8 = lambda t: t.view(torch.float8_e4m3fn).float()  # noqa: E731
    for n, e in enumerate(ids.tolist()):
        wgu = f8(table["w_gu"][e]).view(PMAX, KB, 2, Is)  # [k, kb, g, i]
        gs = table["gu_sc"][e].view(Pf, NF, 2, KB)  # [p, jt, g, kb]
        s = gs.permute(1, 0, 2, 3).reshape(Is, 2, KB)  # [i, g, kb]
        W = wgu.permute(2, 3, 1, 0) * s.permute(1, 0, 2).unsqueeze(-1)  # [g, i, kb, k] dequantized
        W = W.reshape(2, Is, H)
        g = xf @ W[0].t()
        u = xf @ W[1].t()
        h = (torch.nn.functional.silu(g.clamp(max=LIMIT)) * u.clamp(-LIMIT, LIMIT)) * aff[n].view(-1, 1).float()
        h = h.to(torch.bfloat16).float()  # [R, Is]
        wd = f8(table["w_dn"][e]).view(Pf, NF, H).permute(1, 0, 2).reshape(Is, H)  # [i, o]
        ds = table["dn_sc"][e].view(PMAX, NF, NOB)[0]  # [jt, ob]
        sc = ds.repeat_interleave(Pf, 0).repeat_interleave(PMAX, 1)  # [i, o]
        y += h @ (wd * sc)
    return y


ROWB64 = 16 * PMAX + 1024 + 4 * (16 + 32)  # moe_slice_nki.ROWB: bytes per partition of one packed k-64 slice


def slice64_layout(gate: Fp8W, up: Fp8W, down: Fp8W, j: int) -> torch.Tensor:
    """One k-64 slice (features [32 j, 32 j + 32)) as the packed kernel's row [128 * ROWB64] uint8 (moe_slice_nki
    "k 64" comment): per partition [gu 16 x 128 fp8 | dn 1024 fp8 | gs 16 fp32 | ds 32 fp32]."""
    I, H = gate.w.shape
    Is = 32
    i0 = j * Is
    KB = H // PMAX
    gu = torch.stack([_u8(W.w)[i0:i0 + Is].view(Is, KB // 2, 2, PMAX) for W in (gate, up)], 0)  # [g, f, j, h, k]
    gu = gu.permute(4, 2, 3, 0, 1).reshape(PMAX, KB // 2 * PMAX)  # [k, (j, h, g, f)]
    dn = _u8(down.w)[:, i0:i0 + Is].view(4, 1024, Is).permute(0, 2, 1).reshape(PMAX, 1024)  # [(c, i), n]
    ib = i0 // PMAX
    gsj = torch.stack([gate.s[ib], up.s[ib]], 0).float().view(2, KB // 2, 2)  # [g, j, h]
    gs = gsj.permute(2, 0, 1).reshape(2, 2, 1, KB // 2).expand(2, 2, Is, KB // 2).reshape(PMAX, KB // 2)  # [(h,g,f), j]
    dsc = down.s[:, ib].float().view(4, 8).t().reshape(1, 32).expand(PMAX, 32)  # [*, (m, c)] = s_dn[8 c + m]
    row = torch.cat([gu, dn, gs.contiguous().view(torch.uint8), dsc.contiguous().view(torch.uint8)], 1)
    assert row.shape == (PMAX, ROWB64), row.shape
    return row.contiguous().reshape(-1)


def stack64(rows: list[torch.Tensor]) -> torch.Tensor:
    """The packed table [E_S, 128 * ROWB64] uint8 (raw bytes: FP8 weights and fp32 scales)."""
    return torch.stack(rows).contiguous()


def kernel64_args(x, tab, ids, aff):
    """The packed kernel's arguments: x [R, H] bf16, tab [E_S, 128*ROWB64] uint8 bytes, ids [1, NI] int32 (clamped), aff
    [R, NI] fp32 (row r's routing weight of each item)."""
    ES = tab.shape[0]
    NI, R = aff.shape
    return (x.contiguous(), tab, ids.to(torch.int32).clamp(0, ES - 1).reshape(1, NI), aff.float().t().contiguous())


def _make_kernel():
    """`moe_slice_nki.moe_slice_tkg` as a `wrap_nki` caller (built at import time: defining an nki.jit kernel while
    dynamo traces fails); None without nki / libtorch_neuronx_lite."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .moe_slice_nki import moe_route_slice64_tkg, moe_slice64_tkg, moe_slice_tkg
    except ImportError:
        return None, None, None
    return (wrap_nki(nki.jit(moe_slice_tkg)), wrap_nki(nki.jit(moe_slice64_tkg)),
            wrap_nki(nki.jit(moe_route_slice64_tkg)))


_SLICE_K, _SLICE64_K, _ROUTE64_K = _make_kernel()

# C1 plan 10: the latency-ordered variants of the fused R-1 kernel (`moe_slice_nki._make_route_lat`, bitwise the same
# output as `moe_route_slice64_tkg`). GLM_L64_MOE_LAT: "0" = today's kernel, "1" = moe_slice_nki.LAT_DEFAULT, or a mode
# string of moe_slice_nki.LAT_MODES. Built lazily per mode (each a distinct NKI entry name).
LAT_MODES = ("0", "1", "e", "s", "eh", "sh", "ehp", "shp", "ehpa", "shpa", "ehqa", "shqa", "ep", "sp", "epa", "spa",
             "shab", "shac", "shb", "ehab",  # b / c: C1 plan 11 (batched routed items)
             "shabg", "shabo", "shabgo")  # g / o: C1 plan 12 (stationary-gate logits / ids first)
MOE_LAT = os.environ.get("GLM_L64_MOE_LAT", "shabgo")  # C1 plans 10-12 (j46 -0.32, j50 -0.19 ms)
assert MOE_LAT in LAT_MODES, MOE_LAT
_ROUTE64_LAT_K: dict = {}


def route_lat_kernel(mode: str):
    """The wrap_nki caller of the latency variant `mode` (None without nki; "0": today's kernel)."""
    if mode == "0" or _ROUTE64_K is None:
        return _ROUTE64_K
    if mode in _ROUTE64_LAT_K:  # (no import on this path: it runs inside traced regions)
        return _ROUTE64_LAT_K[mode]
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .moe_slice_nki import _make_route_lat, lat_mode

    full = lat_mode(mode)
    k = _ROUTE64_LAT_K.get(full) or wrap_nki(nki.jit(_make_route_lat(full)))
    _ROUTE64_LAT_K[mode] = _ROUTE64_LAT_K[full] = k
    return k


if _ROUTE64_K is not None and MOE_LAT != "0":
    route_lat_kernel(MOE_LAT)  # built at import time (defining an nki.jit kernel while dynamo traces fails)
PROGS = 2  # LNC2 grid

# Plan 4 of glm-8k1k-c1-mtp: the fused router + slice kernel for R > 1 rows (`moe_slice_nki._make_route_rows`; each
# row bitwise the R-1 latency kernel's). GLM_L64_MOE_ROWS_GB: the routed items' batch size (a multiple of 4).
ROWS_GB = int(os.environ.get("GLM_L64_MOE_ROWS_GB", "8"))


def rows_ok(R: int) -> bool:
    """The fused rows kernel takes R rows: 1 < R <= 8 and 4 R routed items per program in whole batches of ROWS_GB."""
    return 1 < R <= 8 and (4 * R) % ROWS_GB == 0
_ROUTE_ROWS_K: dict = {}


def route_rows_kernel(gb: int | None = None):
    """The wrap_nki caller of the R > 1 fused kernel with routed batches of gb items (None: ROWS_GB); None without
    nki. Built at import time for ROWS_GB (defining an nki.jit kernel while dynamo traces fails)."""
    gb = ROWS_GB if gb is None else gb
    if _ROUTE64_K is None:
        return None
    if gb not in _ROUTE_ROWS_K:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .moe_slice_nki import _make_route_rows

        _ROUTE_ROWS_K[gb] = wrap_nki(nki.jit(_make_route_rows(gb)))
    return _ROUTE_ROWS_K[gb]


if _ROUTE64_K is not None:
    route_rows_kernel()


def route_rows_parts(x, gkp, bias, tab, gb: int | None = None) -> torch.Tensor:
    """The R > 1 fused kernel's raw output parts [2, 128, 32 R] fp32."""
    return route_rows_kernel(gb)[PROGS](x.contiguous(), gkp, bias.float().reshape(1, -1).contiguous(), tab)


def route_rows_partial(x, gkp, bias, tab, gb: int | None = None) -> torch.Tensor:
    """y [R, H] fp32 (R > 1): the fused router + packed k-64 kernel, row r bitwise `route_slice64_partial(x[r:r+1])`."""
    return sum_parts64(route_rows_parts(x, gkp, bias, tab, gb))


def slice_partial(x, table: dict, ids, aff) -> torch.Tensor:
    """y [R, H] fp32: this rank's slice partial (kernel on the LNC2 grid, programs summed in fp32)."""
    return sum_parts(_SLICE_K[PROGS](*kernel_args(x, table, ids, aff)))


def slice64_partial(x, tab, ids, aff) -> torch.Tensor:
    """y [R, H] fp32 by the packed k-64 kernel."""
    return sum_parts64(_SLICE64_K[PROGS](*kernel64_args(x, tab, ids, aff)))


def router_logits(x, gate, mode: str = "f32"):
    """[R, 4096] bf16 x gate [288, 4096] -> fp32 logits. mode "f32": F.linear on fp32 copies (gate given fp32: the
    engine's torch control); "bf16cast": the bf16 gate converted in-graph (half the HBM bytes, the same fp32 GEMM);
    "bf16out": the bf16 GEMM with an fp32 output (`.float()` right after F.linear, the round-13 o_proj form: exact
    bf16 x bf16 products, fp32 accumulation, if the compiler keeps the PSUM fp32)."""
    import torch.nn.functional as F

    if mode == "f32":
        return F.linear(x.float(), gate.float())
    if mode == "bf16cast":
        return F.linear(x.float(), gate.to(torch.float32))
    return F.linear(x, gate).float()


def route(x, gate, bias, mode: str = "f32", top_k: int = 8, scaling: float = 2.5):
    """Sigmoid top-8 routing (`moe.router` semantics) from `router_logits` -> (wts [R, 8] fp32, ids [R, 8] int64)."""
    scores = torch.sigmoid(router_logits(x, gate, mode))
    _, idx = torch.topk(scores + bias.float(), top_k, dim=-1)
    wts = scores.gather(1, idx)
    return wts / (wts.sum(-1, keepdim=True) + 1e-20) * scaling, idx


def gate_kp(gate: torch.Tensor) -> torch.Tensor:
    """The router weight [E, H] bf16 k-major per partition for the fused kernel: [128, KB * E], out[k, kb * E + e] =
    gate[e, 128 kb + k] (load time; the same bf16 values)."""
    E, H = gate.shape
    KB = H // PMAX
    return gate.to(torch.bfloat16).t().reshape(KB, PMAX, E).permute(1, 0, 2).reshape(PMAX, KB * E).contiguous()


def route_slice64_partial(x, gkp, bias, tab, lat: str | None = None) -> torch.Tensor:
    """y [1, H] fp32: the fused router + packed k-64 kernel (R = 1; tab rows: E experts, shared, pad). lat: the C1
    plan 10 variant (None: MOE_LAT; "0": today's kernel)."""
    return sum_parts64(route_parts(x, gkp, bias, tab, lat))


def route_parts(x, gkp, bias, tab, lat: str | None = None) -> torch.Tensor:
    """The fused kernel's raw output parts [2, 128, 32] fp32 (variant lat, None: MOE_LAT)."""
    K = route_lat_kernel(MOE_LAT if lat is None else lat)
    return K[PROGS](x.contiguous(), gkp, bias.float().reshape(1, -1).contiguous(), tab)

"""DSA (MLA without RoPE + lightning-style pooled indexer) op family of GLM-5.3-Flash for Trainium2 (BF16).

Math: `glmflash.reference.model.GLMReference.dsa_block` with `ops.indexer_*` and `ops.sparse_mla_attention`.
Layout and conventions: `glmflash/neuron/DESIGN.md`; implementation notes, numbers and open issues: `dsa.md`.

One step (B row-groups of T tokens; prefill B=1 chunk, decode B rows of T=1)::

    q_resid = RMSNorm(q_a(x))                     q = q_b(q_resid) [N, Hl, 256]      (Hl = 64/tp heads)
    latent  = RMSNorm(kv_a(x)) [N, 512]           -> lat[slot, start+t]   (the MLA KV cache entry)
    ik      = LayerNorm(wk(x)) [N, 128]           -> ik[slot, start+t]    (indexer key)
    ig      = gate(x) [N, 128]                    -> ig[slot, start+t]    (k-pool compression gate)
    pooled  = sum_4 softmax_4(ig + ape) * ik      over cache[slot, :C] -> [B, C/4, 128] fp32
              (with the pooled-key cache `pk`: prefill recomputes it over [:C] as above and stores it in
              pk[slot, :C/4]; decode pools only its own pool pos//4 from ik/ig[slot, 4j:4j+4], stores it in pk[slot, j]
              and reads pk[slot, :C/4] instead of re-pooling the context)
    score   = sum_h wts_h * 32^-0.5 * relu(q_idx_h . pooled * 128^-0.5)   fp32 [B, T, C/4]
    select  = visible pools (4j+3 <= p) if <= 512 of them, else the exact top-512 (ties -> lower pool index)
    mask    = select (expanded x4) | tail [p+1-(p+1)%4, p]                 [B, T, C]
    attn    = absorbed MLA: q_lat = q_h @ W_uk_h (512), softmax(q_lat . lat * 1/16) over mask (fp32 stats),
              out_lat @ W_uv_h^T -> [N, Hl, 256]
              (decode T == 1, round 8 default: the NKI kernel `dsa_decode_nki.dsa_decode_tkg` over each row's gathered
              selected pools + the open pool's tail, the same token set and math; prefill T > 1: masked dense over [:C])
    y       = o_proj columns of this rank's heads -> partial [B, T, 4096] fp32   (round 13: the GEMM output kept
              fp32 at the source; the caller reduce-scatters / sums it over TP in fp32)

Caches (per layer, per rank; replicated over the TP group): `lat [S, Cmax, 512]`, `ik [S, Cmax, 128]`,
`ig [S, Cmax, 128]` bf16, per-slot contiguous; slot 0 is scratch. Writes are a 2-index `cache[slot, pos] = v`
on the region input itself (flat in cache size; see dsa.md), padded rows (t >= n_valid) write to slot 0.
Reads are `cache[slots][:, :C]` after the write (same graph).

Pooled-key cache (optional, round 3): `pk [S, Cmax/4, 128]` fp32, pool j of a slot = `pool_keys` (the same
expression and fp32 result as the recomputation) of its tokens 4j..4j+3. Every pool is (re)written at or after the
step that writes its last token: a prefill chunk stores every pool of [:C/4] (complete pools hold the right value;
open and future pools hold garbage that is masked until a later step rewrites them complete), a decode step stores its
own pool pos//4 (complete exactly when pos % 4 == 3). A pool is read unmasked only once 4j+3 <= p, i.e. after that
write, so stale contents of a reused slot are never used. Padded rows (n_valid == 0) write to slot 0.

Sparse decode attention (round 8, `mla_attention_decode`, the default for T == 1): the pool mask is compacted into
ascending per-row lists of selected pools by nkilib `find_nonzero_indices` (`compact_pools`), and the NKI kernel gathers
each row's <= 512 selected pools as 4 KiB rows of `lat` viewed as [S * Cmax/4, 2048] (`[128, 1]` vector-offset DMAs)
plus the open pool (a scalar-offset read), then attends over exactly those tokens: the selected pools x4 and the open
pool's tokens <= pos (dsa.md "Sparse decode kernel"). No dense `lat[slots][:, :C]` read is built at decode.

Top-512 selection is exact: the k-th largest score per row is found either by `torch.topk` values (`topk`) or
by 32-step binary lifting over the order-preserving int32 key of the fp32 scores (`radix`, default; the count
passes compare fp32 values); then
`sel = s > kth | (s == kth & rank_among_equals <= 512 - #greater)`, rank in increasing pool index, which is the
reference's stable descending sort. Both give the identical set as `ops.indexer_select` on the same scores.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .common import Fp8W, dequant, lin, load  # noqa: F401  (Fp8W re-exported for callers)

# ----------------------------------------------------------------------------- geometry (GLM-5.3-Flash)
HIDDEN = 4096
NUM_HEADS = 64
Q_LORA = 1536
KV_LORA = 512
QK_DIM = 256
V_DIM = 256
IDX_HEADS = 32
IDX_DIM = 128
KPOOL = 4
TOPK_POOLS = 512  # index_topk 2048 / kpool 4
RMS_EPS = 1e-5
LN_EPS = 1e-6
SCALE = QK_DIM ** -0.5  # 1/16, exact in bf16
_NEG = -1.0e30
_INT_MIN = -(2 ** 31)

# Radix select: 5 bits per pass (7 passes of 31 counts) for a single row (decode B=1: 0.10 vs 0.18 ms), else
# binary (31 passes): already at 64 rows the extra counts cost more than the saved sequential steps (dsa.md).
RADIX_SMALL_ROWS = 1
RADIX_BITS_SMALL = 5

# Row chunking (static, unrolled): keep fp32 intermediates of one chunk below these many bytes.
SCORE_CHUNK_BYTES = 256 << 20
ATTN_CHUNK_BYTES = 1 << 30  # 1 GiB: fewer, larger chunks are faster at long C (dsa.md); 2 GiB is another ~6%


# Plan 10: the four FP8 projections of a DSA layer are dequantized to BF16 once at load (`common.dequant`, the same op
# `lin` runs in-graph on an Fp8W), so the decode / prefill graphs read a resident BF16 weight instead of re-dequantizing
# 19.9 M elements per rank every step (~100 us per DSA layer per step, j6 NTFF). +1 B/element of HBM per rank.
DSA_BF16_WEIGHTS = True
FP8_LINEARS = ("q_a", "q_b", "kv_a", "o")


def bf16_linears(w: dict) -> dict:
    """A copy of a `shard_dsa` dict with its FP8 projections (`FP8_LINEARS`) dequantized to BF16 (`common.dequant`: fp8
    -> fp32, times the fp32 block scale, -> bf16), on the tensors' own device. Other entries are shared, not copied."""
    out = dict(w)
    for n in FP8_LINEARS:
        if isinstance(out[n], Fp8W):
            out[n] = dequant(out[n].w, out[n].s, torch.bfloat16)
    return out


def _check_cfg(cfg) -> None:
    assert cfg.hidden_size == HIDDEN and cfg.num_heads == NUM_HEADS and cfg.q_lora_rank == Q_LORA
    assert cfg.kv_lora_rank == KV_LORA and cfg.qk_head_dim == QK_DIM and cfg.v_head_dim == V_DIM
    assert cfg.idx_heads == IDX_HEADS and cfg.idx_head_dim == IDX_DIM and cfg.idx_kpool == KPOOL
    assert cfg.idx_pools == TOPK_POOLS and cfg.idx_tail and cfg.rms_norm_eps == RMS_EPS


# ----------------------------------------------------------------------------- weights (CPU)
def shard_dsa(ck, layer: int, rank: int, tp: int) -> dict:
    """One TP rank's DSA weights for `layer` (CPU tensors).

    MLA heads [rank*Hl, (rank+1)*Hl) (Hl = 64/tp): q_b rows, kv_b rows (as absorbed W_uk / W_uv [Hl, 256, 512]),
    o_proj columns. Replicated: q_a (+norm), kv_a (+norm), the whole indexer. FP8 weights are loaded as `Fp8W`
    (Trainium e4m3 re-encoding, `common.load`); with `DSA_BF16_WEIGHTS` the four projections (`FP8_LINEARS`) are
    returned dequantized to BF16 (`bf16_linears`), else as `Fp8W`. BF16 weights stay BF16.
    """
    from glmflash.reference.config import TextConfig

    _check_cfg(TextConfig.from_model_dir(ck.model_dir))
    assert NUM_HEADS % tp == 0
    Hl = NUM_HEADS // tp
    h0 = rank * Hl
    p = f"layers.{layer}.self_attn."
    ip = p + "indexer."
    kv_b = load(ck, p + "kv_b_proj.weight").view(NUM_HEADS, QK_DIM + V_DIM, KV_LORA)[h0:h0 + Hl]
    w = {
        "q_a": load(ck, p + "q_a_proj.weight"),
        "q_a_norm": load(ck, p + "q_a_layernorm.weight"),
        "q_b": load(ck, p + "q_b_proj.weight", rows=slice(h0 * QK_DIM, (h0 + Hl) * QK_DIM)),
        "kv_a": load(ck, p + "kv_a_proj_with_mqa.weight"),
        "kv_a_norm": load(ck, p + "kv_a_layernorm.weight"),
        "w_uk": kv_b[:, :QK_DIM].contiguous(),  # [Hl, 256, 512]
        "w_uv": kv_b[:, QK_DIM:].contiguous(),  # [Hl, 256, 512]
        "o": load(ck, p + "o_proj.weight", cols=slice(h0 * V_DIM, (h0 + Hl) * V_DIM)),
        # indexer (replicated)
        "idx_wq": load(ck, ip + "wq_b.weight"),  # [4096, 1536]
        "idx_kg": torch.cat([load(ck, ip + "wk.weight"), load(ck, ip + "index_kpool_compress_gate")], 0),  # [256, 4096]
        "idx_wp": load(ck, ip + "weights_proj.weight"),  # [32, 4096]
        "idx_kn_w": load(ck, ip + "k_norm.weight"),
        "idx_kn_b": load(ck, ip + "k_norm.bias"),
        "idx_ape": load(ck, ip + "index_kpool_compress_ape").float(),  # [4, 128]
    }
    for n in ("q_a_norm", "kv_a_norm", "idx_kn_w", "idx_kn_b", "w_uk", "w_uv", "idx_wq", "idx_kg", "idx_wp"):
        assert w[n].dtype == torch.bfloat16, (n, w[n].dtype)
    assert not ck.has(ip + "wk.bias"), "indexer wk bias not handled"
    return bf16_linears(w) if DSA_BF16_WEIGHTS else w


def new_cache(S: int, Cmax: int, device=None, pooled: bool = False) -> dict:
    """Zeroed per-layer caches {lat [S,Cmax,512], ik [S,Cmax,128], ig [S,Cmax,128]} bf16 (+ the pooled-key cache
    pk [S,Cmax/4,128] when `pooled`: `new_pk`, bf16 under PK_BF16)."""
    z = lambda d: torch.zeros(S, Cmax, d, dtype=torch.bfloat16, device=device)  # noqa: E731
    out = {"lat": z(KV_LORA), "ik": z(IDX_DIM), "ig": z(IDX_DIM)}
    if pooled:
        out["pk"] = new_pk(S, Cmax, device)
    return out


PK_BF16 = True  # plan 6: the pooled-key cache is bf16 (each pooled key, an fp32 mean of 4 bf16 ik rows, rounded once
#   when stored) and the decode indexer runs on bf16 operands (q_idx rounded once to bf16, fp32 PSUM sums, fp32 scores,
#   the exact top-512 of them: `dsa_front_nki.dsa_front_tkg_b16`); False: the fp32 cache and fp32 front (round 14).
#   Every path follows the cache's dtype; prefill recomputes its pooled keys in fp32 and is unchanged.


_PK_DTYPES = (torch.float32, torch.bfloat16)


def pk_dtype() -> torch.dtype:
    """The pooled-key cache's dtype (PK_BF16)."""
    return torch.bfloat16 if PK_BF16 else torch.float32


def new_pk(S: int, Cmax: int, device=None) -> torch.Tensor:
    """Zeroed pooled-key cache [S, Cmax/4, 128] (one per DSA layer): bf16 under PK_BF16 (plan 6), else fp32."""
    assert Cmax % KPOOL == 0, Cmax
    return torch.zeros(S, Cmax // KPOOL, IDX_DIM, dtype=pk_dtype(), device=device)


# ----------------------------------------------------------------------------- pieces
def _rms(x, w):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + RMS_EPS)
    return w.to(x.dtype) * xf.to(x.dtype)


def _layer_norm(x, w, b):
    xf = x.float()
    mu = xf.mean(-1, keepdim=True)
    var = (xf - mu).pow(2).mean(-1, keepdim=True)
    return ((xf - mu) * torch.rsqrt(var + LN_EPS) * w.float() + b.float()).to(x.dtype)


def project(x2, w, idx_rows=None):
    """x2 [N, 4096] bf16 -> q [N, Hl, 256], latent [N, 512], q_idx [N, 32, 128], ik [N, 128], ig [N, 128] (bf16),
    wts [N, 32] fp32 (weights_proj * 32^-0.5). idx_rows (plan 17, arm "AB"): int32 [n] rows: q_idx is projected for
    those rows only ([n, 32, 128])."""
    N = x2.shape[0]
    q_resid = _rms(lin(x2, w["q_a"]), w["q_a_norm"])
    q = lin(q_resid, w["q_b"]).view(N, -1, QK_DIM)
    latent = _rms(lin(x2, w["kv_a"]), w["kv_a_norm"])
    qr = q_resid if idx_rows is None else q_resid.index_select(0, idx_rows)
    q_idx = F.linear(qr, w["idx_wq"]).view(qr.shape[0], IDX_HEADS, IDX_DIM)
    kg = F.linear(x2, w["idx_kg"])
    ik = _layer_norm(kg[:, :IDX_DIM], w["idx_kn_w"], w["idx_kn_b"])
    ig = kg[:, IDX_DIM:]
    wts = F.linear(x2.float(), w["idx_wp"].float()) * (IDX_HEADS ** -0.5)
    return q, latent, q_idx, ik, ig, wts


def cache_write(cache, slots, start, n_valid, vals):
    """cache [S, Cmax, D] (in place), slots/start/n_valid [B] int32, vals [B, T, D].

    Row t of group b goes to [slots[b], start[b]+t] if t < n_valid[b], else to scratch slot 0 (position clamped
    into range). Written as one 2-index index_put on the cache tensor itself (no views)."""
    B, T, D = vals.shape
    Cmax = cache.shape[1]
    t = torch.arange(T, device=vals.device, dtype=torch.int32)
    pos = (start[:, None] + t[None, :]).clamp(0, Cmax - 1)
    ws = torch.where(t[None, :] < n_valid[:, None], slots[:, None], torch.zeros_like(pos))
    cache[ws.reshape(-1).long(), pos.reshape(-1).long()] = vals.reshape(B * T, D).to(cache.dtype)
    return cache


def read_ctx(cache, slots, C: int):
    """cache[slots, :C] -> [B, C, D]. Gather the slots first, then slice: `cache[:, :C][slots]` makes the compiler
    copy the [S, C] slice of EVERY slot (decode B=64, C=4096: 0.42 ms at S=65 -> 9.6 ms at S=260, Cmax=16384);
    this form is flat in S and Cmax (dsa.md)."""
    return cache[slots.long()][:, :C]


def own_pool_keys(ik, ig, ws, pos, ape):
    """Decode: the pooled key of each row's own pool j = pos // 4 from its 4 cache tokens ik/ig[ws, 4j:4j+4] (read
    after the step's token write) -> (j [B] int64, pooled [B, 128] fp32). `pool_keys` on the 4 tokens: the same
    expression as the recomputation over the context. The pool is complete (and final) when pos % 4 == 3."""
    B = pos.shape[0]
    j = (pos // KPOOL).clamp(0, ik.shape[1] // KPOOL - 1).long()  # [B]
    tok = j[:, None] * KPOOL + torch.arange(KPOOL, device=pos.device, dtype=torch.long)[None, :]  # [B, 4]
    sl = ws.long()[:, None]
    return j, pool_keys(ik[sl, tok], ig[sl, tok], ape).view(B, IDX_DIM)


def pk_write(pk, ws, j, vals):
    """pk [S, Cmax/4, 128] (in place) <- vals [B, n, 128] at pools j [B, n] of slots ws [B]: one 2-index put on the
    region input itself (as `cache_write`)."""
    B, n, D = vals.shape
    pk[ws.long()[:, None].expand(B, n).reshape(-1), j.reshape(-1).long()] = vals.reshape(B * n, D).to(pk.dtype)
    return pk


def pool_keys(ik_ctx, ig_ctx, ape):
    """[B, C, 128] bf16 x2, ape [4, 128] -> pooled keys [B, C/4, 128] fp32: per channel softmax over the pool's 4
    tokens of (gate + ape), weighted sum of the keys (unrolled over the 4 tokens: ~20% faster than softmax(dim=2))."""
    B, C, D = ik_ctx.shape
    kk = ik_ctx.view(B, C // KPOOL, KPOOL, D)
    lg = ig_ctx.view(B, C // KPOOL, KPOOL, D)
    ape = ape.float()
    lgs = [lg[:, :, i].float() + ape[i] for i in range(KPOOL)]
    mx = torch.maximum(torch.maximum(lgs[0], lgs[1]), torch.maximum(lgs[2], lgs[3]))
    e = [torch.exp(v - mx) for v in lgs]
    den = (e[0] + e[1]) + (e[2] + e[3])
    num = (e[0] * kk[:, :, 0].float() + e[1] * kk[:, :, 1].float()) + (e[2] * kk[:, :, 2].float() + e[3] * kk[:, :, 3].float())
    return num / den


def score_operands(q_idx, wts, i: int, j: int, bf16: bool = False):
    """The fp32 operands `scores` feeds its matmul for the token rows [i, j) of q_idx [B, T, 32, 128] / wts [B, T, 32]:
    (q_idx[:, i:j].reshape(B, (j - i) * 32, 128).float(), wts[:, i:j]). Round 14: the NKI decode front takes exactly
    these (T == 1: q [B, 32, 128], wts [B, 1, 32]), so whatever rounding neuronx-cc keeps on the F.linear output q_idx
    (an upcast GEMM output may stay fp32, NOTES.md round 10) both fronts see; no re-rounding in between.
    Plan 6 (bf16=True, a bf16 pooled-key cache): q is rounded once to bf16 and returned bf16 (the bf16 front's operand;
    `scores` upcasts it: exact)."""
    B, _, H, D = q_idx.shape
    q = q_idx[:, i:j].reshape(B, (j - i) * H, D)
    return (q.to(torch.bfloat16) if bf16 else q.float()), wts[:, i:j]


def scores(q_idx, wts, pk):
    """q_idx [B, T, 32, 128] bf16, wts [B, T, 32] fp32, pk [B, P, 128] fp32 -> [B, T, P] fp32 (row chunked).
    Plan 6: a bf16 pk (the bf16 pooled-key cache) scores with bf16 operands: q rounded once to bf16, both upcast
    (exact), fp32 products and sums (`dsa_front_tkg_b16`'s numerics)."""
    B, T, H, D = q_idx.shape
    P = pk.shape[1]
    bf16 = pk.dtype == torch.bfloat16
    rows = max(1, min(T, SCORE_CHUNK_BYTES // (H * P * 4 * B)))
    pkt = pk.transpose(1, 2).float()
    out = []
    for i in range(0, T, rows):
        j = min(T, i + rows)
        qf, wf = score_operands(q_idx, wts, i, j, bf16)
        s = torch.matmul(qf.float(), pkt)  # [B, r*H, P]
        s = F.relu(s * (IDX_DIM ** -0.5)).view(B, j - i, H, P)
        out.append((s * wf[..., None]).sum(2))
    return out[0] if len(out) == 1 else torch.cat(out, 1)


def _order_key(s):
    """fp32 -> int32 with the same total order (-0.0 < +0.0; no NaNs here)."""
    i = s.view(torch.int32)
    return torch.where(i < 0, i ^ 0x7FFFFFFF, i)


def _key_f32(k):
    """Inverse of `_order_key`: int32 order key -> fp32."""
    return torch.where(k < 0, k ^ 0x7FFFFFFF, k).view(torch.float32)


def _kth_radix(vals, k: int, bits: int = 1):
    """vals fp32 [..., P] (no NaN, no -0.0) -> the exact k-th largest value [...].

    Radix select over the 32-bit order key: lo = largest key with count(vals >= key) >= k, found sign first and
    then `bits` key bits per pass (2^bits - 1 candidate thresholds counted per pass; bits=1 is binary lifting with
    31 passes, bits=4 needs 8 passes of 15 counts: fewer sequential steps for small row counts, more work for many
    rows). The counts compare fp32 values against each candidate's fp32 image (5x faster on device than comparing
    int32 keys; identical because the key order is the fp32 order once -0.0 is canonicalised). Candidates below
    -FLT_MAX map to NaN and count 0; they are only reached when the answer is -inf (a row with < k finite values),
    which callers override."""
    big = (vals >= 0).to(torch.float32).sum(-1) >= k
    lo = torch.where(big, torch.zeros_like(big, dtype=torch.int32), torch.full_like(big, _INT_MIN, dtype=torch.int32))
    hi = 31  # key bits [0, 31) remain below the sign
    while hi > 0:
        m = min(bits, hi)
        sh = hi - m
        if m == 1:
            cand = lo + (1 << sh)
            c = (vals >= _key_f32(cand)[..., None]).to(torch.float32).sum(-1)
            lo = torch.where(c >= k, cand, lo)
        else:
            steps = torch.arange(1, 1 << m, device=vals.device, dtype=torch.int32) << sh  # [2^m - 1]
            thr = _key_f32(lo[..., None] + steps)  # [..., 2^m - 1]
            c = (vals[..., None, :] >= thr[..., None]).to(torch.float32).sum(-1)  # [..., 2^m - 1]
            digit = (c >= k).to(torch.float32).sum(-1).to(torch.int32)  # counts fall with the threshold
            lo = lo + (digit << sh)
        hi = sh
    return _key_f32(lo)


def _topk_exact(vals, k: int, kth):
    """Exact stable top-k membership of `vals` [..., P] given its k-th largest value `kth` [...]: everything above
    kth, plus the first (lowest index) `k - #above` entries equal to kth (fp32 arithmetic: faster than bool/int32
    on device; counts <= P are exact in fp32)."""
    kk = kth[..., None]
    gt = (vals > kk).to(torch.float32)
    eq = (vals == kk).to(torch.float32)
    need = k - gt.sum(-1, keepdim=True)
    rank = torch.cumsum(eq, dim=-1)
    return (gt + eq * (rank <= need).to(torch.float32)) > 0


def select_pools(sc, pos, method: str = "radix"):
    """sc [B, T, P] fp32, pos [B, T] int32 absolute positions -> pool mask [B, T, P] bool (exact reference rule:
    all visible pools if <= 512 are visible, else the top-512 with ties to the lower pool index)."""
    P = sc.shape[-1]
    j = torch.arange(P, device=sc.device, dtype=torch.int32)
    nvis = (pos + 1) // KPOOL
    visible = j < nvis[..., None]
    if P <= TOPK_POOLS:  # static: no row can see more than 512 pools
        return visible
    sc = torch.where(sc == 0, torch.zeros_like(sc), sc)  # -0.0 -> +0.0 (the reference's sort treats them equal)
    vals = torch.where(visible, sc, torch.full_like(sc, float("-inf")))
    if method == "topk":
        kth = torch.topk(vals, TOPK_POOLS, dim=-1).values[..., -1]
    elif method == "radix":
        rows = vals.numel() // P
        kth = _kth_radix(vals, TOPK_POOLS, bits=RADIX_BITS_SMALL if rows <= RADIX_SMALL_ROWS else 1)
    else:
        raise ValueError(method)
    top = _topk_exact(vals, TOPK_POOLS, kth)
    return visible & (top | (nvis <= TOPK_POOLS)[..., None])


def token_mask(poolsel, pos, C: int):
    """pool mask [B, T, C/4] -> token mask [B, T, C] (selected pools x4 | causal tail of the open pool)."""
    B, T, P = poolsel.shape
    s = torch.arange(C, device=poolsel.device, dtype=torch.int32)
    tail0 = (pos + 1) // KPOOL * KPOOL
    tail = (s >= tail0[..., None]) & (s <= pos[..., None])
    return poolsel[..., None].expand(B, T, P, KPOOL).reshape(B, T, C) | tail


def mla_attention(q, w, lat_ctx, tmask):
    """Absorbed MLA. q [B, T, Hl, 256] bf16, lat_ctx [B, C, 512] bf16, tmask [B, T, C] bool -> [B, T, Hl, 256]."""
    B, T, Hl, _ = q.shape
    C = lat_ctx.shape[1]
    q_lat = torch.einsum("bthd,hdr->bthr", q, w["w_uk"]) * SCALE  # [B, T, Hl, 512] bf16 (scale exact)
    rows = max(1, min(T, ATTN_CHUNK_BYTES // (B * Hl * C * 4)))
    latT = lat_ctx.transpose(1, 2)
    outs = []
    for i in range(0, T, rows):
        j = min(T, i + rows)
        lg = torch.matmul(q_lat[:, i:j].reshape(B, (j - i) * Hl, KV_LORA), latT).float().view(B, j - i, Hl, C)
        lg = torch.where(tmask[:, i:j, None, :], lg, torch.full_like(lg, _NEG))
        p = torch.softmax(lg, dim=-1).to(lat_ctx.dtype).view(B, (j - i) * Hl, C)
        outs.append(torch.matmul(p, lat_ctx).view(B, j - i, Hl, KV_LORA))
    o_lat = outs[0] if len(outs) == 1 else torch.cat(outs, 1)
    return torch.einsum("bthr,hvr->bthv", o_lat, w["w_uv"])


def sparse_pools(poolsel):
    """pool mask [B, T, P] (<= 512 per row) -> (idx [B, T, K] int64 selected pool ids, valid [B, T, K] bool), K =
    min(512, P). Compaction by torch.topk over distinct keys P - j (exact; order is irrelevant downstream)."""
    P = poolsel.shape[-1]
    K = min(TOPK_POOLS, P)
    j = torch.arange(P, device=poolsel.device, dtype=torch.float32)
    v, idx = torch.topk(torch.where(poolsel, P - j, torch.zeros_like(j)), K, dim=-1)
    valid = v > 0
    return torch.where(valid, idx, torch.zeros_like(idx)), valid


def mla_attention_sparse(q, w, lat, slots, poolsel, pos, C: int):
    """Absorbed MLA over the gathered selection: per row the <= 512 selected pools (4 tokens = one 4 KiB row of
    `lat` viewed as [S, Cmax/4, 2048]) + the open pool's causal tail. q [B, T, Hl, 256]; lat the full cache
    [S, Cmax, 512]; poolsel [B, T, C/4]; pos [B, T]. Same math as `mla_attention` with token_mask."""
    B, T, Hl, _ = q.shape
    S, Cmax, R = lat.shape
    lat4 = lat.view(S, Cmax // KPOOL, KPOOL * R)
    idx, valid = sparse_pools(poolsel)  # [B, T, K]
    K = idx.shape[-1]
    sl = slots.long()[:, None, None]
    sel = lat4[sl, idx]  # [B, T, K, 4*R]
    op = ((pos + 1) // KPOOL).clamp_max(Cmax // KPOOL - 1).long()  # open pool
    tail = lat4[slots.long()[:, None], op]  # [B, T, 4*R]
    keys = torch.cat([sel.view(B, T, K * KPOOL, R), tail.view(B, T, KPOOL, R)], 2)  # [B, T, 4K+4, R]
    i4 = torch.arange(KPOOL, device=q.device, dtype=torch.int32)
    tmask = torch.cat([valid[..., None].expand(B, T, K, KPOOL).reshape(B, T, K * KPOOL),
                       i4 < ((pos + 1) % KPOOL)[..., None]], -1)  # [B, T, 4K+4]
    q_lat = torch.einsum("bthd,hdr->bthr", q, w["w_uk"]) * SCALE
    kf = keys.view(B * T, -1, R)
    lg = torch.matmul(q_lat.reshape(B * T, Hl, R), kf.transpose(1, 2)).float().view(B, T, Hl, -1)
    lg = torch.where(tmask[:, :, None, :], lg, torch.full_like(lg, _NEG))
    p = torch.softmax(lg, dim=-1).to(lat.dtype).view(B * T, Hl, -1)
    o_lat = torch.matmul(p, kf).view(B, T, Hl, R)
    return torch.einsum("bthr,hvr->bthv", o_lat, w["w_uv"])


# ----------------------------------------------------------------------------- sparse decode (round 8)
DECODE_PROGS = 2  # LNC2 programs of the decode kernel and of the compaction
DECODE_MAX_ROWS = 32  # rows of one kernel call ((B / 2) * Hl <= 128 at tp 8); larger B is split into static chunks
DECODE_TILES = TOPK_POOLS // 128  # 128-pool tiles of a row's selection (the kernel's gathers)


def _make_decode_kernels():
    """(the sparse decode attention kernel, the nkilib compaction) as `wrap_nki` callers, built at import time (defining
    an nki.jit kernel while dynamo traces fails); (None, None) on a CPU-only host without nki / nkilib /
    libtorch_neuronx_lite (the decode path then raises: there is no fallback)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from nkilib.core.subkernels.find_nonzero_indices import find_nonzero_indices

        from .dsa_decode_nki import dsa_decode_tkg
    except ImportError:
        return None, None
    return wrap_nki(nki.jit(dsa_decode_tkg)), wrap_nki(find_nonzero_indices)


_DECODE_ATTN, _NONZERO = _make_decode_kernels()
_DECODE_ATTN_OVERRIDE = None  # test hook: a callable taking the kernel's arguments (see use_decode_kernel)


def use_decode_kernel(fn):
    """Route `mla_attention_decode` to `fn(q_lat, lat_rows, idxT, orow, bias) -> o_lat [B, Hl, 512] bf16` (tests: a
    CPU-simulated or faulty kernel); None restores the NKI kernel. Returns the previous override."""
    global _DECODE_ATTN_OVERRIDE
    prev, _DECODE_ATTN_OVERRIDE = _DECODE_ATTN_OVERRIDE, fn
    return prev


def _make_front_kernel(name: str = "dsa_front_tkg"):
    """The NKI decode front (round 14, `dsa_front_nki.dsa_front_tkg`; plan 6: `name` = the bf16 entry
    `dsa_front_tkg_b16`) as a `wrap_nki` caller, built at import time; None
    on a CPU-only host without nki / libtorch_neuronx_lite (front "nki" then raises: there is no fallback)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import dsa_front_nki
    except ImportError:
        return None
    return wrap_nki(nki.jit(getattr(dsa_front_nki, name)))


_FRONT = _make_front_kernel()  # fp32 pk (the round-14 front, PK_BF16 False)
_FRONT_B16 = _make_front_kernel("dsa_front_tkg_b16")  # plan 6: bf16 pk and q
_FRONT_OVERRIDE = None  # test hook: a callable taking the front kernel's arguments (see use_front_kernel)


def use_front_kernel(fn):
    """Route the NKI decode front to `fn(q, wts, pk_rows, slots, pos, n_pools=P, debug=0|1) -> (idxT, orow, bias)` (+
    (scores [B, P] fp32, sel [B, P] fp32) when debug) (tests: a CPU-simulated or faulty kernel); None restores the NKI
    kernel. Returns the previous override."""
    global _FRONT_OVERRIDE
    prev, _FRONT_OVERRIDE = _FRONT_OVERRIDE, fn
    return prev


def _front(qf, wf, pk_rows, slots, pos, n_pools: int, debug: bool):
    if _FRONT_OVERRIDE is not None:
        return _FRONT_OVERRIDE(qf, wf, pk_rows, slots, pos, n_pools=n_pools, debug=int(debug))
    kern = _FRONT_B16 if pk_rows.dtype == torch.bfloat16 else _FRONT  # plan 6: the cache's dtype picks the entry
    if kern is None:
        raise RuntimeError("the NKI decode front needs nki / libtorch_neuronx_lite (not importable)")
    return kern[DECODE_PROGS](qf, wf, pk_rows, slots, pos, n_pools=n_pools, debug=int(debug))


def compact_pools(poolsel):
    """Pool mask [B, P] bool (<= 512 per row) -> (sel [B, 512] int32 selected pool ids in ascending order, -1 after the
    row's last one; n_sel [B] int32). nkilib `find_nonzero_indices` (GpSimd nonzero_with_count; the subkernel the
    prefill MoE mapping runs) on the [P, B] float mask, called as prefill calls it (col_start_id 0, n_cols, one chunk);
    P is padded to a multiple of 128 and B to an even count with zero (unselected) entries."""
    if _NONZERO is None:
        raise RuntimeError("compact_pools needs nkilib find_nonzero_indices (nki / libtorch_neuronx_lite missing)")
    B, P = poolsel.shape
    Pp, Be = -(-P // 128) * 128, B + B % 2
    mask = poolsel.t().to(torch.float32).contiguous()  # [P, B]
    if (Pp, Be) != (P, B):
        mask = F.pad(mask, (0, Be - B, 0, Pp - P))
    zero = torch.zeros(1, dtype=torch.int32, device=poolsel.device)
    idx, cnt = _NONZERO[DECODE_PROGS](input_tensor=mask, col_start_id=zero, n_cols=Be, chunk_size=Pp)
    sel = idx[:B, :min(Pp, TOPK_POOLS)]
    if sel.shape[1] < TOPK_POOLS:
        sel = F.pad(sel, (0, TOPK_POOLS - sel.shape[1]), value=-1)
    return sel, cnt[:B]


def decode_kernel_args(q_lat, lat, slots, sel, pos):
    """The decode kernel's inputs for q_lat [B, Hl, 512] bf16 (scaled), the post-write cache lat [S, Cmax, 512], slots /
    pos [B] int32 and the compacted selection sel [B, 512] (`compact_pools`; B even, (B / 2) * Hl <= 128):

        q_lat     [B, Hl, 512] bf16
        lat_rows  [S * Cmax/4, 2048] bf16   lat.view(...): the cache itself (no copy)
        idxT      [128, B * 4] int32        idxT[p, 4 b + g] = slot_b * Cmax/4 + sel[b, 128 g + p], an entry past the
                                            row's selection -> slot_b * Cmax/4 (pool 0 of the row's slot: a valid row)
        orow      [1, B] int32              slot_b * Cmax/4 + min((pos_b + 1) // 4, Cmax/4 - 1): the open pool
        bias      [128, B * 5] fp32         0 (key kept) / -1e30 (dropped): [p, 5 b + g] entry 128 g + p selected;
                                            [p, 5 b + 4] tail partition p = 4 b' + i kept iff b' is row b's index in
                                            its program (b mod B / 2) and i < (pos_b + 1) % 4
    Every gathered row id is clamped into [0, S * Cmax/4) (the kernel's DMAs run with oob_mode error). Bookkeeping in
    fp32 (exact: every value < 2^24; integer compares are slow on device, moe.md)."""
    B = q_lat.shape[0]
    S, Cmax, R = lat.shape
    P4 = Cmax // KPOOL
    f32 = torch.float32
    dev = q_lat.device
    last = float(S * P4 - 1)
    base = slots.to(f32) * P4  # [B]
    self_ = sel.to(f32)
    rows = torch.where(self_ >= 0, base[:, None] + self_, base[:, None]).clamp(0.0, last)  # [B, 512]
    idxT = rows.view(B, DECODE_TILES, 128).permute(2, 0, 1).reshape(128, B * DECODE_TILES).to(torch.int32)
    posf = pos.to(f32)
    opool = torch.floor((posf + 1) / KPOOL).clamp(0.0, P4 - 1.0)
    orow = (base + opool).clamp(0.0, last).to(torch.int32).view(1, B)
    neg = torch.full((), _NEG, dtype=f32, device=dev)
    zero = torch.zeros((), dtype=f32, device=dev)
    keep = torch.where(self_ >= 0, zero, neg).view(B, DECODE_TILES, 128).permute(2, 0, 1)  # [128, B, 4]
    cnt = (posf + 1) - KPOOL * torch.floor((posf + 1) / KPOOL)  # (pos + 1) % 4, the open pool's visible tokens
    Bp = B // DECODE_PROGS
    pp = torch.arange(128, device=dev, dtype=f32)[:, None]  # tail partition 4 b' + i
    owner = torch.floor(pp / KPOOL)  # b'
    tok = pp - KPOOL * owner  # i
    local = (torch.arange(B, device=dev, dtype=f32) % Bp)[None, :]
    tail = torch.where((owner == local) & (tok < cnt[None, :]) & (pp < KPOOL * Bp), zero, neg)  # [128, B]
    bias = torch.cat([keep, tail.unsqueeze(-1)], 2).reshape(128, B * (DECODE_TILES + 1))
    return (q_lat.contiguous(), lat.view(S * P4, KPOOL * R), idxT.contiguous(), orow, bias.contiguous())


def _decode_attn(q_lat, lat, slots, sel, pos):
    args = decode_kernel_args(q_lat, lat, slots, sel, pos)
    if _DECODE_ATTN_OVERRIDE is not None:
        return _DECODE_ATTN_OVERRIDE(*args)
    if _DECODE_ATTN is None:
        raise RuntimeError("mla_attention_decode needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    return _DECODE_ATTN[DECODE_PROGS](*args)


def mla_attention_decode(q, w, lat, slots, poolsel, pos):
    """Decode (T == 1) absorbed MLA over each row's selection (round 8 default): q [B, 1, Hl, 256] bf16, lat the
    post-write cache [S, Cmax, 512], slots [B] int32, poolsel [B, 1, P] bool (`select_pools`), pos [B, 1] int32 ->
    [B, 1, Hl, 256]. q_lat = (q @ W_uk) * 1/16 (bf16, as `mla_attention`); the selection is compacted (`compact_pools`)
    and the NKI kernel attends over the selected pools x4 + the open pool's tokens <= pos (fp32 statistics, P in
    bf16, o_lat normalised in fp32 and rounded once); o_lat @ W_uv^T. An odd B gets one padded row (slot 0, pos 0); B
    above DECODE_MAX_ROWS runs in static chunks of DECODE_MAX_ROWS rows."""
    B, T, Hl, _ = q.shape
    assert T == 1, "mla_attention_decode is the decode (T == 1) path"
    q_lat = torch.einsum("bhd,hdr->bhr", q.view(B, Hl, QK_DIM), w["w_uk"]) * SCALE  # [B, Hl, 512] bf16
    p1 = pos.view(B)
    sel, _ = compact_pools(poolsel.view(B, -1))
    if B % 2:
        q_lat = torch.cat([q_lat, q_lat.new_zeros(1, Hl, KV_LORA)])
        slots, p1 = F.pad(slots, (0, 1)), F.pad(p1, (0, 1))
        sel = torch.cat([sel, sel.new_full((1, TOPK_POOLS), -1)])
    outs = []
    for i in range(0, q_lat.shape[0], DECODE_MAX_ROWS):
        j = min(q_lat.shape[0], i + DECODE_MAX_ROWS)
        outs.append(_decode_attn(q_lat[i:j], lat, slots[i:j], sel[i:j], p1[i:j]))
    o_lat = (outs[0] if len(outs) == 1 else torch.cat(outs))[:B]
    return torch.einsum("bhr,hvr->bhv", o_lat, w["w_uv"]).view(B, 1, Hl, V_DIM)


def mla_attention_decode_front(q, w, lat, pk, slots, pos, qf, wf, C: int, debug: bool = False, kernel=None):
    """Decode (T == 1) with the NKI front (round 14 default): q [B, 1, Hl, 256] bf16, lat / pk the post-write caches
    [S, Cmax, 512] / [S, Cmax/4, 128], slots / pos [B] int32, qf [B, 32, 128] / wf [B, 1, 32] fp32 (`score_operands`), C
    the static context bucket -> (o [B, 1, Hl, 256], (scores [B, C/4] fp32, sel [B, C/4] fp32) or None).
    Per chunk of <= DECODE_MAX_ROWS rows the front kernel `dsa_front_nki.dsa_front_tkg` (pk read, scores, exact top-512,
    compaction) builds round 8's attention arguments (idxT, orow, bias) on device and `dsa_decode_nki.dsa_decode_tkg`
    attends: no torch scores, selection, compaction or bookkeeping between `project` and the attention kernel. The same
    q_lat / W_uv math as `mla_attention_decode`; an odd B gets one padded row (slot 0, pos 0, zero operands) and B above
    DECODE_MAX_ROWS runs in static chunks, as there. kernel (C2 / C4 plan 1): another `wrap_nki` caller with the
    attention kernel's signature (`dsa_decode_iso.kernel()`, the row-position-independent variant), else the
    production kernel."""
    B, T, Hl, _ = q.shape
    assert T == 1, "mla_attention_decode_front is the decode (T == 1) path"
    q_lat = torch.einsum("bhd,hdr->bhr", q.view(B, Hl, QK_DIM), w["w_uk"]) * SCALE  # [B, Hl, 512] bf16
    p1 = pos.view(B)
    qf, wf = qf.view(B, IDX_HEADS, IDX_DIM), wf.view(B, IDX_HEADS)
    if B % 2:
        q_lat = torch.cat([q_lat, q_lat.new_zeros(1, Hl, KV_LORA)])
        slots, p1 = F.pad(slots, (0, 1)), F.pad(p1, (0, 1))
        qf, wf = torch.cat([qf, qf.new_zeros(1, IDX_HEADS, IDX_DIM)]), torch.cat([wf, wf.new_zeros(1, IDX_HEADS)])
    S, Cmax, R = lat.shape
    lat_rows = lat.view(S * (Cmax // KPOOL), KPOOL * R)  # the caches themselves (no copy)
    pk_rows = pk.view(pk.shape[0], pk.shape[1] * IDX_DIM)
    outs, dbg = [], []
    for i in range(0, q_lat.shape[0], DECODE_MAX_ROWS):
        j = min(q_lat.shape[0], i + DECODE_MAX_ROWS)
        res = _front(qf[i:j], wf[i:j], pk_rows, slots[i:j], p1[i:j], C // KPOOL, debug)
        idxT, orow, bias = res[0], res[1], res[2]
        args = (q_lat[i:j].contiguous(), lat_rows, idxT, orow, bias)
        if _DECODE_ATTN_OVERRIDE is not None:
            outs.append(_DECODE_ATTN_OVERRIDE(*args))
        elif kernel is not None:
            outs.append(kernel[DECODE_PROGS](*args))
        elif _DECODE_ATTN is None:
            raise RuntimeError("mla_attention_decode needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
        else:
            outs.append(_DECODE_ATTN[DECODE_PROGS](*args))
        if debug:
            dbg.append(res[3:5])
    o_lat = (outs[0] if len(outs) == 1 else torch.cat(outs))[:B]
    o = torch.einsum("bhr,hvr->bhv", o_lat, w["w_uv"]).view(B, 1, Hl, V_DIM)
    if not debug:
        return o, None
    cat = lambda k: (dbg[0][k] if len(dbg) == 1 else torch.cat([d[k] for d in dbg]))[:B]  # noqa: E731
    return o, (cat(0), cat(1))


# ----------------------------------------------------------------------------- NKI prefill attention (plan 6)
PREFILL_PROGS = 2  # LNC2 programs of the prefill attention kernel
PREFILL_VEC_BIAS = 1  # dsa_prefill_attn's vec_bias: 1 = VectorE adds the bias (perf-sim 4.43 vs 4.89 ms at C 8192)
PREFILL_SELECT = "torch"  # the prefill selection under attn "nki_prefill": "torch" (`select_pools` + `token_bias`,
#   default: j75 measured the whole op at 18.46 ms vs 23.91 ms with "nki" at T 4096 / C 8192, although the kernel alone
#   is 1.98 vs 7.09 ms) | "nki" (`prefill_select_bias`, one kernel from the scores to the token bias, the same bias)


def _make_prefill_kernel(name: str = "dsa_prefill_attn"):
    """The NKI prefill attention (plan 6, `dsa_prefill_nki.<name>`) as a `wrap_nki` caller, built at import time; None
    on a CPU-only host without nki / libtorch_neuronx_lite (attn "nki" at T > 1 then raises)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from . import dsa_prefill_nki
    except ImportError:
        return None
    return wrap_nki(nki.jit(getattr(dsa_prefill_nki, name)))


_PREFILL_ATTN = _make_prefill_kernel()
_PREFILL_ATTN_POOLED = _make_prefill_kernel("dsa_prefill_attn_pooled")  # iteration 2: the bias built in-kernel
PREFILL_POOLED = 1  # 1: pass the pool selection [T, C/4] + aux and let the kernel build the token bias (no [T, C]
#   token mask / bias in torch: j49 token_mask 2.96 ms at C 8192); 0: torch `token_bias` [T, C] (the j75 form)
_PREFILL_ATTN_OVERRIDE = None  # test hook: a callable taking the kernel's arguments (see use_prefill_kernel)


def _make_prefill_select():
    """The NKI prefill selection (plan 6, `dsa_prefill_nki.dsa_prefill_select`: exact top-512 + token bias) as a
    `wrap_nki` caller; None without nki / libtorch_neuronx_lite."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .dsa_prefill_nki import dsa_prefill_select
    except ImportError:
        return None
    return wrap_nki(nki.jit(dsa_prefill_select))


_PREFILL_SELECT = _make_prefill_select()
_PREFILL_SELECT_OVERRIDE = None  # test hook (see use_prefill_select)


def use_prefill_select(fn):
    """Route `prefill_select_bias` to `fn(sc, aux, n_ctx=C) -> bias [T, C] bf16`; None restores the NKI kernel."""
    global _PREFILL_SELECT_OVERRIDE
    prev, _PREFILL_SELECT_OVERRIDE = _PREFILL_SELECT_OVERRIDE, fn
    return prev


def prefill_select_aux(pos):
    """pos [B, T] int32 -> [B, T, 4] fp32: (nvis = (pos + 1) // 4, cnt = (pos + 1) % 4, nvis <= 512, 0), exact."""
    p1 = (pos + 1).to(torch.float32)
    nvis = torch.floor(p1 / KPOOL)
    cnt = p1 - KPOOL * nvis
    small = (nvis <= TOPK_POOLS).to(torch.float32)
    return torch.stack([nvis, cnt, small, torch.zeros_like(p1)], -1)


def prefill_select_pools(sc, pos, C: int):
    """The NKI prefill selection as the pool mask: sc [B, T, C/4] fp32, pos [B, T] -> [B, T, C/4] bf16 0 / 1, bitwise
    `select_pools(sc, pos)` (iteration 2: the input of `dsa_prefill_attn_pooled`)."""
    B, T, P = sc.shape
    aux = prefill_select_aux(pos)
    if _PREFILL_SELECT is None:
        raise RuntimeError("prefill_select_pools needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    outs = [_PREFILL_SELECT[PREFILL_PROGS](sc[b].contiguous(), aux[b].contiguous(), n_ctx=C, pooled_out=1)
            for b in range(B)]
    return torch.stack(outs) if B > 1 else outs[0].unsqueeze(0)


def prefill_select_bias(sc, pos, C: int):
    """The NKI prefill selection: sc [B, T, C/4] fp32 (`scores`), pos [B, T] -> bias [B, T, C] bf16, bitwise
    `token_bias(select_pools(sc, pos), pos, C)` (plan 6). One kernel call per row group."""
    B, T, P = sc.shape
    aux = prefill_select_aux(pos)
    outs = []
    for b in range(B):
        args = (sc[b].contiguous(), aux[b].contiguous())
        if _PREFILL_SELECT_OVERRIDE is not None:
            outs.append(_PREFILL_SELECT_OVERRIDE(*args, n_ctx=C))
        elif _PREFILL_SELECT is None:
            raise RuntimeError("prefill_select_bias needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
        else:
            outs.append(_PREFILL_SELECT[PREFILL_PROGS](*args, n_ctx=C))
    return torch.stack(outs) if B > 1 else outs[0].unsqueeze(0)


PREFILL_FRONT = "nki"  # plan 14: the prefill indexer front under attn "nki_prefill", select "radix": "nki" (default:
#   `prefill_front`, one kernel from the score operands to the pool mask: scores in SBUF, exact top-512, the visible
#   pool cap per 128-row block) | "torch" (the retained `scores` + `select_pools`, the control and the reference)


def _make_prefill_front():
    """The NKI prefill front (plan 14, `dsa_prefill_nki.dsa_prefill_front`) as a `wrap_nki` caller; None without nki /
    libtorch_neuronx_lite (PREFILL_FRONT "nki" then raises: there is no fallback)."""
    try:
        import nki
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        from .dsa_prefill_nki import dsa_prefill_front
    except ImportError:
        return None
    return wrap_nki(nki.jit(dsa_prefill_front))


_PREFILL_FRONT = _make_prefill_front()
_PREFILL_FRONT_OVERRIDE = None  # test hook (see use_prefill_front)


def use_prefill_front(fn):
    """Route `prefill_front` to `fn(qf, wf, pkc, aux, n_ctx=C, start_max=..., debug=0|1) -> sel [T, C/4] bf16` (+ scores
    [T, C/4] fp32 when debug) (tests: a CPU-simulated or faulty kernel); None restores the NKI kernel. Returns the
    previous override."""
    global _PREFILL_FRONT_OVERRIDE
    prev, _PREFILL_FRONT_OVERRIDE = _PREFILL_FRONT_OVERRIDE, fn
    return prev


def prefill_front(q_idx, wts, pkc, pos, C: int, start_max: int, debug: bool = False):
    """The prefill indexer front as one NKI kernel per row group (plan 14): q_idx [B, T, 32, 128], wts [B, T, 32] fp32,
    pkc [B, C/4, 128] fp32, pos [B, T] -> (sel [B, T, C/4] bf16 0 / 1, scores [B, T, C/4] fp32 or None). The kernel
    takes `score_operands` (the operands `scores` feeds its matmul) and returns the exact top-512 selection of its own
    fp32 scores (`select_pools` of them, bitwise); with debug also those scores (invisible pools above the row block's
    cap read 0)."""
    B, T = q_idx.shape[:2]
    qf, wf = score_operands(q_idx, wts, 0, T)
    aux = prefill_select_aux(pos)
    sels, scs = [], []
    for b in range(B):
        args = (qf[b].contiguous(), wf[b].contiguous(), pkc[b].contiguous(), aux[b].contiguous())
        kw = dict(n_ctx=C, start_max=start_max, debug=int(debug))
        if _PREFILL_FRONT_OVERRIDE is not None:
            r = _PREFILL_FRONT_OVERRIDE(*args, **kw)
        elif _PREFILL_FRONT is None:
            raise RuntimeError("prefill_front needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
        else:
            r = _PREFILL_FRONT[PREFILL_PROGS](*args, **kw)
        sels.append(r[0] if debug else r)
        if debug:
            scs.append(r[1])
    sel = torch.stack(sels) if B > 1 else sels[0].unsqueeze(0)
    sc = (torch.stack(scs) if B > 1 else scs[0].unsqueeze(0)) if debug else None
    return sel, sc


PREFILL_FRONT_SPLIT = True  # plan 17: with the fused front at prefill, when the caller passes `own_rows` and
#   `mask_gather` (the engine's DSA attention region), each TP rank runs the front on its own interleaved 128-row blocks
#   (`split_rows`) and the pool mask is all-gathered over the TP group (`prefill_front_split`); False: every rank runs
#   the front on all T rows (plan 14's region, the control)
PREFILL_SPLIT_ARM = "AB"  # "AB" (default): project idx_wq for the own rows only (`project(idx_rows=...)`): on device
#   (j40) the mask and the scores are bitwise plan 14's on every rank (the GEMM -> fp32 upcast stays fused, as in plan
#   14's graph) | "A": gather the own rows of the bf16 q_idx (the gather materialises q_idx in bf16, which plan 14's
#   fused fp32 operand never is: scores 1.7e-3 rel, masks of 2229 / 675 of 4096 rows differ at C 8192 / 4096 on j40)
PREFILL_SPLIT_U8 = 1  # 1: the mask leaves the kernel as uint8 and is gathered as bf16 pairs (half the bytes); 0: bf16
SPLIT_BLOCK = 128  # rows per interleaved block (the kernel's row block)


def split_ok(T: int, tp: int) -> bool:
    """Chunks the TP row split takes: T a multiple of tp 128-row blocks (every rank the same number of blocks)."""
    return tp > 1 and T % (SPLIT_BLOCK * tp) == 0


def split_rows(T: int, tp: int, rank: int) -> list[int]:
    """Plan 17: the chunk rows of TP rank `rank`: local block k is chunk block k * tp + rank (interleaved, so the causal
    work is balanced and the kernel's static bounds are rank-invariant), [T / tp] ascending."""
    assert split_ok(T, tp), (T, tp)
    return [(k * tp + rank) * SPLIT_BLOCK + i for k in range(T // (SPLIT_BLOCK * tp)) for i in range(SPLIT_BLOCK)]


def split_unpermute(g, tp: int):
    """The gathered per-rank rows [tp * n, ...] (rank, local block, row) -> chunk order [tp * n, ...] (block k * tp + r
    at k * tp + r): a copy."""
    n = g.shape[0] // tp
    nk = n // SPLIT_BLOCK
    rest = tuple(g.shape[1:])
    return g.view(tp, nk, SPLIT_BLOCK, *rest).transpose(0, 1).reshape(tp * n, *rest)


def prefill_front_split(q_idx, wts, pkc, pos, C: int, start_max: int, T: int, mask_gather, debug: bool = False):
    """Plan 17: this TP rank's share of the prefill front, then the TP all-gather. q_idx [1, n, 32, 128] / wts [1, n,
    32] / pos [1, n] of the rank's own rows (`split_rows` order, n = T / tp), pkc [1, C/4, 128] fp32; mask_gather(t
    [n, m]) -> [tp * n, m] (rank order) -> (sel [1, T, C/4] bf16 0 / 1 in chunk order, scores [1, T, C/4] fp32 or
    None). The kernel runs with slot_stride = tp (rank-invariant bounds) and returns the mask of the own rows, bitwise
    those rows of `prefill_front` on the whole chunk; the gather and the un-permute are copies."""
    n = q_idx.shape[1]
    tp = T // n
    assert tp * n == T and n % SPLIT_BLOCK == 0, (T, n)
    P = C // KPOOL
    qf, wf = score_operands(q_idx, wts, 0, n)
    aux = prefill_select_aux(pos)
    args = (qf[0].contiguous(), wf[0].contiguous(), pkc[0].contiguous(), aux[0].contiguous())
    u8 = int(PREFILL_SPLIT_U8)
    kw = dict(n_ctx=C, start_max=start_max, debug=int(debug), slot_stride=tp, u8=u8)
    if _PREFILL_FRONT_OVERRIDE is not None:
        r = _PREFILL_FRONT_OVERRIDE(*args, **kw)
    elif _PREFILL_FRONT is None:
        raise RuntimeError("prefill_front_split needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
    else:
        r = _PREFILL_FRONT[PREFILL_PROGS](*args, **kw)
    sel_own = r[0] if debug else r  # [n, P] uint8 | bf16
    if u8:  # gather the bytes as bf16 pairs (P even): a pure copy
        g = mask_gather(sel_own.view(torch.bfloat16)).view(torch.uint8)
    else:
        g = mask_gather(sel_own)
    sel = split_unpermute(g.view(T, P), tp)
    if u8:
        sel = sel.to(torch.bfloat16)
    sc = split_unpermute(mask_gather(r[1]).view(T, P), tp).unsqueeze(0) if debug else None
    return sel.unsqueeze(0), sc


def use_prefill_kernel(fn):
    """Route `mla_attention_prefill` to `fn(q_lat, latT, lat, bias, start_max=...) -> o_lat [T, Hl, 512] bf16` (tests:
    a CPU-simulated or faulty kernel); None restores the NKI kernel. Returns the previous override."""
    global _PREFILL_ATTN_OVERRIDE
    prev, _PREFILL_ATTN_OVERRIDE = _PREFILL_ATTN_OVERRIDE, fn
    return prev


def prefill_kernel_ok(T: int, C: int) -> bool:
    """Shapes the NKI prefill attention takes: T a multiple of 128 (> 1), C a multiple of 512."""
    return T > 1 and T % 128 == 0 and C % 512 == 0 and C >= T


def prefill_start_max(T: int, C: int, Cmax: int) -> int:
    """A static upper bound of a prefill chunk's start for the kernel's key-tile skipping: C - T below the largest
    bucket (the engine picks C >= start + T there: `EngineConfig.prefill_shape`), else C - 1 (at C == Cmax a chunk may
    run past C with padded rows; no skipping)."""
    return C - T if C < Cmax else C - 1


def token_bias(poolsel, pos, C: int):
    """pool mask [B, T, C/4] -> additive bias [B, T, C] bf16: 0 where `token_mask` keeps the token, -1e30 elsewhere."""
    tm = token_mask(poolsel, pos, C)
    zero = torch.zeros((), dtype=torch.bfloat16, device=poolsel.device)
    neg = torch.full((), _NEG, dtype=torch.bfloat16, device=poolsel.device)
    return torch.where(tm, zero, neg)


def prefill_kernel_args(q, w, lat, slots, poolsel, pos, C: int, bias=None):
    """The kernel's inputs per row group b: (q_lat [B, T, Hl, 512] bf16 (scaled, as `mla_attention`), latT [B, 512, C],
    lat_ctx [B, C, 512] (`read_ctx`), bias [B, T, C] bf16 (`token_bias`, unless given))."""
    q_lat = torch.einsum("bthd,hdr->bthr", q, w["w_uk"]) * SCALE
    lat_ctx = read_ctx(lat, slots, C)
    if bias is None:
        bias = token_bias(poolsel, pos, C)
    return q_lat, lat_ctx.transpose(1, 2).contiguous(), lat_ctx, bias


def mla_attention_prefill(q, w, lat, slots, poolsel, pos, C: int, bias=None):
    """Prefill (T > 1) absorbed MLA with the NKI kernel (plan 6): q [B, T, Hl, 256] bf16, lat the post-write cache
    [S, Cmax, 512], slots [B] int32, poolsel [B, T, C/4] bool (`select_pools`), pos [B, T] int32 -> [B, T, Hl, 256].
    The same token set and math as `mla_attention` with `token_mask` (fp32 logits and statistics, P in bf16, the output
    normalised in fp32 and rounded once to bf16); o_lat @ W_uv^T. One kernel call per row group."""
    B, T, Hl, _ = q.shape
    sm = prefill_start_max(T, C, lat.shape[1])
    if bias is None and PREFILL_POOLED and _PREFILL_ATTN_OVERRIDE is None and _PREFILL_ATTN_POOLED is not None:
        q_lat = torch.einsum("bthd,hdr->bthr", q, w["w_uk"]) * SCALE
        lat_ctx = read_ctx(lat, slots, C)
        latT = lat_ctx.transpose(1, 2).contiguous()
        sel = poolsel if poolsel.dtype == torch.bfloat16 else poolsel.to(torch.bfloat16)
        aux = prefill_select_aux(pos)
        outs = [_PREFILL_ATTN_POOLED[PREFILL_PROGS](q_lat[b].contiguous(), latT[b], lat_ctx[b].contiguous(),
                                                    sel[b].contiguous(), aux[b].contiguous(), start_max=sm,
                                                    vec_bias=PREFILL_VEC_BIAS) for b in range(B)]
        o_lat = torch.stack(outs) if B > 1 else outs[0].unsqueeze(0)
        return torch.einsum("bthr,hvr->bthv", o_lat, w["w_uv"])
    if poolsel is not None and poolsel.dtype != torch.bool:  # the plan-14 front's bf16 0 / 1 mask
        poolsel = poolsel > 0
    q_lat, latT, lat_ctx, bias = prefill_kernel_args(q, w, lat, slots, poolsel, pos, C, bias)
    outs = []
    for b in range(B):
        args = (q_lat[b].contiguous(), latT[b], lat_ctx[b].contiguous(), bias[b].contiguous())
        if _PREFILL_ATTN_OVERRIDE is not None:
            outs.append(_PREFILL_ATTN_OVERRIDE(*args, start_max=sm))
        elif _PREFILL_ATTN is None:
            raise RuntimeError("mla_attention_prefill needs the NKI kernel (nki / libtorch_neuronx_lite not importable)")
        else:
            outs.append(_PREFILL_ATTN[PREFILL_PROGS](*args, start_max=sm, vec_bias=PREFILL_VEC_BIAS))
    o_lat = torch.stack(outs) if B > 1 else outs[0].unsqueeze(0)
    return torch.einsum("bthr,hvr->bthv", o_lat, w["w_uv"])


# ----------------------------------------------------------------------------- the op
def dsa_forward(x, w, lat, ik, ig, slots, start, n_valid, C: int, select: str = "radix", attn: str = "auto",
                debug: bool = False, pk=None, front: str = "auto", own_rows=None, mask_gather=None,
                decode_kernel=None):
    """One DSA step on one TP rank.

    x [B, T, 4096] bf16; w = shard_dsa(...) on device; lat/ik/ig caches [S, Cmax, 512|128|128] bf16 (mutated in
    place); slots/start/n_valid int32 [B]; C static context bucket (multiple of 4, C >= start + T, C <= Cmax).
    Returns this rank's o_proj partial [B, T, 4096] fp32 (round 13: kept fp32 at the source; the sum over the TP group
    = the layer's attention output).
    select: "radix" (default) | "topk" (k-th score method; identical selections). attn: "auto" (default, round 8:
    decode T == 1 -> "nki"; plan 6: prefill T > 1 -> "nki_prefill" when T % 128 == 0 and C % 512 == 0, else "dense") |
    "nki_prefill" (plan 6: `mla_attention_prefill`, the NKI flash kernel over cache[:C] with the selection as an
    additive bias) | "dense" (masked attention over cache[:C] at every T: the control, the pre-plan-6 prefill) | "nki" (decode only: `mla_attention_decode`, the NKI kernel over the gathered selection) | "sparse"
    (torch gathers of the selected pools; exact but 7-30x slower on device, dsa.md).
    pk: the pooled-key cache [S, Cmax/4, 128] fp32 or bf16 (plan 6, PK_BF16; mutated in place) or None (recompute only, the pre-round-3 op).
    With pk, decode (T == 1) pools only each row's own pool pos // 4 (after the token write), stores it in pk and
    scores against pk[slots, :C/4]; prefill (T > 1) recomputes the pooled keys over [:C] as before and stores all
    C/4 of them in pk[slot]. Scores, selection, masks and attention are otherwise unchanged.
    front (round 14): "auto" (default: "nki" for decode T == 1 with pk and the NKI attention, else "torch") | "nki" (the
    NKI decode front: after the shared torch prefix (projections, the three cache writes, the own-pool pk write) one
    kernel reads pk[slots, :C/4], scores, selects the exact top 512 and builds the attention kernel's gather list;
    `mla_attention_decode_front`) | "torch" (today's torch scores / select_pools / compaction, the reference).
    Plan 14: at prefill (attn "nki_prefill", select "radix") front "auto" runs the fused NKI prefill front
    (`prefill_front`: scores + exact top-512 -> the pool mask in one kernel) when PREFILL_FRONT == "nki" (default);
    front="torch" keeps the retained torch `scores` + `select_pools` (the control).
    Plan 17: own_rows (int32 [T / tp], `split_rows` of this TP rank) and mask_gather (the TP all-gather along dim 0)
    from the engine's prefill DSA region: with the fused front and PREFILL_FRONT_SPLIT, the front runs on the own rows
    only and the pool mask is gathered (`prefill_front_split`); the attention is unchanged. Ignored otherwise.
    With debug=True returns a dict with `y`, `scores` [B,T,C/4], `poolsel` [B,T,C/4] too.
    decode_kernel (C2 / C4 plan 1): the decode attention kernel of the NKI front path (`mla_attention_decode_front`'s
    kernel; None = the production kernel).
    """
    B, T, D = x.shape
    assert C % KPOOL == 0 and C <= lat.shape[1]
    mode = ("nki" if T == 1 else "dense") if attn == "auto" else attn
    if attn == "auto" and mode == "dense" and prefill_kernel_ok(T, C):
        mode = "nki_prefill"  # plan 6: the NKI prefill attention for every served prefill shape
    fused = (front == "auto" and mode == "nki_prefill" and select == "radix" and PREFILL_FRONT == "nki"
             and bool(PREFILL_POOLED))
    split = (fused and PREFILL_FRONT_SPLIT and own_rows is not None and mask_gather is not None and B == 1
             and own_rows.shape[0] * (T // own_rows.shape[0]) == T and split_ok(T, T // own_rows.shape[0]))
    idx_rows = own_rows if split and PREFILL_SPLIT_ARM == "AB" else None
    x2 = x.reshape(B * T, D)
    q, latent, q_idx, k_i, g_i, wts = project(x2, w) if idx_rows is None else project(x2, w, idx_rows)
    Hl = q.shape[1]
    cache_write(lat, slots, start, n_valid, latent.view(B, T, KV_LORA))
    cache_write(ik, slots, start, n_valid, k_i.view(B, T, IDX_DIM))
    cache_write(ig, slots, start, n_valid, g_i.view(B, T, IDX_DIM))
    if mode == "nki" and T != 1:
        raise ValueError(f"attn='nki' is the decode (T == 1) path, got T={T}")
    if mode == "nki_prefill" and not prefill_kernel_ok(T, C):
        raise ValueError(f"attn='nki_prefill' needs T % 128 == 0 and C % 512 == 0, got T={T}, C={C}")
    fmode = ("nki" if T == 1 and mode == "nki" and pk is not None else "torch") if front == "auto" else front
    if fmode == "nki":
        if T != 1 or mode != "nki" or pk is None:
            raise ValueError(f"front='nki' is the decode path with pk and attn 'nki' (T={T}, attn={attn!r})")
        assert pk.shape[1] * KPOOL == lat.shape[1] and pk.dtype in _PK_DTYPES, (tuple(pk.shape), pk.dtype)
        ws = torch.where(n_valid > 0, slots, torch.zeros_like(slots))  # padded rows / idle groups -> scratch slot 0
        j, own = own_pool_keys(ik, ig, ws, start, w["idx_ape"])
        pk_write(pk, ws, j.view(B, 1), own.view(B, 1, IDX_DIM))
        qf, wf = score_operands(q_idx.view(B, T, IDX_HEADS, IDX_DIM), wts.view(B, T, IDX_HEADS), 0, 1,
                                pk.dtype == torch.bfloat16)
        o, dbg = mla_attention_decode_front(q.view(B, T, Hl, QK_DIM), w, lat, pk, slots, start, qf, wf, C, debug,
                                            kernel=decode_kernel)
        y = lin(o.reshape(B * T, Hl * V_DIM), w["o"]).float().view(B, T, HIDDEN)
        if debug:
            return {"y": y, "scores": dbg[0].view(B, T, -1), "poolsel": dbg[1].view(B, T, -1) > 0}
        return y
    if fmode != "torch":
        raise ValueError(front)
    lat_ctx = read_ctx(lat, slots, C) if mode == "dense" else None  # decode (nki): no dense lat[slots][:, :C] read
    if pk is None:
        pkc = pool_keys(read_ctx(ik, slots, C), read_ctx(ig, slots, C), w["idx_ape"])
    else:
        assert pk.shape[1] * KPOOL == lat.shape[1] and pk.dtype in _PK_DTYPES, (tuple(pk.shape), pk.dtype)
        ws = torch.where(n_valid > 0, slots, torch.zeros_like(slots))  # padded rows / idle groups -> scratch slot 0
        if T == 1:  # decode: write the own pool, read the cached ones
            j, own = own_pool_keys(ik, ig, ws, start, w["idx_ape"])
            pk_write(pk, ws, j.view(B, 1), own.view(B, 1, IDX_DIM))
            pkc = read_ctx(pk, slots, C // KPOOL)
        else:  # prefill: recompute over [:C] (as before) and store every pool of the context bucket
            pkc = pool_keys(read_ctx(ik, slots, C), read_ctx(ig, slots, C), w["idx_ape"])
            jj = torch.arange(C // KPOOL, device=x.device, dtype=torch.int32)[None, :].expand(B, C // KPOOL)
            pk_write(pk, ws, jj, pkc)
    pos = start[:, None] + torch.arange(T, device=x.device, dtype=torch.int32)[None, :]  # [B, T]
    pbias = None
    # plan 14: the fused prefill front (front "auto"; front="torch" keeps the retained scores + select_pools)
    if split:  # plan 17: the front on this rank's rows, the mask all-gathered over the TP group
        qv = q_idx.view(B, -1, IDX_HEADS, IDX_DIM)
        if idx_rows is None:  # arm "A": the own rows of the full projection (byte-identical operands)
            qv = qv.index_select(1, own_rows)
        poolsel, sc = prefill_front_split(qv, wts.view(B, T, IDX_HEADS).index_select(1, own_rows), pkc,
                                          pos.index_select(1, own_rows), C, prefill_start_max(T, C, lat.shape[1]), T,
                                          mask_gather, debug)
        if debug:
            poolsel = poolsel > 0
    elif fused:  # one kernel from the score operands to the pool mask (bf16 0 / 1; the scores only under debug)
        poolsel, sc = prefill_front(q_idx.view(B, T, IDX_HEADS, IDX_DIM), wts.view(B, T, IDX_HEADS), pkc, pos, C,
                                    prefill_start_max(T, C, lat.shape[1]), debug)
        if debug:
            poolsel = poolsel > 0
    else:
        sc = scores(q_idx.view(B, T, IDX_HEADS, IDX_DIM), wts.view(B, T, IDX_HEADS), pkc)
    if fused:  # (split or not)
        pass
    elif mode == "nki_prefill" and select == "radix" and PREFILL_SELECT == "nki" and PREFILL_POOLED:
        poolsel = prefill_select_pools(sc, pos, C)  # iteration 2: the NKI selection as the pool mask (bf16 0 / 1)
        if debug:
            poolsel = poolsel > 0
    elif mode == "nki_prefill" and select == "radix" and PREFILL_SELECT == "nki":  # plan 6: the NKI selection -> token
        #   bias (bitwise the same set as select_pools + token_bias)
        pbias = prefill_select_bias(sc, pos, C)
        poolsel = pbias[..., KPOOL - 1::KPOOL] == 0 if debug else None  # a pool's last token is kept iff it is selected
    else:
        poolsel = select_pools(sc, pos, select)
    if mode == "dense":
        o = mla_attention(q.view(B, T, Hl, QK_DIM), w, lat_ctx, token_mask(poolsel, pos, C))
    elif mode == "nki":
        o = mla_attention_decode(q.view(B, T, Hl, QK_DIM), w, lat, slots, poolsel, pos)
    elif mode == "nki_prefill":
        o = mla_attention_prefill(q.view(B, T, Hl, QK_DIM), w, lat, slots, poolsel, pos, C, bias=pbias)
    elif mode == "sparse":
        o = mla_attention_sparse(q.view(B, T, Hl, QK_DIM), w, lat, slots, poolsel, pos, C)
    else:
        raise ValueError(attn)
    # round 13: the o_proj partial is kept fp32 at the source (`.float()` directly after the GEMM: neuronx-cc keeps
    # its output fp32, Tick 10); the TP reduce-scatter sums fp32 partials
    y = lin(o.reshape(B * T, Hl * V_DIM), w["o"]).float().view(B, T, HIDDEN)
    if debug:
        return {"y": y, "scores": sc, "poolsel": poolsel}
    return y


IMPLS = {
    "dsa_forward": {
        "radix": "default: one region; exact top-512 (k-th score by radix select with fp32 count passes + stable tie "
                 "rule); attn='auto': decode (T == 1) runs the NKI sparse kernel over the gathered selection (round 8), "
                 "prefill (T > 1) dense masked absorbed-MLA attention over cache[slot, :C]",
        "radix+dense": "attn='dense': dense masked attention at every T (the pre-round-8 decode, the pre-plan-6 prefill; "
                       "the control)",
        "radix+nki_prefill": "plan 6 default for prefill T % 128 == 0, C % 512 == 0: the NKI flash kernel "
                             "dsa_prefill_nki.dsa_prefill_attn over cache[slot, :C] with the token selection as a bf16 "
                             "additive bias (fp32 logits / statistics, causal key-tile skipping)",
        "topk": "select='topk': k-th score from torch.topk values, then the same tie rule (identical selections; "
                "slower: 2.7 vs 0.9 ms at 2048 rows x 1024 pools, 23 vs 10 ms at 4096 x 4096)",
        "radix+sparse": "attn='sparse': gathers the <= 512 selected pools (4 KiB rows of lat) + tail per row instead "
                        "of the dense mask; exact, but the in-graph-index gather is 7-30x slower on device and prefill "
                        "T=2048 fails to compile (NCC_EBVF030 instruction limit); not used",
    },
    "cache_write": {"index_put2": "cache[slot, pos] = v (2-index put on the region input; padding rows -> slot 0)"},
    "read_ctx": {"index_then_slice": "cache[slots][:, :C] (flat in S and Cmax; cache[:, :C][slots] is not)"},
    "pool_keys": {"unrolled4": "fp32 softmax over the 4 pool tokens, unrolled (exact-safe max subtraction)",
                  "cached": "pk= : prefill stores pk[slot, :C/4]; decode pools only pos//4 (pk_write) and reads "
                            "pk[slots][:, :C/4] (round 3 production default in the engine)"},
    "scores": {"fp32": "fp32 matmul of bf16 q_idx x fp32 pooled keys, relu, head-weighted sum (row chunked)"},
    "select_pools": {"radix": "_kth_radix + _topk_exact", "topk": "torch.topk values + _topk_exact"},
    "mla_attention": {"dense": "masked softmax over cache[:C] (1 GiB fp32 logit chunks)",
                      "nki": "mla_attention_decode: compact_pools (nkilib find_nonzero_indices) + the NKI kernel "
                             "dsa_decode_nki.dsa_decode_tkg over the gathered 4 KiB pool rows + the open pool (decode)",
                      "sparse": "mla_attention_sparse (see above)"},
}

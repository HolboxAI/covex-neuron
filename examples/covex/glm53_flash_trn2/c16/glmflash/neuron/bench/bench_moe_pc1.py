"""glm-8k1k-i15-gpu-mtp plan 4 step 1 device microbench (one NeuronCore, LNC2): the routed decode-MoE kernel call at the
MTP k = 1 verify width (M 128 = two consecutive decode steps' 64 rows per EP rank) against today's M 64 call.

Arms (kernel only; the routing tables are built on the host from the same routing and moved to the device first):
  blk64    served block-scaled kernel `moe_fp8_nki.moe_fp8_rows_tkg`, M 64 (one decode step), Tb-16 items
  blk128   plan 12's native M 128 block kernel `bench.moe_fp8_m128_nki.moe_fp8_rows_tkg_m128` (a0c9d031), Tb-16 items
  pc128    per-channel Tb-16 items at M 128 (`moe_fp8_rows_tkg_m128_pc`: i15-gpu plan 1's pc path + plan 12's splits)
  pc1_128  the new kernel `moe_pc1_nki.moe_fp8_rows_tkg_pc1`: one item per active expert, all 128 rows
  pc1_64   the new kernel at M 64
  pc1_128b the new kernel on blk128's rank and routing (the same rank as the block arms)
Routing: real decode top-8 ids of MoE layers 3 / 22 / 44 (`scripts/data/gpu_p4/p4_routing_j8.npz`, non-evaluator
prompts), the owner rule of each arm's cost (Tb 16: ceil(n / 16) items; pc1: one per active expert,
`moe_pc1.rank_aff`), each arm on its own critical (most loaded) EP rank; the weights are the real 13-row stack of the
layer's pc1_128 critical rank (re-encoded per channel at load for the pc arms; values do not change the time).
Per arm: `runtime.device_bench` device ms per call (median of iters), items. Self-test (layer 3 weights): pc1 at
M 128 / 64 on synthetic routings (random, a hot expert with all rows + one with > 64 rows, every slot from every row,
one row, none) and every real-routing call against `moe_pc1.reference` (`moe_pc.emul_rows`, W only, fp64 sums):
rel error over routed rows, unrouted rows exactly 0, finite, a repeat bitwise; pc128 likewise; slope: 1 vs 12 active
experts (8 rows each) at M 128 per kernel.

    NEURON_RT_VISIBLE_CORES=0 python -m glmflash.neuron.bench.bench_moe_pc1 --out-dir D [--layers 3,22,44]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from glmflash.neuron import runtime as rt
from glmflash.neuron.ops import moe
from glmflash.neuron.ops import moe_pc1 as P
from glmflash.neuron.ops import moe_placement as PL
from glmflash.neuron.ops.common import to_device

ROOT = Path(__file__).resolve().parents[3]
SAMPLES = (("generic_d16", 4), ("seed2_d16", 20), ("generic_d16", 26))  # (routing set, first step of the pair)
_OUT: Path | None = None


def emit(rec: dict):
    print("PC1B", json.dumps(rec), flush=True)
    with (_OUT / "results.jsonl").open("a") as fh:
        fh.write(json.dumps(rec) + "\n")


def kernels(dry: bool = False):
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from glmflash.neuron.ops.moe_fp8_m128_nki import moe_fp8_rows_tkg_m128, moe_fp8_rows_tkg_m128_pc
    from glmflash.neuron.ops.moe_fp8_nki import moe_fp8_rows_tkg
    from glmflash.neuron.ops.moe_pc1_nki import moe_fp8_rows_tkg_pc1

    ks = {"blk64": moe_fp8_rows_tkg, "blk128": moe_fp8_rows_tkg_m128, "pc128": moe_fp8_rows_tkg_m128_pc,
          "pc1": moe_fp8_rows_tkg_pc1}
    out = {}
    for k, fn in ks.items():
        kern = wrap_nki(nki.jit(fn))
        out[k] = kern[moe.KERNEL_PROGS] if dry else rt.compile(lambda *a, kern=kern: kern[moe.KERNEL_PROGS](*a))
    return out


def weights(ck, cfg, L: int, rank: int):
    """-> (block stack args, pc Tb-16 stack args, pc1 args, natural per-channel dict for the reference) on CPU."""
    w = moe.shard_ffn(ck, L, rank, 32, cfg)
    blk = moe.stack_weights(w)
    nat = dict(w_gu=moe.unrelayout_gu(w["w_gu13"]), w_gu_s=w["w_gu_s13"], w_dn=w["w_dn13"], w_dn_s=w["w_dn_s13"])
    wpc = P.to_pc(nat)
    E, H, I2 = wpc["w_gu"].shape
    pc = (moe.relayout_gu(wpc["w_gu"]).reshape(E, H * I2), P.gu_chan_cols(wpc["w_gu_c"]),
          wpc["w_dn"].reshape(E, -1), P.dn_chan_cols(wpc["w_dn_c"]))
    rows = PL.decode_slot_rows()  # the reference indexes slots; the kernels' item_e names stack rows
    ref = {k: wpc[k][rows] for k in ("w_gu", "w_gu_c", "w_dn", "w_dn_c")}
    return blk, pc, P.kernel_weights(wpc), ref


def block_tables(aff, rows):
    Tb = moe.item_rows(aff.shape[0])
    ef = moe.first_item_expert(aff, Tb, rows)
    G, GT, affR, ie, n = moe.row_items(aff, Tb, rows)
    return (G, GT, affR, ie, n, ef)


def call_args(arm: str, x, aff, W: dict, rows, d):
    """(device args, items): host-built rows / tables moved to the device, the device weights of the arm."""
    if arm.startswith("pc1_"):
        xs, wk, tab = P.x_kp(x), W["pc1"], P.tables(aff, rows)
    else:
        xs, wk, tab = x.contiguous(), W["blk"] if arm.startswith("blk") else W["pc"], block_tables(aff, rows)
    items = int(tab[-2].reshape(-1)[0])
    return (to_device(xs, d),) + tuple(wk) + tuple(to_device(t, d) for t in tab), items


def y_of(arm: str, parts):
    p = parts.float().cpu()
    return p.sum(0) if arm.startswith("pc1_") else p.sum(0).t()


def run_arm(K, arm, x, aff, W, rows, d, iters, check=None, rank=None, extra=None):
    kname = {"blk64": "blk64", "blk128": "blk128", "pc128": "pc128"}.get(arm, "pc1")
    da, items = call_args(arm, x, aff, W, rows, d)
    rec = dict(arm=arm, M=x.shape[0], items=items, rank=rank, **(extra or {}))
    try:
        f = K[kname]
        t = time.time()
        y1 = y_of(arm, f(*da))
        rec["first_s"] = round(time.time() - t, 1)
        y2 = y_of(arm, f(*da))
        rec.update(deterministic=bool(torch.equal(y1.view(torch.int32), y2.view(torch.int32))),
                   finite=bool(y1.isfinite().all()))
        if iters:
            db = rt.device_bench(f, *da, iters=iters, warm=3)
            rec.update(device_ms=db["total_median_ms"], device_p90_ms=db["p90_ms"])
        if check is not None:
            routed = (aff != 0).any(1)
            ref = P.reference(x, aff, check)
            if routed.any():
                rec["rel_vs_ref"] = float((y1[routed] - ref[routed]).norm() / ref[routed].norm())
                rec["max_abs_vs_ref"] = float((y1[routed] - ref[routed]).abs().max())
            rec["unrouted_zero"] = bool(not y1[~routed].any())
            rec["sha"] = hashlib.sha256(y1.numpy().tobytes()).hexdigest()[:16]
        del da
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    emit(rec)
    return rec


def main():
    global _OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layers", default="3,22,44")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--samples", type=int, default=len(SAMPLES))
    ap.add_argument("--dry", action="store_true", help="CPU: the NKI simulator, no timing (host-side flow check)")
    a = ap.parse_args()
    _OUT = Path(a.out_dir)
    _OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    import torch._dynamo as _dyn

    _dyn.config.cache_size_limit = max(_dyn.config.cache_size_limit, 64)
    from glmflash.neuron.tests.test_moe import ffn_input
    from glmflash.reference.config import TextConfig
    from glmflash.reference.weights import Checkpoint
    from glmflash.neuron.tests import test_moe_pc1 as T

    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    d = torch.device("cpu") if a.dry else rt.device()
    if a.dry:
        a.iters = 0
    t0 = time.time()
    K = kernels(a.dry)
    rows = PL.decode_slot_rows()
    z = np.load(ROOT / "scripts/data/gpu_p4/p4_routing_j8.npz")
    rc = 0
    for li, L in enumerate(int(v) for v in a.layers.split(",") if v):
        x = ffn_input(ck, cfg, L, 128, seed=L)
        lz = L - PL.MOE_LAYERS[0]
        samp = []
        for key, s in SAMPLES[:a.samples]:
            ids = np.concatenate([z[key][s, lz], z[key][s + 1, lz]], 0)  # [128, 8]
            samp.append((key, s, ids))
        rank_w = P.rank_aff(samp[0][2], L)[1]
        t = time.time()
        blk, pc, pc1, wpc = weights(ck, cfg, L, rank_w)
        W = dict(blk=tuple(to_device(v, d) for v in blk), pc=tuple(to_device(v, d) for v in pc),
                 pc1=tuple(to_device(v, d) for v in pc1))
        emit(dict(info="weights", layer=L, rank=rank_w, load_s=round(time.time() - t, 1)))
        if li == 0:  # self-test on this layer's weights
            for M, kind in ((128, "random"), (128, "hot"), (128, "full"), (128, "one"), (128, "none"), (64, "hot"),
                            (64, "random")):
                aff = T.routing(M, kind, seed=M * 3 + len(kind))
                r = run_arm(K, "pc1_st", x[:M], aff, W, rows, d, 0, check=wpc, extra=dict(test=kind))
                rc |= int("error" in r or not r["deterministic"] or not r["finite"] or not r["unrouted_zero"]
                          or r.get("rel_vs_ref", 0) > 2e-3)
            aff = T.routing(128, "hot", seed=128 * 3 + 3)
            r = run_arm(K, "pc128", x, aff, W, rows, d, 0, check=wpc, extra=dict(test="hot"))
            rc |= int("error" in r)
            for arm in ("pc1_128", "pc128", "blk128"):  # per-item slope: 1 vs 12 active experts, 8 rows each
                for k in (1, 12):
                    g = torch.Generator().manual_seed(77 + k)
                    aff = torch.zeros(128, 12)
                    for e in range(k):
                        rr = torch.randperm(128, generator=g)[:8]
                        aff[rr, e] = torch.rand(8, generator=g) + 0.1
                    run_arm(K, arm, x, aff, W, rows, d, a.iters, extra=dict(test=f"slope_k{k}", layer=L))
        for key, s, ids in samp:
            info = dict(layer=L, set=key, step=s)
            aff64, r64, l64 = P.rank_aff(ids[:64], L, Tb=16)
            aff128, r128, _ = P.rank_aff(ids, L, Tb=16)
            affp1, rp1, _ = P.rank_aff(ids, L)
            affp64, rp64, _ = P.rank_aff(ids[:64], L)
            res = {}
            for arm, M, aff, rk, chk in (("blk64", 64, aff64, r64, None), ("blk128", 128, aff128, r128, None),
                                         ("pc128", 128, aff128, r128, wpc), ("pc1_128", 128, affp1, rp1, wpc),
                                         ("pc1_64", 64, affp64, rp64, wpc), ("pc1_128b", 128, aff128, r128, wpc)):
                r = run_arm(K, arm, x[:M], aff, W, rows, d, a.iters, check=chk, rank=rk,
                            extra=dict(info, rows_max=int((aff != 0).sum(0).max())))
                res[arm] = r
                rc |= int("error" in r)
            if "device_ms" in res["blk64"] and "device_ms" in res["pc1_128"]:
                emit(dict(info, summary=True, **{f"{k}_ms": v.get("device_ms") for k, v in res.items()},
                          **{f"{k}_items": v.get("items") for k, v in res.items()},
                          ratio_pc1_128_vs_blk64=round(res["pc1_128"]["device_ms"] / res["blk64"]["device_ms"], 3),
                          ratio_blk128_vs_blk64=round(res["blk128"]["device_ms"] / res["blk64"]["device_ms"], 3)))
        del W
    emit(dict(info="done", rc=rc, wall_s=round(time.time() - t0, 1)))
    print("DONE rc", rc, flush=True)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()

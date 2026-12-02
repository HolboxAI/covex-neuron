"""FFN partial benchmark -> logs/bench/moe.jsonl (one row per (kind, impl, M, ep)).

kinds: `moe_partial` (layer 3 by default: router + this rank's local experts + shared-expert shard, one region),
`dense_ffn_partial` (layer 0: 1/ep of the dense FFN), `router` (replicated router alone).
Rows: {kind, impl, phase, tokens (= M gathered rows), batch, context: 0, tp: 1, ep, dtype: "fp8w_bf16a", device_ms,
latency_ms, pipelined_ms, env, ...extras}. device_ms = runtime.device_bench median (NRT device time, one region);
latency/pipelined = runtime.bench wall clock (host-load sensitive).

Routing statistics are real: inputs are post_attention_layernorm(embedding(random tokens)) through the layer's real
router (no attention mixing; see moe.md). MoE rows time the critical rank: the EP rank with the most local
assignments (computed on CPU with the reference router; round 13: under the placement table, `moe_placement`, each
expert on the rank that holds it); `rank`, `local_load`, `mean_load`, `max_expert_load`, `active_blocks` (256-row blocks
the cte_hybrid loop visits) and `active_experts` (local experts with a routed row: the fp8_active kernel's trip count)
are recorded alongside. MoE kinds need --ep 32 (the placement table's EP ranks; `moe.shard_ffn` raises at other
worlds); the dense kind takes any --ep.

    scripts/nrun.sh -e NEURON_RT_VISIBLE_CORES=24 -- python -m glmflash.neuron.bench.bench_moe --ep 32 \
        --kinds moe_partial --impls dense_local,cte_hybrid --M 8,16,...
    (round 3 decode sizes, M = 4 groups x bucket: --kinds moe_partial --impls dense_local,fp8_active,auto --M 8,32,64;
     fp8_active / auto run the NKI decode kernel for 0 < M <= 64: the routed-row kernel `moe_fp8_rows_tkg` (round 4,
     refined in round 7: block-interleaved stationaries, one fused scale-accumulate per PSUM tile), whose trip count is
     `work_items` = sum over the rank's active experts of ceil(rows / moe.ITEM_ROWS);
     round 7: --impls fp8_rows_r4 times round 4's kernel `moe_fp8_rows_tkg_r4` on the same items, the non-default
     control (the shard gets round 4's replicated scale rows, `moe.round4_scales`, for that impl only))
    (rounds 15-16 prefill sizes: --kinds moe_partial --impls fp8_prefill,cte_hybrid --M 4096,16384; fp8_prefill (= auto
     for M > 1024) runs the FP8 prefill kernel `moe_fp8_prefill_nki.moe_fp8_prefill` (round 16: a sliced 32 KiB panel,
     every tile through each of 4 gate|up and 2 down slices) over 128-row tiles: `prefill_tiles` = sum over the rank's
     experts of ceil(rows / 128) (each row loop's trips), `fp8_stream_bytes` = active experts x 25.2 MB (each active
     expert's FP8 bytes once per call); cte_hybrid is the non-default control, rounds 1-14's path)
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import torch

from glmflash.neuron import runtime as rt
from glmflash.neuron.ops import moe
from glmflash.neuron.ops import moe_placement as PL
from glmflash.neuron.ops.common import to_device
from glmflash.neuron.tests.test_moe import ffn_input
from glmflash.reference import ops as R
from glmflash.reference.config import TextConfig
from glmflash.reference.weights import Checkpoint

OUT = Path("logs/bench/moe.jsonl")
MS = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)


def phase_of(M: int) -> str:
    return "decode" if M <= 256 else "prefill"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, default=32)
    ap.add_argument("--kinds", default="router,dense_ffn_partial,moe_partial")
    ap.add_argument("--impls", default="dense_local,cte_hybrid")
    ap.add_argument("--M", default=",".join(map(str, MS)))
    ap.add_argument("--moe-layer", type=int, default=3)
    ap.add_argument("--dense-layer", type=int, default=0)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    torch.set_num_threads(8)
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    d = rt.device()
    ep = a.ep
    EL = PL.EXPERTS_PER_RANK  # round 13: the placement table's 9 experts per EP rank (MoE kinds need ep 32)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = rt.env_summary()
    Lm, Ld = a.moe_layer, a.dense_layer
    gate = ck.get(f"layers.{Lm}.mlp.gate.weight")
    bias = ck.get(f"layers.{Lm}.mlp.gate.e_score_correction_bias")
    shard_cache = {}

    control = "fp8_rows_r4" in a.impls.split(",")

    def shard(L, r):
        k = (L, r)
        if k not in shard_cache:
            shard_cache.clear()
            w = moe.shard_ffn(ck, L, r, ep, cfg)
            if control and "w_gu_s" in w:  # round 4's replicated scale rows for the control kernel only
                w.update(moe.round4_scales(w))
            shard_cache[k] = to_device(w, d)
        return shard_cache[k]

    for M in [int(v) for v in a.M.split(",")]:
        for kind in a.kinds.split(","):
            L = Ld if kind == "dense_ffn_partial" else Lm
            x = ffn_input(ck, cfg, L, M)
            extra = {"layer": L}
            if kind == "dense_ffn_partial":
                impls, rank = ["dense"], 0
            else:
                _, idx = R.router(x.float(), gate, bias, top_k=cfg.top_k, scaling=cfg.routed_scaling_factor, norm=True)
                owner = PL.owner(L)  # round 13: the rank holding each expert under the placement table
                dest = torch.tensor([owner[int(e)] for e in idx.reshape(-1)])
                per_rank = torch.bincount(dest, minlength=ep)
                rank = int(per_rank.argmax())
                load = torch.bincount(idx.reshape(-1), minlength=cfg.num_experts)[PL.experts(L, rank)]  # slot order
                blocks = int(((load + moe.CTE_BLOCK - 1) // moe.CTE_BLOCK).sum())
                extra.update(rank=rank, local_load=int(per_rank[rank]), mean_load=M * cfg.top_k / ep,
                             max_expert_load=int(load.max()), active_blocks=blocks,
                             active_experts=int((load > 0).sum()),
                             work_items=int(((load + moe.item_rows(M) - 1) // moe.item_rows(M)).sum()),
                             prefill_tiles=int(((load + moe.PREFILL_TILE - 1) // moe.PREFILL_TILE).sum()),
                             fp8_stream_bytes=int((load > 0).sum()) * 2 * cfg.moe_intermediate_size * cfg.hidden_size
                             * 3 // 2,
                             worst_case_blocks=moe.worst_case_blocks(-(-M // moe.CTE_BLOCK) * moe.CTE_BLOCK,
                                                                     EL + EL % 2))
                impls = ["fp32"] if kind == "router" else a.impls.split(",")
            for impl in impls:
                if kind == "router":
                    fn = moe.router
                elif kind == "dense_ffn_partial":
                    fn = moe.ffn_dense_local
                else:
                    fn = moe.IMPLS["ffn_partial"][impl]
                rec = dict(kind=kind, impl=impl, phase=phase_of(M), tokens=M, batch=M, context=0, tp=1, ep=ep,
                           dtype="fp8w_bf16a", **extra)
                try:
                    w = shard(L, rank)
                    xd = x.to(d)
                    f = rt.compile(fn)
                    t = time.time()
                    rt.wait(f(xd, w))
                    rec["compile_s"] = round(time.time() - t, 1)
                    db = rt.device_bench(f, xd, w, iters=a.iters, warm=2)
                    tm = rt.bench(f, xd, w, iters=a.iters, warm=2)
                    rec.update(device_ms=db["total_median_ms"], device_p90_ms=db["p90_ms"], latency_ms=tm.latency_ms,
                               pipelined_ms=tm.pipelined_ms, n_launch=len(db["neffs"]))
                except Exception as e:  # record the failure (exact error) and continue the sweep
                    rec.update(device_ms=None, latency_ms=None, pipelined_ms=None,
                               error=f"{type(e).__name__}: {str(e)[:2000]}")
                    traceback.print_exc()
                rec["env"] = env
                print(json.dumps({k: v for k, v in rec.items() if k != "env"}), flush=True)
                with out.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()

"""Service profile R1: two data-parallel replicas of the seed engine behind one OpenAI-compatible frontend (round 3:
decode buckets 8 / 16 with a measured per-group row cap, lockstep first token, startup self-test; round 4: the
routed-row decode-MoE kernel and fused decode mHC kernels, and a 62 ms limit for the 16-row step; round 11: the
limit is 55 ms, consistent with the 17.5 tok/s/user target; round 13: prefill chunk 4096 and the determinism
self-test; round 14: the limit is 49 ms, consistent with the 20 tok/s/user target).

Pure constants plus the engine configuration builder; importing this module never imports torch or the Neuron runtime
(the frontend uses it).
"""

from __future__ import annotations

import json
import os

PROFILE = "R1"
MODEL_ID = "zai-org/GLM-5.3-Flash"
LAYERS = 45
REPLICAS = 2
WORLD = 32  # ranks per replica, one per LNC2 logical core: replica r owns cores [32r, 32r + 32)
TP = 8
SLOTS = 17  # per DP group; slot 0 is scratch (seed serve-run pool shapes, so the compile cache is reused)
CMAX = 9216  # per-slot DSA cache length = max_context
MAX_CONTEXT = CMAX
# Prefill chunk rows per DP group (round 13: 4096, was 2048; round 12 measured -12 to -15% prefill time per token on
# device and its Probe found the two chunkings equivalent). i15 plan 41: 8192 (was 4096): every 8k1k prefill
# (prompt[:L-1], 6552-8191 tokens) is ONE chunk, so the per-step and per-call fixed costs (launches, the prefill MoE
# map + kernel prologue and weight phases, collective barriers) are paid once per request instead of twice; the
# prefill FFN gathers M = 4 x 8192 = 32768 rows (moe.PREFILL_LARGE_M), mHC runs 1024 rows per rank. The warm-up
# prefill shapes are 8192 x {8192, 9216} (a prompt longer than 8192 tokens takes a second chunk at start 8192).
CHUNK = 8192
PREFILL_BUCKETS = (CHUNK,)
DECODE_BUCKETS = (8, 16)  # rows per DP group (TP-divisible buckets; padded when fewer); 16 only under the row cap 16
# 8k1k decode contexts are 6554..9216: a 512-token ladder there; 2048/4096/6144 serve prefill chunks and short prompts.
CONTEXT_BUCKETS = (2048, 4096, 6144) + tuple(range(6656, CMAX + 1, 512))
EOS_IDS = (154820, 154827, 154829)  # generation_config.json
DTYPE = ("bf16 activations, fp8 e4m3 weights (128x128 block scales: dequantized to bf16 in-graph, except the decode MoE "
         "(<= 64 gathered rows), whose NKI kernel streams the active experts' fp8 bytes once per work item of <= 16 "
         "routed rows, gathers / scatters the rows exactly on TensorE and applies the block scales to fp32 partial "
         "products); decode mHC (<= 16 rows per rank) as fused NKI kernels (fp32 norm / Sinkhorn, bf16 mix inputs with "
         "fp32 accumulation); bf16 DSA pooled-key cache and bf16 decode indexer operands (fp32 PSUM scores, exact "
         "top-512 of them); fp32 cross-rank partials (round 13: the world and TP "
         "reduce-scatters sum fp32, one bf16 rounding in hc_post)")

# Per-DP-group row cap (round 3): after warm-up each replica's rank 0 times CAP_PROBE_STEPS steady full-width decode
# steps of each CAP_PROBE_SHAPES shape; if both medians are <= C128_MAX_STEP_MS the replica serves up to 16 rows per
# group, else 8, and bench_concurrency = replicas x dp x min(row cap over replicas) (128 or 64).
# Round 4: 62 ms (was 80): the in-service TPOT is the step plus ~4.4 ms (round-3 measure: 63.9 ms step, 66.3 ms TPOT),
# so a step <= 62 ms keeps the median TPOT <= ~66.7 ms (15 tok/s/user); a slower 16-row step keeps 8 rows (C 64).
# Round 11: 55 ms (was 62). The target is 17.5 tok/s/user (median TPOT <= 57.1 ms) and round 10 measured only ~1-2 ms
# between the decode step and the in-service TPOT (52.3 ms step, 54.1 ms TPOT at C 64), so 16 rows serve only if their
# step leaves that margin; a ~60 ms 16-row step keeps 8 rows (C 64) instead of serving C 128 below the target.
# Round 14: 49 ms (was 55). The target is 20 tok/s/user (median TPOT <= 50 ms) and round 13 measured ~1 ms between the
# step and the in-service TPOT, so 16 rows serve only if their step leaves that margin.
# Plan 37: 70 ms (was 49). Operator-requested C 128 operating point ("try C 128 too. no need to strictly follow the
# 20 tok/s/user gate"): the head's 16-row probe reads ~53 ms, so 49 kept it at C 64. At 70 ms the 16-row step serves
# C 128 as a throughput data point; its interactivity may fall below 20 tok/s/user (median TPOT > 50 ms), in which case
# the protected evaluator scores the headline 0. Set GLM_C128_MAX_STEP_MS=49 to restore the round-14 gate.
ROW_CAPS = (8, 16)
C128_MAX_STEP_MS = float(os.environ.get("GLM_C128_MAX_STEP_MS", "70"))
# gpu-mtp plan 4: with MTP (GLM_MTP, default on) the probe times the full-width k = 1 spec ITERATION (32 verify rows
# per group: verify + acceptance + MTP draft, launch to info read, synchronous) instead of the 16-row decode step: the
# row cap 16 serves if one iteration (~1.86 tokens per request) stays under the same limit.
CAP_PROBE_SHAPES = ((("spec", 32, 8704), ("spec", 32, 9216)) if os.environ.get("GLM_MTP", "1") != "0"
                    else (("decode", 16, 8704), ("decode", 16, 9216)))
CAP_PROBE_STEPS = max(5, int(os.environ.get("GLM_CAP_PROBE_STEPS", "7")))
CAP_RULE = (f"per replica: rank 0 times {CAP_PROBE_STEPS} steady full-width decode steps of each of "
            + ", ".join(f"{k}_{b}x{c}" for k, b, c in CAP_PROBE_SHAPES)
            + " after warm-up (launch to ids, wall ms); row cap 16 per DP group if both medians <= GLM_C128_MAX_STEP_MS"
            f" ({C128_MAX_STEP_MS:g} ms), else 8; bench_concurrency = replicas x dp x min(row cap)")


def row_cap(medians_ms) -> int:
    """The per-group row cap from the probe medians (one per CAP_PROBE_SHAPES shape)."""
    ok = len(medians_ms) == len(CAP_PROBE_SHAPES) and all(m is not None and m <= C128_MAX_STEP_MS for m in medians_ms)
    return ROW_CAPS[1] if ok else ROW_CAPS[0]


def bench_concurrency(caps, dp: int) -> int:
    """`/config.bench_concurrency`: every DP group of every replica at the smallest replica row cap."""
    return REPLICAS * dp * min(caps)


# Decode-protected waves: queued requests wait for an empty replica; a full wave (enough requests to fill every DP
# group up to the row cap) starts at once, otherwise after a quiet window (no arrival for WAVE_QUIET_S after the replica
# emptied or the last arrival) once at least as many are held as the previous wave started with, capped at WAVE_CAP_S
# (long enough that a burst of 8k-token requests is not split while tokenized and a closed loop's last replacement can
# arrive).
WAVE_QUIET_S = float(os.environ.get("GLM_WAVE_QUIET_MS", "100")) / 1e3
WAVE_CAP_S = float(os.environ.get("GLM_WAVE_CAP_MS", "2000")) / 1e3

# Plan 4 (i15): pipelined decode steps. The worker launches decode step n+1 (its tokens gathered on device from step n's
# output: glmflash.neuron.engine.pipeline) before it collects step n, so the device queue does not drain between decode
# steps (~1 ms idle per 16-row step on the synchronous loop, j161). Same regions, same inputs, bitwise the same ids.
# GLM_DECODE_PIPELINE=0 restores the synchronous loop (launch, collect, plan, launch).
DECODE_PIPELINE = os.environ.get("GLM_DECODE_PIPELINE", "1") != "0"

# gpu-mtp plan 4 stage 3 (task glm-8k1k-i15-gpu-mtp, CANDIDATE_CONTRACT "MTP"): MTP k = 1 speculative decode, on by
# default (GLM_MTP=0: plain greedy decode, the base engine). The decode phase of a wave runs one verify iteration per
# launch (engine/spec.py): 2 rows per request (bucket 16 / 32 rows per DP group), device acceptance, the MTP layer's
# draft, one iteration in flight. GLM_MTP_ACCEPT "real" (default; exact greedy acceptance) | "synthetic" (the
# measure: a from deterministic error diffusion to GLM_MTP_AL_TABLE[k]); /config reports mtp_draft_tokens / mtp_al,
# /state.spec the counters.
MTP_K = 1 if os.environ.get("GLM_MTP", "1") != "0" else 0
MTP_ACCEPT = os.environ.get("GLM_MTP_ACCEPT", "") or "real"
MTP_AL_TABLE_DEFAULT = {"1": 1.86, "2": 2.52, "3": 3.0, "4": 3.35, "5": 3.6, "6": 3.79, "7": 3.93, "8": 3.99}
SPEC_ROWS = (16, 32)  # verify rows per DP group (2 x 8 / 16 requests)
# Stage 3d: the verify iteration's context buckets (a 1024-token ladder over the 8k1k decode contexts 6554..9216; a
# shorter context reads the 7680 bucket, its positions beyond the request masked as in every bucket): 6 compiled spec
# shapes instead of 18, ~0.2 GiB of NEFF code / collective rings per rank less (j18: the warm-up's second 8192-row
# prefill ran out of HBM with all 18 loaded). The cap probe shapes (8704, 9216) are buckets of it.
SPEC_CONTEXT_BUCKETS = (7680, 8704, 9216)


def mtp_al() -> float:
    """The frozen acceptance length of MTP_K (GLM_MTP_AL_TABLE, the evaluator's; else the contract's table)."""
    if not MTP_K:
        return 1.0
    raw = os.environ.get("GLM_MTP_AL_TABLE", "")
    table = json.loads(raw) if raw else MTP_AL_TABLE_DEFAULT
    return float(table[str(MTP_K)])


def spec_config() -> dict | None:
    """The scheduler's spec settings (None without MTP); raises on an unknown accept mode."""
    if not MTP_K:
        return None
    if MTP_ACCEPT not in ("real", "synthetic"):
        raise ValueError(f"GLM_MTP_ACCEPT must be 'real' or 'synthetic', got {MTP_ACCEPT!r}")
    return {"mode": MTP_ACCEPT, "al": mtp_al()}


# NEURON_RT_ROOT_COMM_ID ports per replica: >= 1000 apart (NOTES.md: ~100 apart hung both groups at NEFF load) and
# outside the ephemeral range (32768-60999).
COMM_PORTS = (61500, 63500)
EXEC_TIMEOUT_S = 3600  # NEURON_RT_EXEC_TIMEOUT: ranks wait inside collective NEFFs while others finish compiling
# No warm-up progress (engine constructed, self-test case, warm-up step) for this long stops the service (exit 5). A cold
# compile of the slowest warm-up step took ~150 s (round 1); the round-2 device fault turned a 60-minute limit into an
# hour of dead device time per check.
WARMUP_STALL_S = float(os.environ.get("GLM_WARMUP_STALL_S", "1200"))

# Test-only CPU stub engine (never used unless this flag is set explicitly).
STUB_FLAG = "GLM_SERVICE_TEST_STUB"


def stub_enabled() -> bool:
    return os.environ.get(STUB_FLAG, "") == "1"


def topology() -> tuple[int, int]:
    """(ranks per replica, tp) of this launch."""
    if stub_enabled():
        return int(os.environ.get("GLM_STUB_WORLD", "4")), int(os.environ.get("GLM_STUB_TP", "1"))
    return WORLD, TP


def engine_config(world: int | None = None, tp: int | None = None):
    from glmflash.neuron.engine.config import EngineConfig

    w, t = topology()
    return EngineConfig(world=world or w, tp=tp or t, layers=None, slots=SLOTS, cmax=CMAX,
                        prefill_buckets=PREFILL_BUCKETS, decode_buckets=DECODE_BUCKETS, context_buckets=CONTEXT_BUCKETS,
                        mtp_k=MTP_K, spec_rows=SPEC_ROWS, spec_context_buckets=SPEC_CONTEXT_BUCKETS)


def warm_shapes(ecfg, chunk: int = CHUNK) -> list[tuple[str, int, int]]:
    """Exactly the shapes the scheduler can launch. Prefill chunks start at multiples of `chunk`, so a prefill step is
    (T, bucket(min(start + T, cmax))) for a chunk-aligned start; decode is (B, C) for every decode and context bucket
    (both row buckets, whatever the row cap: the cap probe runs bucket 16). Plan 7: a decode shape's step is the
    engine's decode block regions (engine.DECODE_BLOCKS): its first warm-up step compiles the KKK block (per row bucket)
    and the DKKK and DK blocks (per row and context bucket); the shapes themselves are unchanged."""
    out = []
    for T in ecfg.prefill_buckets:
        for start in range(0, ecfg.cmax, chunk):
            shape = ("prefill",) + ecfg.prefill_shape([(start, T)])
            if shape not in out:
                out.append(shape)
    if getattr(ecfg, "mtp_k", 0):  # gpu-mtp plan 4: the decode phase runs spec iterations only; the plain decode
        # shapes of the startup determinism cases (B 16 / 8 at the chunk's next position) stay warmed for them
        out += [("spec", B, C) for B in ecfg.spec_rows for C in ecfg.spec_buckets]
        out += [("decode", B, ecfg.decode_shape(B, chunk)[1]) for B in ecfg.decode_buckets]
    else:
        out += [("decode", B, C) for B in ecfg.decode_buckets for C in ecfg.context_buckets]
    return out

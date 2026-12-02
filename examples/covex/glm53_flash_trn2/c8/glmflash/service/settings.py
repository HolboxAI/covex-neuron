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
from dataclasses import dataclass

PROFILE = "R1"  # the default profile (round 3 onwards); `--profile` picks one of PROFILES (plan 27)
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
# c8-mtp plan 1: MTP is a profile property (Profile.mtp_k); R1 (the only profile with a cap probe) has none, so the
# probe times the plain 16-row decode step again.
CAP_PROBE_SHAPES = (("decode", 16, 8704), ("decode", 16, 9216))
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


# Plan 27 (i15): service profiles. R1 (the default) is the C 64 / 128 service whose per-group row cap and
# bench_concurrency come from the startup cap probe. C<N> (N in 1..128) pins bench_concurrency N on the same layout
# (2 replicas x 4 DP groups x TP8, EP32 MoE) and the same kernels: rows per DP group = ceil(N / (replicas x dp)), the
# decode buckets are the existing buckets up to the smallest one >= that (TP-divisible: 8 is the smallest), so only
# those decode shapes are warmed; no cap probe (it would time a bucket the profile never launches and must not override
# N); a replica's wave starts at once with ceil(N / replicas) requests (the frontend splits a closed loop of N evenly
# over the replicas). Requests go to the replica with the fewest active requests, then to its least-loaded DP group
# (ties to the lowest index): for N < 8 some groups (and at C1 the whole of replica 1) hold no row and run padded
# rows in the lockstep step. Profiles are data: a later plan may give one its own buckets / kernels here.
@dataclass(frozen=True)
class Profile:
    name: str
    concurrency: int | None  # /config.bench_concurrency; None: replicas x dp x the cap probe's row cap (R1)
    decode_buckets: tuple[int, ...]  # warmed / served decode row buckets per DP group
    rows_per_group: int | None  # the scheduler's per-group row cap; None: from the cap probe (R1)
    # Layout (plan 27: today's for every profile; a later plan may give a profile its own; replicas x world = 64 cores)
    replicas: int = REPLICAS
    world: int = WORLD  # ranks per replica (= EP of the MoE)
    tp: int = TP  # dp = world / tp
    slots: int = SLOTS
    # C1 plan 1: decode layout "l64" = one service replica of `world` (64) ranks whose Engines are two halves of
    # `engine_world` (32) ranks in today's prefill layout (plan 1 prefill split: each half prefills its own requests,
    # EngineConfig.halves / pgroups; e2e40a34 and earlier: both halves the same chunk), decoding on the 64-rank
    # latency replica (glmflash/neuron/engine/l64.py); max_active requests at a time (queued beyond)
    decode_layout: str = "dp"
    engine_world: int | None = None
    max_active: int | None = None
    # C2 / C4 plan 1: the latency decode's row bucket (every step runs this many rows, padded; one request per DP
    # group of the prefill half, slots = 2: scratch + one request slot per group, mapped to latency slot 1 + group)
    l64_rows: int = 1
    # c8-mtp plan 1: MTP draft tokens per verify (0 = none) and the verify's row buckets per DP group (() = SPEC_ROWS);
    # a verify row bucket holds (k + 1) rows per request slot (engine/spec.py), padded to a TP-divisible bucket
    mtp_k: int = 0
    spec_rows: tuple[int, ...] = ()

    def wave_capacity(self, dp: int, rows: int) -> int:
        """Requests that start a replica's wave at once (held adds >= this release it without the quiet window). dp: the
        replica's scheduler groups (EngineConfig.pgroups: dp x prefill halves for an "l64" profile)."""
        full = dp * rows
        return full if self.concurrency is None else min(full, -(-self.concurrency // self.replicas))


PROFILES = {
    "R1": Profile("R1", None, DECODE_BUCKETS, None),
    # C1 plan 1: the 64-rank latency decode (one replica of 64 ranks, two 32-rank prefill halves, 3 slots per group)
    "C1": Profile("C1", 1, (8,), 1, replicas=1, world=64, slots=3, decode_layout="l64", engine_world=32,
                  max_active=1),
    "C1DP": Profile("C1DP", 1, (8,), 1),  # today's C1 (2 replicas x 32, decode on the TP8 x DP4 layout): the control
    # C2 / C4 plan 1: the 64-rank latency decode at 2 / 4 rows (one request per (half, DP group); plan 1 prefill split:
    # the wave's requests alternate halves (C2: one per half, C4: groups 0 / 1 of each half) and prefill in parallel,
    # then decode together in one N-row bucket)
    "C2": Profile("C2", 2, (8,), 1, replicas=1, world=64, slots=2, decode_layout="l64", engine_world=32,
                  max_active=2, l64_rows=2),
    "C2DP": Profile("C2DP", 2, (8,), 1),  # today's C2 layout: the control
    "C4": Profile("C4", 4, (8,), 1, replicas=1, world=64, slots=2, decode_layout="l64", engine_world=32,
                  max_active=4, l64_rows=4),
    "C4DP": Profile("C4DP", 4, (8,), 1),  # today's C4 layout: the control
    # C8 plan 1 (glm-8k1k-c8): the 64-rank latency decode at 8 rows (one request per scheduler group = (half, DP
    # group): 4 requests prefill on each half in parallel, then the wave decodes in one 8-row step; [128, R, 32]
    # all_reduce sums, C4 plan 2). Latency slots 1 + 8 (scratch + one per group).
    "C8L64": Profile("C8L64", 8, (8,), 1, replicas=1, world=64, slots=2, decode_layout="l64", engine_world=32,
                     max_active=8, l64_rows=8),
    "C8DP": Profile("C8DP", 8, (8,), 1),  # today's C8 layout (2 replicas x 32, TP8 x DP4 decode): the control
    # c8-mtp plan 1 (glm-8k1k-c8-mtp): C8 on the 2 x 32 layout (TP8 x DP4, EP32; one request per DP group, as C8DP)
    # with MTP (engine/spec.py): every iteration verifies k + 1 rows per request in one TP-divisible 8-row bucket (the
    # plain decode's smallest), request slot s's rows at (k + 1) (s - 1) ..; slots are reused lowest-first, so a
    # request always sits in slot 1 of its group. The l64 C8 of glm-8k1k-c8 is C8L64. NOTES "c8-mtp plan 1".
    # k = 3 (AL 3.00; glm-8k1k-c8-mtp-r1 plan 2): 4 verify rows per group, pipelined iteration 34.2 ms vs k = 1's
    # 29.25 (c8-mtp j4: 11.4 vs 15.7 ms per committed token). c8-mtp j4 saw k 3 miss prompt 5 of the passkey set in
    # DP group 3 of either replica (2 of 64 placement cells); GLM_MTP=1 serves the k = 1 arm (the previous default).
    "C8": Profile("C8", 8, (8,), 1, mtp_k=3, spec_rows=(8,)),
    "C16": Profile("C16", 16, (8,), 2),
    "C32": Profile("C32", 32, (8,), 4),
    "C64": Profile("C64", 64, (8,), 8),
    "C128": Profile("C128", 128, (8, 16), 16),
}
PROFILE_ENV = "GLM_PROFILE"  # set by the frontend from `--profile` for its rank processes


def profile(name: str | None = None) -> Profile:
    """The named profile, else this process's (GLM_PROFILE, set by the frontend; default R1)."""
    return PROFILES[name or os.environ.get(PROFILE_ENV) or PROFILE]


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

# gpu-mtp plan 4 stage 3 (task glm-8k1k-i15-gpu-mtp, CANDIDATE_CONTRACT "MTP"): MTP speculative decode. The decode
# phase of a wave runs one verify iteration per launch (engine/spec.py): k + 1 rows per request, device acceptance, the
# MTP layer's draft(s), one iteration in flight. GLM_MTP_ACCEPT "real" (default; exact greedy acceptance) | "synthetic"
# (the measure: a from deterministic error diffusion to GLM_MTP_AL_TABLE[k]); /config reports mtp_draft_tokens /
# mtp_al, /state.spec the counters. c8-mtp plan 1: k is the profile's (Profile.mtp_k, 0 = the plain engine);
# GLM_MTP=<k> overrides it on any profile (0: the plain engine; tests, A/B probes).
MTP_ACCEPT = os.environ.get("GLM_MTP_ACCEPT", "") or "real"
MTP_AL_TABLE_DEFAULT = {"1": 1.86, "2": 2.52, "3": 3.0, "4": 3.35, "5": 3.6, "6": 3.79, "7": 3.93, "8": 3.99}
SPEC_ROWS = (16, 32)  # verify rows per DP group of the C 128 service (2 x 8 / 16 requests); a profile may set its own
# Stage 3d: the verify iteration's context buckets (a 1024-token ladder over the 8k1k decode contexts 6554..9216; a
# shorter context reads the 7680 bucket, its positions beyond the request masked as in every bucket): 6 compiled spec
# shapes instead of 18, ~0.2 GiB of NEFF code / collective rings per rank less (j18: the warm-up's second 8192-row
# prefill ran out of HBM with all 18 loaded). The cap probe shapes (8704, 9216) are buckets of it.
SPEC_CONTEXT_BUCKETS = (7680, 8704, 9216)


def mtp_k(prof: Profile | None = None) -> int:
    """MTP draft tokens of this launch: GLM_MTP=<k> if set (0: the plain engine; 1 on a profile without MTP: the C 128
    k = 1 service of gpu-mtp plan 4), else the profile's."""
    env = os.environ.get("GLM_MTP", "")
    if env:
        return int(env)
    return (prof or profile()).mtp_k


def mtp_al(prof: Profile | None = None) -> float:
    """The frozen acceptance length of mtp_k (GLM_MTP_AL_TABLE, the evaluator's; else the contract's table)."""
    k = mtp_k(prof)
    if not k:
        return 1.0
    raw = os.environ.get("GLM_MTP_AL_TABLE", "")
    table = json.loads(raw) if raw else MTP_AL_TABLE_DEFAULT
    return float(table[str(k)])


def spec_config(prof: Profile | None = None) -> dict | None:
    """The scheduler's spec settings (None without MTP); raises on an unknown accept mode."""
    k = mtp_k(prof)
    if not k:
        return None
    if MTP_ACCEPT not in ("real", "synthetic"):
        raise ValueError(f"GLM_MTP_ACCEPT must be 'real' or 'synthetic', got {MTP_ACCEPT!r}")
    return {"mode": MTP_ACCEPT, "al": mtp_al(prof), "k": k}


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


def topology(prof: Profile | None = None) -> tuple[int, int]:
    """(ranks per replica, tp) of this launch (the profile's layout; the CPU stub's own)."""
    if stub_enabled():
        return int(os.environ.get("GLM_STUB_WORLD", "4")), int(os.environ.get("GLM_STUB_TP", "1"))
    prof = prof or profile()
    return prof.world, prof.tp


def engine_config(world: int | None = None, tp: int | None = None, prof: Profile | None = None):
    from glmflash.neuron.engine.config import EngineConfig

    prof = prof or profile()
    w, t = topology(prof)
    if prof.engine_world and not stub_enabled():
        w = prof.engine_world  # C1 plan 1: the Engine's (prefill) layout is a half of the service replica
    stub_dp = stub_enabled() and prof.decode_layout != "dp"  # the CPU stub runs an "l64" profile on today's layout
    return EngineConfig(world=world or w, tp=tp or t, layers=None, slots=SLOTS if stub_dp else prof.slots, cmax=CMAX,
                        prefill_buckets=PREFILL_BUCKETS, decode_buckets=prof.decode_buckets,
                        context_buckets=CONTEXT_BUCKETS,
                        decode_layout="dp" if stub_enabled() else prof.decode_layout, l64_rows=prof.l64_rows,
                        halves=prof.world // prof.engine_world if prof.engine_world and not stub_enabled() else 1,
                        mtp_k=mtp_k(prof), spec_rows=prof.spec_rows or SPEC_ROWS,
                        spec_context_buckets=SPEC_CONTEXT_BUCKETS)


def warm_shapes(ecfg, chunk: int = CHUNK) -> list[tuple[str, int, int]]:
    """Exactly the shapes the scheduler can launch. Prefill chunks start at multiples of `chunk`, so a prefill step is
    (T, bucket(min(start + T, cmax))) for a chunk-aligned start; decode is (B, C) for every decode and context bucket
    (every bucket of the profile, whatever the row cap: R1's cap probe runs bucket 16; plan 27: a C<N> profile's
    ecfg holds only the buckets it can launch). Plan 7: a decode shape's step is the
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

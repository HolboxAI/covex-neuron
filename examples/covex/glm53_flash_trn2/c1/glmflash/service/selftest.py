"""Startup self-test of every new device path (rounds 3, 4, 8 and later), run by every engine rank after `Engine`
construction and before warm-up: standalone regions without collectives on the rank's own shard, using the rank's Engine
weights on device (no second Engine); the CPU fp32 references load the same shard from the checkpoint.

Tests (each once per rank; rel err vs the CPU fp32 torch reference <= TOL = 2e-2):
  moe_m32, moe_m64  the decode-MoE NKI kernel (round 4: `moe.routed_fp8_active` = `row_items` work items + the
                    routed-row kernel `moe_fp8_rows_tkg`) at M = 32 / 64 gathered rows on layer 3's local experts (this
                    rank's EP shard: round 13, its 9 experts of the placement table `moe_placement.experts(3, rank)`),
                    with (a) the layer's real router routing (fp32 router + bias, x2.5) of synthetic normed rows, (b)
                    every local expert active and (c) a hot expert routed from all M rows (several work items of one
                    expert). Round 13: case (a) runs the production slot mapping on device in the same region as the
                    kernel (`_moe_router_region`: `moe.local_affinities_dense(wts, ids, slot_ids)` + the kernel, from
                    the CPU router's (wts, ids)); the device's affinities must equal the independent plain-Python
                    mapping from the table (`moe_placement.python_affinities`) bit for bit, else the case scores inf;
                    (b) and (c) give the affinities directly (unchanged). Reference: exact FP8 x block-scale dequant in
                    fp32 of this rank's 9 table experts, fp32 matmuls, clamped SwiGLU x routing weight rounded once to
                    bf16 (the kernel's one rounding), fp32 down + sum.
                    i15 plan 21: moe_m64_router also runs the decode routing kernel (`moe.route_tables`, debug outputs)
                    on its rows with rows 14-15 of every 16 padded (`route_case_check`): the exact top-8 of its own fp32
                    choice values (lower id on ties), padded rows 0, the tables bit for bit `row_items` /
                    `first_item_expert` of its own aff, a set differing from the fp64 reference only at a near tie, and
                    its weights against the CPU torch router's (the case's score is the larger rel err; inf on a failed
                    exact check).
  dsa_b8, dsa_b16   DSA decode with the pooled-key cache at B = 8 (7 rows + 1 padded row) / 16 rows (layer 3, this
                    rank's TP head shard) at C = cmax over contexts of 2100-9100 tokens (exact top-512 live), half the
                    rows at pool-completing positions (pos % 4 == 3) whose cached pool holds garbage before the step.
                    Round 8: the production decode path (`dsa.dsa_forward` default: the sparse NKI attention kernel over
                    each row's gathered selected pools + the open pool's tail, after the nkilib compaction) runs here;
                    each test adds a case `<test>_edge` at C = cmax with a fresh-slot row (pos 0-2: the tail only), a
                    first-pool row (pos 3), rows with < 512 visible pools (pos 1200, 2045), exactly 512 (pos 2047) and
                    513 (pos 2051), pool-completing rows at long contexts, the last position (pos cmax - 1) and a
                    padded row (`dsa_edge_inputs`).
                    Reference (fp32): the step's projections, pooled keys recomputed from the caches, scores; the
                    device's selection must equal the exact top-512 rule on the device's own scores; today's dense
                    attention (`dsa.mla_attention` over cache[:C], fp32) over the device's selection. rel err =
                    max(scores over visible pools, completed-pool scores, outputs); inf if any row's output (padded rows
                    included) is not finite.
  mhc_b8, mhc_b16   (round 4) the fused decode mHC kernels (`mhc.hc_pre` + `mhc.hc_post` for N <= 16 rows: `mhc_nki`)
                    at decode bucket 8 / 16: the served per-rank rows N = B / tp (1 / 2) and N = 8 / 16, each with
                    layer 3's attention and FFN mHC weights; round 13: hc_post takes the production fp32 block output y
                    (the engine's fp32 reduce-scatter sum). Reference: `glmflash.reference.ops` hc_weights /
                    hc_collapse / hc_expand in fp32. rel err = max(collapsed, post, comb, hc_post output).
  kda_prefill       (round 9, appended) the KDA prefill NKI kernel: the production `kda.kda_prefill` (default impl
                    "nki": torch in-projection / conv / one-hot conv state / o_proj around
                    `kda_prefill_nki.kda_prefill_tkg` on grid 2) at T = 2048 (round 9's served bucket; the KDA cases
                    keep it since the served chunk became 4096 in round 13: one token block at tp 8) on layer 4 (KDA +
                    MoE), this rank's TP head shard, with a non-zero incoming conv and ssm: case kda_prefill_t2048
                    (n_valid 2048) and kda_prefill_pad1500 (n_valid 1500: the padding starts inside a 64-token chunk).
                    Reference: today's torch prefill math (`kda.kda_prefill_reference`: impl "torch" with every weight,
                    input and state in fp32, CPU) on the same shard. rel err = max(partial over the valid rows, new ssm,
                    new conv); inf if any output (padded rows included) is not finite.
                    Plan 5: the default kernel is `kda_prefill_nki.kda_prefill_tkg2` (round 10's math, pipelined
                    across chunks); this test and kda_vs_torch are its startup self-test (T 2048 = its largest launch:
                    one token block at tp 8; the engine's T 4096 chunk is two launches).
  kda_vs_torch      (round 10, appended) the production NKI block against the compiled torch block ON DEVICE: the
                    kda_prefill region (default impl "nki") and a region of `kda.kda_prefill(..., impl="torch")` (the
                    engine's path before round 9; neuronx-cc keeps its gate products f_b(f_a) and g_b(g_a) fp32, which
                    makes it the kernel's numerical reference, Tick 10) on the same rank shard, layer 4, and the same
                    inputs: T 2048 with a non-zero incoming conv and ssm, the in-projection input rows x
                    KDA_VS_TORCH_SCALE (5: a kernel that rounds the gate products to bf16 then misses the state limit
                    by > 6x on every shard, glmflash/neuron/tests/test_kda_vs_torch.py), cases kda_vs_torch_t2048
                    (n_valid 2048) and kda_vs_torch_pad1500 (n_valid 1500). Limits (KDA_VS_TORCH_LIMITS): new ssm rel
                    <= 1e-4, partial rel over the valid rows <= 1.5e-3, new conv bitwise equal (both blocks share the
                    torch front). The case logs both rel errs and scores max(ssm rel / 1e-4, partial rel / 1.5e-3),
                    inf if the conv states differ or any output of either block (padded rows included) is not finite;
                    it passes iff the score <= 1 (`tol_of`: every other test passes iff its rel err <= TOL).
  kda_decode_vs_torch (round 11, appended) the KDA decode NKI kernel against the compiled torch decode block ON DEVICE:
                    a region of the production decode (`kda.kda_decode` default impl "nki": torch in-projection +
                    barrier, `kda_decode_nki.kda_decode_tkg` reading each row's conv / ssm slot from the pools by
                    scalar-offset DMAs, torch o_proj; then the engine's pool writes `pool[slots] = new`) and the same
                    region with impl "torch" (the round-10 decode block: gathers `pool[slots]`; compiled, it keeps the
                    gate products fp32), on this rank's layer-4 shard, FRESH test pools (not the engine's; every slot
                    non-zero conv and ssm) and distinct slots (a seeded permutation of 1..S-1), the in-projection input
                    rows x KDA_DEC_SCALE (10: a bf16-rounded gate product then misses the state limit by >= 5.3x on
                    every tp-8 shard at both B, glmflash/neuron/tests/test_kda_decode_vs_torch.py); cases
                    kda_decode_vs_torch_b8 (B 8) and kda_decode_vs_torch_b16 (B 16). Limits (KDA_DEC_LIMITS, = round
                    10's): new ssm rel <= 1e-4, partial rel <= 1.5e-3, new conv bitwise equal (both blocks share the
                    torch in-projection + barrier, so `yin` is identical); score max(ssm rel / 1e-4, partial rel /
                    1.5e-3), inf if the conv states differ or any output of either region is not finite; passes iff the
                    score <= 1.
  dsa_front_vs_torch (round 14, appended after kda_decode_vs_torch; DSA_FRONT_TESTS) the NKI DSA decode front against
                    the compiled torch DSA decode block ON DEVICE: the production region `_dsa_region` (dsa_forward
                    default: front "nki", one kernel reads pk[slots, :C/4], scores in fp32, selects the exact top 512
                    and builds round 8's gather list) and `_dsa_torch_region` (front "torch": torch scores,
                    select_pools, compact_pools, decode_kernel_args), both with round 8's attention kernel, on layer
                    3, this rank's shard and fresh device copies of the same host caches (seeds rank-independent;
                    `dsa_front_inputs`):
                    cases dsa_front_vs_torch_b8 / _b16 (long contexts at every pool phase, garbage in the open and
                    future pk pools, designed exact ties: DSA_FRONT_TIES copies of one pooled key straddling the
                    512-th score, a padded row), dsa_front_vs_torch_b8_edge / _b16_edge (pos 0-2, pos 3, the first
                    decode after a prefill chunk ending pool-aligned and mid-pool with pk as prefill leaves it, < 512 /
                    = 512 / 513 visible pools, the last position, a padded row) and dsa_front_vs_torch_c2048 (B 8, the
                    C 2048 bucket: the static visible-only path). Near-tie guard: a case re-seeds (at most
                    DSA_FRONT_RESEEDS times) while the torch block's device scores have min |s - kth| over s != kth
                    below DSA_FRONT_TIE_GAP (1e-5) x the row's max |score| (it never reads the NKI outputs; exact ties
                    stay in). Limits: selected pool sets equal on the valid rows, the caches (lat, ik, ig, pk)
                    bitwise equal after the step, every row of both outputs finite, the NKI selection the exact rule
                    (`select_pools`) on its own scores, layer output rel <= 1.5e-3 (DSA_FRONT_Y_LIMIT); score y rel /
                    1.5e-3 (inf on any exact check), passes iff <= 1. Probe diagnostics (logged, no verdict): max
                    |dscore|, the smallest boundary gap, and whether the torch block's scores are closer to CPU fp32
                    scores built with an fp32 or a bf16-rounded q_idx (`dsa_front_qidx_probe`).
                    Round 14 also moves dsa_b8 / dsa_b16 (+ _edge) onto the NKI front (their region is the production
                    path; codes unchanged).
  round 17 changes kda_decode_vs_torch (same cases, limits and codes) to the fused decode kernel: the production region
                    (`kda.kda_decode` default impl "nki": ONE kernel from the layer input rows x to the fp32 o_proj
                    partials, `kda_decode_fused_nki.kda_decode_fused_tkg`, + the engine's pool writes; it also returns
                    the kernel's own in-projection output yin) against the compiled torch decode block run FROM THE
                    KERNEL'S yin (`kda.kda_decode_from_yin`: gathers `pool[slots]`, the round-10 block after its
                    in-projection; compiled, it keeps the gate products fp32) on the same shard, fresh pools, slots
                    and x10 inputs, limits unchanged (new ssm rel <= 1e-4, partial rel <= 1.5e-3, conv bitwise: both
                    conv states derive from the kernel's yin). The partial is compared at the reference's own output
                    precision (if every value of the compiled block's partial is bf16, the kernel's fp32 partial is
                    rounded once to bf16 first; logged). Plus the in-projection check (inf on failure): the kernel's
                    yin against the compiled torch GEMM `F.linear(x, w_in)` (round 11's production form, in the
                    reference region): every element within 1 bf16 ulp of the larger magnitude, beyond it only by the
                    fp32 accumulation-order allowance 2^-16 sum_k |x_k w_k| (cancellations near zero), and rel <= 2e-3
                    (KDA_DEC_INPROJ).
  mhc_norm_vs_torch (round 17, appended after dsa_front_vs_torch; MHC_NORM_TESTS) the fused mHC block-boundary kernels
                    (`mhc.hc_pre_norm` = hc_pre + the block's RMS norm, `mhc.hc_post_pre_norm` = the attention
                    block's hc_post + the FFN block's hc_pre + norm; `mhc_nki.hc_pre_norm_tkg` /
                    `hc_post_pre_norm_tkg`) at N 1 / 2 / 8 / 16 rows, layer 3's weights (case _attn: the engine's
                    boundary, attention weights + input_layernorm then FFN weights + post_attention_layernorm; case
                    _ffn: the weight sets swapped), with the fp32 block output y, against the compiled torch
                    composition of the round-4 kernels and the torch norm (production before round 17: hc_pre ->
                    common.rms_norm, hc_post -> hc_pre -> common.rms_norm) and the fp32 reference (`reference.ops`
                    hc_weights / hc_collapse / hc_expand, rms_norm in fp32). Exact checks (inf on failure): every
                    coefficient (pre | post | comb of both blocks) and the new streams bitwise equal to the round-4
                    kernels' (the same math, shared helpers), the block inputs h within rel MHC_NORM_H_LIMIT (1e-2) of
                    the compiled torch norm (whose rsqrt precision is the compiler's; the max ulp difference is
                    logged); the case's value is the max rel err against the fp32 reference (h, post, comb, new
                    streams, h of the next block), which passes at <= TOL.
                    Round 19 (plan 1): the region runs the production `mhc.DECODE_IMPL` kernels (fused20:
                    `hc_pre_norm20_tkg`, `hc_post_pre_norm20_tkg`) and + block b's `mhc.hc_post_cf` (`hc_post20_tkg`)
                    with a second fp32 y3; their projection sums in another fp32 order, so the reference is the
                    round-4 kernels ON THE PRODUCTION REGION'S OWN INTERMEDIATE INPUTS (hc_pre on the streams and on
                    the new streams, hc_post on the production coefficients), and the exact checks are: coefficients
                    the same on every partition bit for bit, every new stream element (both hc_posts) bitwise the
                    round-4 hc_post kernel on the same coefficients, the coefficients within MHC_COEF_LIMIT (1e-5,
                    elementwise, floor 1e-2) of round 4's on the same streams, h within MHC_NORM_H_LIMIT; the value is
                    the max rel err against the fp32 reference chain (+ streams3), <= TOL.
  moe_prefill_m4096, moe_prefill_m16384 (round 15's moe_prefill case, round 16: at both shapes; round 18: appended
                    after mhc_norm_vs_torch; MOE_PREFILL_TESTS) the prefill FP8 MoE kernel
                    (`moe_fp8_prefill_nki.moe_fp8_prefill`: each active local expert's FP8 bytes streamed once,
                    on-chip block dequant into a sliced 32 KiB panel, grouped GEMM over 128-row tiles, h exchanged
                    through shared HBM) ON DEVICE at the self-test's M 4096 and the engine's M 16384 (MOE_PREFILL_M:
                    4 groups x the 4096-token chunk; each M compiles its own region, so a region that does not compile
                    at either shape fails here within minutes) on layer 3's local experts (this rank's 9 table
                    experts), as one region from a routing (wts, ids) through the production slot mapping
                    (`moe.local_affinities` on the rank's `slot_ids`) + `moe.routed_fp8_prefill` (the mapping kernels
                    + the kernel) onto a shared partial `sh` (random fp32): cases <test>_router (the layer's real
                    router routing, fp32, of synthetic normed rows) and <test>_hot (one local expert routed from every
                    row: M / 128 tiles of one expert, + random other experts; ids built as top-8 lists). The device's
                    affinities must equal the plain-Python table mapping (`moe_placement.python_affinities`) bit for
                    bit and every unrouted row must equal sh bit for bit, else the case scores inf. Reference (sparse,
                    fp32, few threads: 64 ranks share the host CPU): the compiled torch routed-expert math (weights
                    bf16(fp8 x s), fp32 GEMM outputs, clamped SwiGLU x routing weight rounded once to bf16, fp32 down +
                    sum onto sh) on a sample of routed rows that holds the first row of every 128-row tile of every
                    active expert (a dropped or misplaced tile is caught) and each expert's last row, + evenly spread
                    rows.
                    i15 plan 2: + case moe_prefill_m16384_pad (test moe_prefill_m16384, after its hot case): padded
                    rows leave the MoE. Four 4096-row groups with MOE_PREFILL_PAD_NS valid rows (a full chunk, two
                    tails, an idle group), the layer's real router routing, the weights masked ON DEVICE by the
                    production `moe.keep_routing` with the rows' validity, then the same mapping + kernel region. Exact
                    checks (inf on failure): the device mapping equals the plain-Python table mapping of the masked
                    routing bit for bit (every padded row's affinities 0), every padded row's output equals sh bit for
                    bit (no routed work), every valid row's output equals the unmasked call's (keep all ones) bit for
                    bit; the value is the routed rel err on sampled routed rows, <= TOL.
  dsa_prefill       (plan 6, appended after moe_prefill_m16384; DSA_PREFILL_TESTS) the production DSA prefill path ON
                    DEVICE: `dsa_forward` at the served chunk T 4096 (attn "auto": the NKI prefill attention
                    `dsa_prefill_nki.dsa_prefill_attn` over cache[slot, :C] with the exact selection as a bias, the
                    largest shapes the engine runs) on layer 3, this rank's shard, random host caches: cases
                    dsa_prefill_c8192 (start 4096, C 8192 < cmax: the kernel's key-tile skipping) and
                    dsa_prefill_c9216_pad (start 8192, C = cmax, 1000 valid rows + padded rows past C: no skipping).
                    The device's pool selection must be the exact top-512 rule on its own scores (inf otherwise), y
                    finite on every row; the value is the max rel err of the scores and y against the CPU fp32
                    reference (the retained dense masked attention, `dsa.mla_attention`, over the device's
                    selection) on DSA_PREFILL_ROWS sampled valid rows, which passes at <= TOL.
Every case logs `SELFTEST PASS|FAIL <name> <rel_err>` (kda_vs_torch, kda_decode_vs_torch, dsa_front_vs_torch: its
score).

Round 13, the determinism test (`run_determinism`, DET_TESTS: one case each), run by every rank of a replica AFTER
warm-up and before the cap probe, through the production `Engine.prefill_launch` / `decode_launch` only (no extra
region): the outputs of a step are this rank's final residual streams of its rows (`StepHandle.streams`, read back
as bits) plus the step's ids (`collect`).
  determinism_prefill     a fixed synthetic chunk of the served prefill bucket (4096 tokens, `det_chunk`) at start 0
                          into slots 1..16 of every DP group (16 prefill steps): every output equals the first, bitwise.
  determinism_decode_b16  B 16 (slots 1..16) at pos 4096, distinct tokens (`det_token`), run twice from identical
                          non-zero states: the slots are restored by re-prefilling them (the DSA caches below pos 4096
                          and the KDA states equal the prefill's; position 4096 is rewritten by the step itself); the
                          two outputs and every re-prefill's output (against the prefill reference) are bitwise equal.
  determinism_decode_b8   the same with B 8 (slots 1..8).
  Plan 7: with the decode block regions on (engine.DECODE_BLOCKS), each decode case also runs the step once more with
  the per-layer decode regions (DECODE_BLOCKS False, the parent revision's decode) from the same re-prefilled states;
  its outputs must equal the block regions' bitwise (one per-layer compile per B at the case's shape).
The local verdicts are summed over the replica's gloo world (`combine`): a case scores the number of ranks whose bits
differ and passes iff 0 (`tol_of`: 0), logged as `SELFTEST PASS|FAIL determinism_<case> <score>` on every rank; on a
failure every rank exits with the case's code. The prefill case also logs (no verdict) whether the DP groups' outputs
agree bit for bit (the same chunk in every group). About 48 prefill + 4 decode steps (~1.5 min on device); one progress
message per case keeps the warm-up stall watchdog fed; each case's watchdog is DET_TIMEOUT_S (300 s: warmed shapes
only, no compile). The CPU stub engine runs the same test (TEST-ONLY:
GLM_SELFTEST_INJECT=<case>:fail makes its last rank's outputs of that case differ on repeats; :error / :timeout raise /
hang inside the case).

Exit codes (the rank exits with the code; the frontend exits with the same one, so "service exited N" names the path):
  code = 20 + 3 * test_index + kind, tests (moe_m32, moe_m64, dsa_b8, dsa_b16, mhc_b8, mhc_b16), kinds (fail: rel err >
  TOL or not finite or a non-exact selection, error: an exception, including an NRT fault, timeout: the test's watchdog
  fired):
    moe_m32 20 / 21 / 22, moe_m64 23 / 24 / 25, dsa_b8 26 / 27 / 28, dsa_b16 29 / 30 / 31, mhc_b8 32 / 33 / 34,
    mhc_b16 35 / 36 / 37;
  38: the CPU-side setup (reference shard, inputs) failed before any device path ran;
  round 9 (KDA_TESTS, appended after the setup code: every earlier code unchanged): kda_prefill 39 / 40 / 41;
  round 10 (appended to KDA_TESTS: every earlier code unchanged): kda_vs_torch 42 / 43 / 44;
  round 11 (appended to KDA_TESTS: every earlier code unchanged): kda_decode_vs_torch 45 / 46 / 47;
  round 13 (DET_TESTS, appended after them: every earlier code unchanged): determinism_prefill 48 / 49 / 50,
    determinism_decode_b16 51 / 52 / 53, determinism_decode_b8 54 / 55 / 56;
  round 14 (DSA_FRONT_TESTS, appended after the determinism codes; the test runs before warm-up, after the KDA tests):
    dsa_front_vs_torch 57 / 58 / 59;
  round 17 (MHC_NORM_TESTS, appended after them; the test runs before warm-up, after dsa_front_vs_torch):
    mhc_norm_vs_torch 60 / 61 / 62;
  round 16 (MOE_PREFILL_TESTS; round 18 merges rounds 16 and 17: appended after round 17's codes, every earlier
  code unchanged; the tests run before warm-up, after mhc_norm_vs_torch):
    moe_prefill_m4096 63 / 64 / 65, moe_prefill_m16384 66 / 67 / 68;
  plan 6 (DSA_PREFILL_TESTS, appended after them, every earlier code unchanged; the test runs last before warm-up):
    dsa_prefill 69 / 70 / 71;
  plan 4 of i15 (PIPE_DET_TESTS, appended after them; the case runs after the round-13 determinism cases, only with the
  worker's pipelined decode loop): determinism_pipeline 72 / 73 / 74.
The watchdog (TIMEOUT_S per test, sized for a cold compile of the test's region with every rank waiting on the shared
compile cache; kda_vs_torch compiles one new region, the torch block, and reuses kda_prefill's; kda_decode_vs_torch
compiles four small decode regions (NKI and torch at B 8 and 16), well inside 900 s: round 10's cold T 2048 torch
region compiled and ran in 26 s; dsa_front_vs_torch compiles the torch block at B 8 / 16 (C = cmax) and both blocks at
B 8, C 2048, and reuses dsa_b8 / dsa_b16's NKI regions; round 17: kda_decode_vs_torch compiles the fused region and
the torch-from-yin region at B 8 and 16, mhc_norm_vs_torch two small mHC regions per N; round 16: moe_prefill_m4096 /
_m16384 each compile one region, the mapping kernels and the prefill kernel at their M: the device-free
region-compile gate (scripts/region_compile_gate.py) compiles each in ~1 min on a 4-vCPU host, and the cases run in
seconds, well inside TIMEOUT_S) runs in a thread: device waits release the GIL.
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Callable, NamedTuple

TOL = 2e-2
TESTS = ("moe_m32", "moe_m64", "dsa_b8", "dsa_b16", "mhc_b8", "mhc_b16")
KINDS = ("fail", "error", "timeout")
CODE_BASE = 20
SETUP_CODE = CODE_BASE + len(TESTS) * len(KINDS)  # 38
KDA_TESTS = ("kda_prefill", "kda_vs_torch", "kda_decode_vs_torch")  # codes from KDA_CODE_BASE, after the setup code
#   (round 9: kda_prefill; round 10: kda_vs_torch appended; round 11: kda_decode_vs_torch appended; earlier codes
#   unchanged)
KDA_CODE_BASE = SETUP_CODE + 1  # 39
# round 13: the determinism test after warm-up (`run_determinism`), codes appended after the KDA tests (48-56)
DET_TESTS = ("determinism_prefill", "determinism_decode_b16", "determinism_decode_b8")
DET_CODE_BASE = KDA_CODE_BASE + len(KDA_TESTS) * len(KINDS)  # 48
DET_DECODE_ROWS = {"determinism_decode_b16": 16, "determinism_decode_b8": 8}  # case -> decode rows B (slots 1..B)
DET_SLOTS = 16  # the prefill case fills slots 1..16 of every DP group
DET_TIMEOUT_S = min(float(os.environ.get("GLM_SELFTEST_TIMEOUT_S", "900")), 300.0)  # per determinism case: warmed
#   shapes only (no compile), ~30 s per case on device, so a hang exits within 5 minutes
TIMEOUT_S = float(os.environ.get("GLM_SELFTEST_TIMEOUT_S", "900"))
LAYER = 3  # first MoE layer; also a DSA layer (and its mHC weights)
MOE_ROUTINGS = ("router", "all9", "hot")
MHC_ROWS = {"mhc_b8": (1, 8), "mhc_b16": (2, 16)}  # per-rank rows: the served B / tp and B itself
KDA_LAYER = 4  # round 9: a KDA (+ MoE) layer
KDA_T = 2048  # the KDA cases' calibrated T (rounds 9-11; the served prefill chunk is 4096 since round 13)
KDA_CASES = {"kda_prefill_t2048": 2048, "kda_prefill_pad1500": 1500}  # case -> n_valid (1500: inside a 64-token chunk)
KDA_VS_TORCH_CASES = {"kda_vs_torch_t2048": 2048, "kda_vs_torch_pad1500": 1500}  # round 10: case -> n_valid
KDA_VS_TORCH_SCALE = 5.0  # round 10: in-projection input rows x5 (the weakest integer scale with >= 5x separation)
KDA_VS_TORCH_LIMITS = {"ssm": 1e-4, "out": 1.5e-3}  # round 10: NKI vs compiled torch block (conv: bitwise equal)
KDA_DEC_CASES = {"kda_decode_vs_torch_b8": 8, "kda_decode_vs_torch_b16": 16}  # round 11: case -> decode rows B
KDA_DEC_SCALE = 10.0  # round 11: in-projection input rows x10 (the weakest integer scale with >= 5x state separation)
KDA_DEC_LIMITS = {"ssm": 1e-4, "out": 1.5e-3}  # round 11: NKI vs compiled torch decode block (conv: bitwise equal)
# round 17: the fused kernel's yin vs the compiled torch in-projection GEMM: <= 1 bf16 ulp per element (of the larger
# magnitude) + the fp32 accumulation-order allowance at cancellations (x sum_k |x_k w_k|), rel <= 2e-3
KDA_DEC_INPROJ = {"ulps": 1, "cancel": 2.0 ** -16, "rel": 2e-3}
# round 14: the NKI DSA decode front against the compiled torch DSA decode block, codes appended after the determinism
# tests (57-59); it runs before warm-up, after the KDA tests
DSA_FRONT_TESTS = ("dsa_front_vs_torch",)
DSA_FRONT_CODE_BASE = DET_CODE_BASE + len(DET_TESTS) * len(KINDS)  # 57
# round 17: the fused mHC block-boundary kernels against the compiled torch composition, codes appended after the DSA
# front test (60-62); it runs before warm-up, after dsa_front_vs_torch
MHC_NORM_TESTS = ("mhc_norm_vs_torch",)
MHC_NORM_CODE_BASE = DSA_FRONT_CODE_BASE + len(DSA_FRONT_TESTS) * len(KINDS)  # 60
MHC_NORM_ROWS = (1, 2, 8, 16)  # per-rank rows: the served B / tp (1, 2) and B 8 / 16
MHC_NORM_EPS = 1e-5  # cfg.rms_norm_eps: the block norms (the fused kernels are built for it)
MHC_NORM_H_LIMIT = 1e-2  # block input h vs the compiled torch norm (its rsqrt may be the ScalarE table, ~5e-3)
# round 19: the short-chain kernels (fused20) sum the mix projection in another fp32 order than round 4's kernel: their
# coefficients are checked against round 4's on the same streams elementwise, |d| <= MHC_COEF_LIMIT x max(|c|, 1e-2)
# (CPU simulator: <= 1.4e-6 on layers 3 / 10 / 44, N 1-16), instead of bit for bit
MHC_COEF_LIMIT = 1e-5
# C1 plan 8: the rs-folded l64 boundary kernel's coefficients against the fp32 ones of its own streams (mhc_norm_check)
MHC_COEF_FP32_LIMIT = 1e-4
# round 16: the prefill FP8 MoE kernel on device at the self-test's M 4096 and the engine's M 16384 (round 15's case at
# both shapes); round 18 (rounds 16 + 17 merged): codes appended after mhc_norm_vs_torch (63-65, 66-68), run last
MOE_PREFILL_TESTS = ("moe_prefill_m4096", "moe_prefill_m16384")
MOE_PREFILL_CODE_BASE = MHC_NORM_CODE_BASE + len(MHC_NORM_TESTS) * len(KINDS)  # 63
# plan 6: the NKI DSA prefill attention on device at the served chunk, codes appended after the MoE prefill tests (69-71)
DSA_PREFILL_TESTS = ("dsa_prefill",)
DSA_PREFILL_CODE_BASE = MOE_PREFILL_CODE_BASE + len(MOE_PREFILL_TESTS) * len(KINDS)  # 69
# plan 4 (i15): pipelined decode vs synchronous decode, a determinism case after the three round-13 cases when the worker
# runs the pipelined loop (settings.DECODE_PIPELINE), codes appended after the DSA prefill test (72-74)
PIPE_DET_TESTS = ("determinism_pipeline",)
PIPE_DET_CODE_BASE = DSA_PREFILL_CODE_BASE + len(DSA_PREFILL_TESTS) * len(KINDS)  # 72
PIPE_DET_ROWS = 8  # decode rows (slots 1..8 of every group) of its first two steps; the last row ends after step 2
PIPE_DET_STEPS = 4
DSA_PREFILL_T = 4096  # the served prefill chunk (settings.CHUNK)
DSA_PREFILL_CASES = {"dsa_prefill_c8192": (8192, 4096, 4096), "dsa_prefill_c9216_pad": (9216, 8192, 1000)}  # case ->
#   (C, start, n_valid); the second only when C == cmax (the engine's largest bucket), else at C = cmax all the same
DSA_PREFILL_ROWS = 48  # sampled valid rows of the fp32 reference (+ the first and the last valid row)
# C1 plan 1: the latency-decode layout's kernels on the rank's own latency shard (decode_layout "l64" only), codes
# after the pipeline case (75-80)
L64_TESTS = ("l64_moe", "l64_kda", "l64_rows", "l64_ar", "l64_mhc")  # C2 / C4 plan 1: l64_rows (81-83), the
#   multi-row decode's row isolation (determinism stage; profiles with l64_rows > 1); C4 plan 2: l64_ar (84-86), the
#   all_reduce cross-rank sum (`l64._rsum`, GLM_L64_SUM "ar*") at R > 1: rows bitwise independent of position / mates,
#   rank-equal (determinism stage); C1 plan 1 mHC sub-step: l64_mhc (87-89)
L64_CODE_BASE = PIPE_DET_CODE_BASE + len(PIPE_DET_TESTS) * len(KINDS)  # 75
# plan 13 (GLM_MTP=1): mtp_kda (93-95; 90-92 are selftest_mhc_prefill's), the verify's KDA chain kernel bitwise
# sequential one-row calls (partials and every row's state snapshot)
MTP_TESTS = ("mtp_kda",)
MTP_CODE_BASE = 93
# plan 6 of glm-8k1k-c1-mtp (settings.prefill_xhalf): xhalf_prefill (96-98), the cross-half wavefront prefill equals
# the sequential two-step prefill (determinism stage)
XHALF_TESTS = ("xhalf_prefill",)
XHALF_CODE_BASE = MTP_CODE_BASE + len(MTP_TESTS) * len(KINDS)  # 96
ALL_TESTS = TESTS + KDA_TESTS + DSA_FRONT_TESTS + MHC_NORM_TESTS + MOE_PREFILL_TESTS + DSA_PREFILL_TESTS  # every
#   device test before warm-up, in run order
DSA_FRONT_CASES = {  # case -> (rows B, kind): see `dsa_front_inputs`
    "dsa_front_vs_torch_b8": (8, "long"), "dsa_front_vs_torch_b16": (16, "long"),
    "dsa_front_vs_torch_b8_edge": (8, "edge"), "dsa_front_vs_torch_b16_edge": (16, "edge"),
    "dsa_front_vs_torch_c2048": (8, "c2048"),
}
DSA_FRONT_Y_LIMIT = 1.5e-3  # layer output rel (NKI vs torch); selected sets equal, caches bitwise equal
DSA_FRONT_TIE_GAP = 1e-5  # near-tie guard: min |s - kth| over s != kth below this x the row's max |score| -> re-seed
DSA_FRONT_RESEEDS = 10  # re-seeds per case at most (the guard reads only the torch block's device scores)
DSA_FRONT_TIES = 9  # designed exact ties: copies of one pooled key around the 512-th score (ranks ~508-516)
MOE_PREFILL_M = {"moe_prefill_m4096": 4096, "moe_prefill_m16384": 16384}  # test -> gathered rows M (the engine
#   routes 1024 < M <= 16384 to the kernel; its prefill step is 4 groups x 4096 = 16384)
MOE_PREFILL_ROUTINGS = ("router", "hot")  # case <test>_<routing>
MOE_PREFILL_SAMPLE = 64  # + evenly spread reference rows (besides every tile's first row and each expert's last)
MOE_PREFILL_THREADS = 2  # torch threads for the prefill references (64 ranks share the host CPU)
MOE_PREFILL_PAD_CASE = "moe_prefill_m16384_pad"  # i15 plan 2: padded rows leave the MoE (case of moe_prefill_m16384)
MOE_PREFILL_PAD_NS = (4096, 2500, 3900, 0)  # valid rows of the case's four 4096-row groups (full, tails, idle)
TEST_TOL = {"kda_vs_torch": 1.0, "kda_decode_vs_torch": 1.0}  # a test's pass bound when it is not TOL (their scores)
TEST_TOL.update({t: 0.0 for t in DET_TESTS + PIPE_DET_TESTS})  # round 13: the number of ranks whose bits differ must
#   be 0
TEST_TOL.update({t: 1.0 for t in DSA_FRONT_TESTS})
TEST_TOL["l64_rows"] = 0.0  # C2 / C4 plan 1: the number of ranks whose rows differ must be 0
TEST_TOL["l64_ar"] = 0.0  # C4 plan 2: the number of ranks whose rows differ (or that disagree / exceed L64_AR_REL) must be 0
TEST_TOL["xhalf_prefill"] = 0.0  # plan 6 (c1-mtp): the number of ranks whose state / ids differ must be 0
TEST_TOL["mtp_kda"] = 0.0  # plan 13: the number of rows whose partial or snapshot differs bitwise must be 0
TEST_TOL["l64_kda"] = 1.0  # C1 plan 1: kda_decode_vs_torch_check's score  # round 14: score max(y rel / 1.5e-3), inf on any exact check
#   (round 17's mhc_norm_vs_torch passes at rel err <= TOL against the fp32 reference, inf on any exact check)
INJECT_ENV = "GLM_SELFTEST_INJECT"  # TEST-ONLY (honored with the CPU stub engine only): "<test>:<kind>"


def tol_of(test: str) -> float:
    """The largest passing value of a test's cases (TOL = 2e-2 rel err; kda_vs_torch: score 1)."""
    return TEST_TOL.get(test, TOL)


def exit_code(test: str, kind: str) -> int:
    if test in XHALF_TESTS:
        return XHALF_CODE_BASE + len(KINDS) * XHALF_TESTS.index(test) + KINDS.index(kind)
    if test in MTP_TESTS:
        return MTP_CODE_BASE + len(KINDS) * MTP_TESTS.index(test) + KINDS.index(kind)
    if test in L64_TESTS:
        return L64_CODE_BASE + len(KINDS) * L64_TESTS.index(test) + KINDS.index(kind)
    if test in PIPE_DET_TESTS:
        return PIPE_DET_CODE_BASE + len(KINDS) * PIPE_DET_TESTS.index(test) + KINDS.index(kind)
    if test in DSA_PREFILL_TESTS:
        return DSA_PREFILL_CODE_BASE + len(KINDS) * DSA_PREFILL_TESTS.index(test) + KINDS.index(kind)
    if test in MHC_NORM_TESTS:
        return MHC_NORM_CODE_BASE + len(KINDS) * MHC_NORM_TESTS.index(test) + KINDS.index(kind)
    if test in MOE_PREFILL_TESTS:
        return MOE_PREFILL_CODE_BASE + len(KINDS) * MOE_PREFILL_TESTS.index(test) + KINDS.index(kind)
    if test in DSA_FRONT_TESTS:
        return DSA_FRONT_CODE_BASE + len(KINDS) * DSA_FRONT_TESTS.index(test) + KINDS.index(kind)
    if test in DET_TESTS:
        return DET_CODE_BASE + len(KINDS) * DET_TESTS.index(test) + KINDS.index(kind)
    if test in KDA_TESTS:
        return KDA_CODE_BASE + len(KINDS) * KDA_TESTS.index(test) + KINDS.index(kind)
    return CODE_BASE + len(KINDS) * TESTS.index(test) + KINDS.index(kind)


def describe(code: int) -> str | None:
    """Exit code -> 'selftest <test> <kind>' (None if not a self-test code)."""
    if code == SETUP_CODE:
        return "selftest setup"
    k = code - CODE_BASE
    if 0 <= k < len(TESTS) * len(KINDS):
        return f"selftest {TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - KDA_CODE_BASE
    if 0 <= k < len(KDA_TESTS) * len(KINDS):
        return f"selftest {KDA_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - DET_CODE_BASE
    if 0 <= k < len(DET_TESTS) * len(KINDS):
        return f"selftest {DET_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - DSA_FRONT_CODE_BASE
    if 0 <= k < len(DSA_FRONT_TESTS) * len(KINDS):
        return f"selftest {DSA_FRONT_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - MHC_NORM_CODE_BASE
    if 0 <= k < len(MHC_NORM_TESTS) * len(KINDS):
        return f"selftest {MHC_NORM_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - MOE_PREFILL_CODE_BASE
    if 0 <= k < len(MOE_PREFILL_TESTS) * len(KINDS):
        return f"selftest {MOE_PREFILL_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - DSA_PREFILL_CODE_BASE
    if 0 <= k < len(DSA_PREFILL_TESTS) * len(KINDS):
        return f"selftest {DSA_PREFILL_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - PIPE_DET_CODE_BASE
    if 0 <= k < len(PIPE_DET_TESTS) * len(KINDS):
        return f"selftest {PIPE_DET_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - L64_CODE_BASE
    if 0 <= k < len(L64_TESTS) * len(KINDS):
        return f"selftest {L64_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - MTP_CODE_BASE
    if 0 <= k < len(MTP_TESTS) * len(KINDS):
        return f"selftest {MTP_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    k = code - XHALF_CODE_BASE
    if 0 <= k < len(XHALF_TESTS) * len(KINDS):
        return f"selftest {XHALF_TESTS[k // len(KINDS)]} {KINDS[k % len(KINDS)]}"
    return None


class Case(NamedTuple):
    name: str  # logged name
    test: str  # one of TESTS (selects the exit code)
    fn: Callable[[], float]  # runs the device path and its reference; returns the rel err


class SelfTestExit(SystemExit):
    """Raised instead of exiting when `run(..., exit=False)` (unit tests)."""


class ReplicaCommError(RuntimeError):
    """Round 13: a replica collective of the determinism test (the combine / gather over the gloo world) failed, e.g.
    because a peer rank died: not a determinism failure, so it is not mapped to a case's code; it reaches the worker,
    which exits with its warm-up stage code (the frontend then reports the dead peer's own code or a warm-up
    failure)."""


def _exit(code: int, log, exit: bool):
    log(f"SELFTEST EXIT {code} ({describe(code)})")
    if exit:
        import sys

        sys.stdout.flush()
        os._exit(code)
    raise SelfTestExit(code)


class _Watchdog:
    def __init__(self, log, exit: bool):
        self.log, self.exit, self.timer = log, exit, None
        self.fired = None

    def arm(self, test: str, timeout_s: float):
        self.cancel()
        code = exit_code(test, "timeout")

        def fire():
            self.fired = code
            self.log(f"SELFTEST FAIL {test} timeout (no result after {timeout_s:.0f} s)")
            if self.exit:
                _exit(code, self.log, True)

        self.timer = threading.Timer(timeout_s, fire)
        self.timer.daemon = True
        self.timer.start()

    def cancel(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None


def run(cases: list[Case], log, progress=None, timeout_s: float = TIMEOUT_S, exit: bool = True) -> list[dict]:
    """Run the cases in order (grouped by test); log one SELFTEST line per case; on the first failure exit with its
    code (os._exit, or SelfTestExit when exit=False). Returns the per-case records when everything passed."""
    out = []
    dog = _Watchdog(log, exit)
    cur = None
    try:
        for case in cases:
            if case.test != cur:
                cur = case.test
                dog.arm(cur, timeout_s)
            t0 = time.monotonic()
            try:
                err = float(case.fn())
            except SelfTestExit:
                raise
            except BaseException as exc:  # noqa: BLE001 - an NRT fault surfaces as a RuntimeError here
                dog.cancel()
                log(f"SELFTEST FAIL {case.name} error {type(exc).__name__}: {str(exc)[:500]}")
                _exit(exit_code(case.test, "error"), log, exit)
            if dog.fired is not None:  # exit=False: the watchdog fired while the case ran
                _exit(dog.fired, log, exit)
            secs = time.monotonic() - t0
            ok = math.isfinite(err) and err <= tol_of(case.test)
            log(f"SELFTEST {'PASS' if ok else 'FAIL'} {case.name} {err:.3e} ({secs:.1f} s)")
            rec = dict(name=case.name, test=case.test, rel_err=err, ok=ok, seconds=round(secs, 1))
            if progress is not None:
                progress(rec)
            if not ok:
                dog.cancel()
                _exit(exit_code(case.test, "fail"), log, exit)
            out.append(rec)
    finally:
        dog.cancel()
    return out


# ---------------------------------------------------------------------------------------------- stub (CPU tests)


def stub_cases(step_s: float = 0.01) -> list[Case]:
    """TEST-ONLY cases for the CPU stub engine: the same names / tests / codes, no device. GLM_SELFTEST_INJECT=
    '<test>:<kind>' makes that test fail (rel err 1.0; kda_vs_torch, kda_decode_vs_torch: score 2.0), raise, or hang
    until its watchdog fires."""
    inject = os.environ.get(INJECT_ENV, "")
    bad_test, _, bad_kind = inject.partition(":")

    def make(test):
        def fn():
            time.sleep(step_s)
            if test == bad_test:
                if bad_kind == "fail":
                    return max(1.0, 2.0 * tol_of(test))
                if bad_kind == "error":
                    raise RuntimeError(f"{INJECT_ENV}={inject}: injected error")
                if bad_kind == "timeout":
                    time.sleep(3600)
            return 0.0

        return fn

    return [Case(n, t, make(t)) for t in ALL_TESTS for n in case_names(t)]


def case_names(test: str) -> tuple:
    """The logged case names of a test (device and stub cases alike)."""
    if test.startswith("moe_m"):
        return tuple(f"{test}_{r}" for r in MOE_ROUTINGS)
    if test in MHC_ROWS:
        return tuple(f"{test}_n{n}_{which}" for n in MHC_ROWS[test] for which in ("attn", "ffn"))
    if test.startswith("dsa_b"):
        return (test, f"{test}_edge")  # round 8: + the sparse decode kernel's edge rows
    if test == "kda_prefill":
        return tuple(KDA_CASES)  # round 9: T 2048 full, padded inside a chunk
    if test == "kda_vs_torch":
        return tuple(KDA_VS_TORCH_CASES)  # round 10: the same shapes, NKI block vs compiled torch block
    if test == "kda_decode_vs_torch":
        return tuple(KDA_DEC_CASES)  # round 11: decode B 8 and 16, NKI kernel vs compiled torch decode block
    if test == "dsa_front_vs_torch":
        return tuple(DSA_FRONT_CASES)  # round 14: B 8 / 16 long contexts and edge rows, the C 2048 bucket
    if test == "mhc_norm_vs_torch":  # round 17: N 1 / 2 / 8 / 16, the engine's boundary and the swapped weight sets
        return tuple(f"{test}_n{n}_{which}" for n in MHC_NORM_ROWS for which in ("attn", "ffn"))
    if test in MOE_PREFILL_TESTS:  # round 16: the real router and a hot expert; i15 plan 2: + the padded-rows case
        return tuple(f"{test}_{r}" for r in MOE_PREFILL_ROUTINGS) + \
            ((MOE_PREFILL_PAD_CASE,) if test == "moe_prefill_m16384" else ())
    if test == "dsa_prefill":
        return tuple(DSA_PREFILL_CASES)  # plan 6: C 8192 (key-tile skipping) and C = cmax with padded rows
    return (test,)


# ---------------------------------------------------------------------------------------------- device cases


def _rel(a, b) -> float:
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    if not bool(a.isfinite().all()):
        return float("nan")
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _normed_rows(M: int, D: int, seed: int, norm_w=None):
    import torch

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, D, generator=g)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    if norm_w is not None:
        x = x * norm_w.float()
    return x.to(torch.bfloat16)


def moe_reference(x, w, aff):
    """fp32 reference of the routed partial: exact block dequant, fp32 matmuls, clamped SwiGLU x affinity in fp32
    rounded once to bf16 (the kernel's rounding before the down projection), fp32 down projection and expert sum."""
    import torch

    from glmflash.neuron.ops import moe

    y = torch.zeros(x.shape[0], x.shape[1])
    w_gu = moe.gu_natural(w)  # plan 19: the shard's gate|up tiles back to the input-major layout
    for e in range(w["w_gu"].shape[0]):
        if not bool((aff[:, e] != 0).any()):
            continue
        gu = moe.dequant_blk(w_gu[e], w["w_gu_s"][e], torch.float32)
        dn = moe.dequant_blk(w["w_dn"][e], w["w_dn_s"][e], torch.float32)
        h = moe.swiglu(x.float() @ gu) * aff[:, e:e + 1]
        y += h.to(torch.bfloat16).float() @ dn
    return y


def hot_affinities(M: int, EL: int, seed: int):
    """[M, EL] fp32 affinities with one hot expert routed from every row (several work items of one expert) and a
    random few others (weights in [0.1, 1.1))."""
    import torch

    g = torch.Generator().manual_seed(seed)
    aff = torch.zeros(M, EL)
    hot = seed % EL
    aff[:, hot] = torch.rand(M, generator=g) + 0.1
    for e in range(EL):
        if e != hot:
            rows = torch.rand(M, generator=g) < 0.15
            aff[rows, e] = torch.rand(int(rows.sum()), generator=g) + 0.1
    return aff


def all_active_affinities(M: int, EL: int, seed: int):
    """[M, EL] fp32 affinities with every local expert routed from >= 1 row (weights in [0.1, 1.1))."""
    import torch

    g = torch.Generator().manual_seed(seed)
    aff = torch.zeros(M, EL)
    for e in range(EL):
        rows = torch.rand(M, generator=g) < 0.3
        rows[(3 * e) % M] = True
        aff[rows, e] = torch.rand(int(rows.sum()), generator=g) + 0.1
    return aff


def _moe_region(x, aff, w):
    """The decode-MoE device path as one region. The output is made contiguous: routed_fp8_active returns a transposed
    view, and a region output that is a non-contiguous view cannot be read back with .cpu() on the lite route
    (NOTES.md)."""
    from glmflash.neuron.ops import moe

    return moe.routed_fp8_active(x, aff, w).contiguous()


def _moe_router_region(x, wts, ids, w):
    """Round 13: the production decode slot mapping (`moe.local_affinities_dense` of the routing ids against this
    rank's table `slot_ids`, as `moe.ffn_fp8_active` runs it after the router) plus the routed-row kernel, from a
    routing (wts [M, 8] fp32, ids [M, 8] int32), as one region. Returns (partial [M, H] fp32, aff [M, 9] fp32), both
    contiguous."""
    from glmflash.neuron.ops import moe

    aff = moe.local_affinities_dense(wts, ids, w["slot_ids"])
    return moe.routed_fp8_active(x, aff, w).contiguous(), aff.contiguous()


def _moe_route_region(x, keep, w):
    """i15 plan 21: the decode routing kernel (`moe.route_tables`, debug outputs) on the rank's device shard."""
    from glmflash.neuron.ops import moe

    return tuple(o.contiguous() for o in moe.route_tables(x, w, keep, debug=True))


ROUTE_PAD = (14, 15)  # i15 plan 21: rows t % 16 in ROUTE_PAD are padded in the route check (as an engine group)


def route_case_check(x, w_cpu, outs) -> tuple[float, dict]:
    """i15 plan 21 (in moe_m64_router): the routing kernel's debug outputs on rows x with ROUTE_PAD rows padded ->
    (score, info). Exact checks (`moe.route_audit`: the exact top-8 of its own fp32 choice values with the lower id on
    ties, padded rows 0, the tables bit for bit `row_items` / `first_item_expert` of its own aff) and against the fp64
    reference (`moe.route_vs_reference`: a differing set only at a near tie); score = the weights' rel err against the
    CPU fp32 torch router's (`moe.router` + `keep_routing` + `local_affinities`) on the rows whose sets agree,
    inf on any failed check."""
    import torch

    from glmflash.neuron.ops import moe

    M = x.shape[0]
    keep = route_keep(M)
    audit = moe.route_audit(x, w_cpu, keep, outs)
    vs = moe.route_vs_reference(x, w_cpu, outs)
    wts, ids = moe.router(x, w_cpu)
    aff_cpu, _ = moe.local_affinities(moe.keep_routing(wts, keep), ids, w_cpu["slot_ids"])  # (the loop mapping)
    sel_k = outs[8].detach().cpu() == moe.ROUTE_MARK
    sel_c = torch.zeros_like(sel_k)
    sel_c[torch.arange(M).view(M, 1), ids.long()] = True
    same = (sel_k == sel_c).all(1)
    aff_k = outs[6].detach().cpu()
    rel = _rel(aff_k[same], aff_cpu[same]) if bool(same.any()) else 0.0
    info = dict(audit=audit, vs_fp64=vs, rows_same_as_cpu=int(same.sum()), aff_rel_vs_cpu=rel)
    ok = audit["ok"] and vs["ok"] and math.isfinite(rel)
    return (rel if ok else float("inf")), info


def route_keep(M: int):
    import torch

    k = torch.ones(M, 1)
    for t in range(M):
        if t % 16 in ROUTE_PAD:
            k[t] = 0.0
    return k


def _moe_prefill_region(x, wts, ids, sh, w):
    """Round 15: the production prefill routed path from a routing (wts [M, 8] fp32, ids [M, 8] int32) as one region:
    the slot mapping `moe.local_affinities` on the rank's table `slot_ids` (as `moe.ffn_fp8_prefill` runs it after the
    router), then `moe.routed_fp8_prefill` (the nkilib mapping kernels + the FP8 prefill kernel) onto the shared
    partial sh [M, H] fp32. Returns (out [M, H] fp32, aff [M, 9] fp32), both contiguous.
    Plan 14 (the shard carries the prefill copy slot): `moe.prefill_affinities` over the 10 prefill slots (each
    expert's rows split among its holders) and the kernel on the 10-slot stacks, exactly as `moe.ffn_fp8_prefill`;
    aff is [M, 10]."""
    from glmflash.neuron.ops import moe

    if "pf_slot_ids" in w:  # plan 14: the production prefill mapping over the 10 prefill slots (9 + the copy)
        aff = moe.prefill_affinities(wts, ids, w)
        return moe.routed_fp8_prefill(x, aff, moe.prefill_weights(w), sh).contiguous(), aff.contiguous()
    aff, _ = moe.local_affinities(wts, ids, w["slot_ids"])
    return moe.routed_fp8_prefill(x, aff, w, sh).contiguous(), aff.contiguous()


def _moe_prefill_keep_region(x, wts, ids, keep, sh, w):
    """i15 plan 2: `_moe_prefill_region` on the routing weights masked by the rows' validity keep [M, 1] fp32 with the
    engine's own `moe.keep_routing` (padded rows: weights 0, so no routed work). Returns (out, aff) as it."""
    from glmflash.neuron.ops import moe

    return _moe_prefill_region(x, moe.keep_routing(wts, keep), ids, sh, w)


def prefill_hot_routing(M: int, hot_id: int, seed: int, n_experts: int = 288, k: int = 8, also: int | None = None):
    """A top-8 routing (wts [M, k] fp32: positive, sum 2.5 per row; ids [M, k] int32: distinct per row) whose first
    choice is the global expert `hot_id` on every row (the rank's hot expert: M / 128 tiles of one expert), the other 7
    random (some land on the rank's other experts). Plan 14: `also` (an expert id != hot_id) is every row's second
    choice (the rank's prefill copy: its rows split among the expert's holders), the other 6 random."""
    import torch

    g = torch.Generator().manual_seed(seed)
    ids = torch.empty(M, k, dtype=torch.int32)
    fixed = [hot_id] + ([] if also is None else [also])
    others = torch.tensor([e for e in range(n_experts) if e not in fixed])
    for t in range(M):
        ids[t, :len(fixed)] = torch.tensor(fixed, dtype=torch.int32)
        ids[t, len(fixed):] = others[torch.randperm(len(others), generator=g)[:k - len(fixed)]].to(torch.int32)
    wts = torch.rand(M, k, generator=g) + 0.1
    return wts / wts.sum(-1, keepdim=True) * 2.5, ids


def prefill_reference_rows(aff, sample: int = MOE_PREFILL_SAMPLE):
    """The rows the prefill cases compare: for every active local expert the first row of each of its 128-row tiles
    (its routed rows in ascending order, as the kernel's mapping tiles them) and its last row, plus `sample` evenly
    spread rows. -> sorted int64 ids."""
    import torch

    M, EL = aff.shape
    ids = set(range(0, M, max(1, M // sample)))
    for e in range(EL):
        rows = torch.nonzero(aff[:, e] != 0).view(-1)
        if len(rows):
            ids.update(rows[::128].tolist())
            ids.add(int(rows[-1]))
    return torch.tensor(sorted(ids), dtype=torch.int64)


def moe_prefill_reference(x, w, aff, sh, rows):
    """The compiled torch routed-expert math on `rows` (fp32 on CPU): sh[rows] + sum over each row's local experts of
    bf16(silu(min(g, 10)) * clamp(u, -10, 10) * aff) @ W_dn with W = bf16(fp8 x s) (`moe.dequant_blk`, bf16) and fp32
    GEMM outputs. -> [len(rows), H] fp32."""
    import torch

    from glmflash.neuron.ops import moe

    xs, a = x[rows].float(), aff[rows].float()
    y = sh[rows].float().clone()
    w_gu = moe.gu_natural(w)  # plan 19: the shard's gate|up tiles back to the input-major layout
    for e in range(w["w_gu"].shape[0]):
        sel = a[:, e] != 0
        if not bool(sel.any()):
            continue
        gu = moe.dequant_blk(w_gu[e], w["w_gu_s"][e], torch.bfloat16).float()
        dn = moe.dequant_blk(w["w_dn"][e], w["w_dn_s"][e], torch.bfloat16).float()
        h = (moe.swiglu(xs[sel] @ gu) * a[sel, e:e + 1]).to(torch.bfloat16).float()
        y[sel] += h @ dn
    return y


def bits_equal(a, b) -> bool:
    """Bitwise equality of two CPU tensors (same dtype and shape; compared as raw bytes: -0.0 != 0.0, equal NaN bits
    are equal)."""
    import torch

    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))


def dsa_case_inputs(B: int, n_valid_rows: int, S: int, cmax: int, C: int, seed: int, ape):
    """Host inputs of a DSA decode self-test step: x [B, 1, 4096] bf16, bf16 caches lat/ik/ig [S, cmax, .] with
    random contexts for slots 1..n_valid_rows (stale random data beyond each row's position), the pooled-key cache pk
    [S, cmax/4, 128] fp32 holding pool_keys of every complete pool and garbage in each row's open pool, slots / start /
    n_valid int32 [B] (padded rows: slot 0, n_valid 0). Positions in [2100, C - 8), half pool-completing."""
    import torch

    from glmflash.neuron.ops import dsa

    g = torch.Generator().manual_seed(seed)
    c = dsa.new_cache(S, cmax, pooled=True)
    for k in ("lat", "ik", "ig"):
        c[k] = (torch.randn(c[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    span = C - 8 - 2100
    pos = []
    for i in range(n_valid_rows):
        p = 2100 + (i * 977 + 131) % span
        p = p - p % 4 + (3 if i % 2 == 0 else (i // 2) % 3)  # even rows complete a pool, odd rows do not
        pos.append(p)
    slots = list(range(1, n_valid_rows + 1)) + [0] * (B - n_valid_rows)
    start = pos + [0] * (B - n_valid_rows)
    nval = [1] * n_valid_rows + [0] * (B - n_valid_rows)
    P = cmax // dsa.KPOOL
    c["pk"] = torch.randn(S, P, dsa.IDX_DIM, generator=g) * 50.0  # garbage everywhere ...
    for s, p in zip(slots[:n_valid_rows], pos):
        nc = p // dsa.KPOOL  # ... except the complete pools before the step (as prefill / decode left them)
        c["pk"][s, :nc] = dsa.pool_keys(c["ik"][s:s + 1, :nc * 4], c["ig"][s:s + 1, :nc * 4], ape)[0]
    x = _normed_rows(B, dsa.HIDDEN, seed + 1).view(B, 1, dsa.HIDDEN)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    return x, c, i32(slots), i32(start), i32(nval)


def dsa_edge_inputs(B: int, S: int, cmax: int, C: int, seed: int, ape):
    """Host inputs of a sparse-decode edge step (round 8), the same contract as `dsa_case_inputs`: B - 1 valid rows in
    slots 1..B-1 + one padded row (slot 0, n_valid 0). Positions of rows 0-6: a fresh slot (pos 0, 1 or 2: the open
    pool's tail only), the first complete pool (pos 3), < 512 visible pools (pos 1200 and 2045), exactly 512 visible
    pools (pos 2047, completing pool 511), 513 (pos 2051), the last position (pos C - 1: the open pool is clamped and
    empty); row i >= 7 (B 16): p - p % 4 + i % 4 with p = 2100 + (i * 1009) % (C - 2208), every pool phase at long
    contexts. The pooled-key cache holds garbage except the complete pools before the step."""
    import torch

    from glmflash.neuron.ops import dsa

    assert B >= 8, B  # seven special rows + the padded row
    g = torch.Generator().manual_seed(seed)
    c = dsa.new_cache(S, cmax, pooled=True)
    for k in ("lat", "ik", "ig"):
        c[k] = (torch.randn(c[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    nv = B - 1
    pos = [seed % 3, 3, 1200, 2045, 2047, 2051, C - 1][:nv]
    i = len(pos)
    while len(pos) < nv:
        p = 2100 + (i * 1009) % (C - 2208)
        pos.append(p - p % 4 + i % 4)
        i += 1
    slots = list(range(1, nv + 1)) + [0]
    start = pos + [0]
    nval = [1] * nv + [0]
    P = cmax // dsa.KPOOL
    c["pk"] = torch.randn(S, P, dsa.IDX_DIM, generator=g) * 50.0
    for s, p in zip(slots[:nv], pos):
        nc = p // dsa.KPOOL
        if nc:
            c["pk"][s, :nc] = dsa.pool_keys(c["ik"][s:s + 1, :nc * 4], c["ig"][s:s + 1, :nc * 4], ape)[0]
    x = _normed_rows(B, dsa.HIDDEN, seed + 1).view(B, 1, dsa.HIDDEN)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    return x, c, i32(slots), i32(start), i32(nval)


def dsa_reference(x, w, c, slots, start, n_valid, C: int, poolsel_dev):
    """fp32 reference of one decode step given the host caches (before the step) and the device's pool selection:
    -> (y [B, 4096], scores [B, C/4]) for every row (padded rows included; callers drop them)."""
    import torch

    from glmflash.neuron.ops import dsa
    from glmflash.neuron.ops.common import Fp8W, lin

    f32 = torch.float32
    w32 = {k: (v if isinstance(v, Fp8W) else v.to(f32)) for k, v in w.items()}
    B = x.shape[0]
    cc = {k: c[k].to(f32) for k in ("lat", "ik", "ig")}
    q, latent, q_idx, k_i, g_i, wts = dsa.project(x.reshape(B, -1).to(f32), w32)
    dsa.cache_write(cc["lat"], slots, start, n_valid, latent.view(B, 1, -1))
    dsa.cache_write(cc["ik"], slots, start, n_valid, k_i.view(B, 1, -1))
    dsa.cache_write(cc["ig"], slots, start, n_valid, g_i.view(B, 1, -1))
    pk = dsa.pool_keys(dsa.read_ctx(cc["ik"], slots, C), dsa.read_ctx(cc["ig"], slots, C), w32["idx_ape"])
    sc = dsa.scores(q_idx.view(B, 1, dsa.IDX_HEADS, dsa.IDX_DIM), wts.view(B, 1, dsa.IDX_HEADS), pk)
    pos = start[:, None]
    tmask = dsa.token_mask(poolsel_dev.bool(), pos, C)
    o = dsa.mla_attention(q.view(B, 1, -1, dsa.QK_DIM), w32, dsa.read_ctx(cc["lat"], slots, C), tmask)
    y = lin(o.reshape(B, -1), w32["o"]).view(B, -1)
    return y, sc[:, 0]


def _dsa_region(x, w, lat, ik, ig, pk, slots, start, n_valid, C, own_rows=None, mask_gather=None):
    from glmflash.neuron.ops import dsa

    out = dsa.dsa_forward(x, w, lat, ik, ig, slots, start, n_valid, C, debug=True, pk=pk, own_rows=own_rows,
                          mask_gather=mask_gather)
    return out["y"].contiguous(), out["scores"].contiguous(), out["poolsel"].to(x.dtype).contiguous()


def dsa_check(x, c, slots, start, n_valid, C: int, y_dev, sc_dev, sel_dev, w_cpu) -> float:
    """Compare a device DSA decode step (y, scores, pool selection) with the fp32 reference; the rel err (inf if the
    device's selection is not the exact top-512 rule on its own scores)."""
    import torch

    from glmflash.neuron.ops import dsa

    valid = n_valid > 0
    pos = start[:, None]
    sel_dev = sel_dev.view(sel_dev.shape[0], 1, -1) > 0
    exact = dsa.select_pools(sc_dev.view(sc_dev.shape[0], 1, -1).float(), pos)
    if not torch.equal(exact[valid], sel_dev[valid]):
        return float("inf")
    if not bool(y_dev.isfinite().all()):  # every row, padded rows included (a NaN row would poison later layers)
        return float("inf")
    y_ref, sc_ref = dsa_reference(x, w_cpu, c, slots, start, n_valid, C, sel_dev.to(torch.float32))
    P = sc_ref.shape[-1]
    vis = torch.arange(P)[None, :] < ((start + 1) // dsa.KPOOL)[:, None]
    vis = vis & valid[:, None]
    sc_d = sc_dev.view(-1, P).float()
    err_sc = _rel(sc_d[vis], sc_ref[vis])
    done = valid & (start % dsa.KPOOL == dsa.KPOOL - 1)  # rows whose own pool completed in this step
    j = (start // dsa.KPOOL).long()
    err_own = _rel(sc_d[done, j[done]], sc_ref[done, j[done]]) if bool(done.any()) else 0.0
    err_y = _rel(y_dev.view(y_dev.shape[0], -1).float()[valid], y_ref[valid])
    return max(err_sc, err_own, err_y)


def dsa_front_positions(B: int, C: int, seed: int, kind: str) -> tuple[list[int], list[int]]:
    """(positions of the B - 1 valid rows, indices of the rows whose pk is "as prefill left it") of a dsa_front_vs_torch
    case (round 14): kind "long": long contexts (>= 2600: every row selects the top 512 of > 650 pools) at every pool
    phase; "edge": a fresh slot (pos 0-2), the first pool (pos 3), exactly 512 / 513 visible pools (pos 2047 / 2051),
    the last position (C - 1), the first decode after a prefill chunk ending pool-aligned (pos 4096) and mid-pool (pos
    4099: completes the pool prefill left holding a stale token); B 16 adds < 512 visible pools (pos 1200), two more
    prefill-state rows (pos 4098, 6145) and long rows; "c2048" (C = 2048, the static visible-only path): pos 0-2, 3,
    1203, 2046, 2047 (512 visible), a prefill-state row at 2044, a row below 2048."""
    nv = B - 1
    if kind == "long":
        pos = []
        for i in range(nv):
            p = 2600 + (i * 1999 + 37 * seed) % (C - 2608)
            pos.append(p - p % 4 + i % 4)
        return pos, []
    if kind == "edge" and B >= 16:
        pos = [seed % 3, 3, 1200, 2047, 2051, C - 1, 4096, 4099, 4098, 6145]
        prefill = [6, 7, 8, 9]
    elif kind == "edge":  # seven rows: < 512 visible pools at P > 512 is the B 16 case's (pos 1200)
        pos = [seed % 3, 3, 2047, 2051, C - 1, 4096, 4099]
        prefill = [5, 6]
    elif kind == "c2048":
        pos = [seed % 3, 3, 1203, 2046, 2047, 2044]
        prefill = [5]
    else:
        raise ValueError(kind)
    pos, prefill = pos[:nv], [i for i in prefill if i < nv]
    i = len(pos)
    while len(pos) < nv:
        p = (2100 + (i * 1009 + 13 * seed) % (C - 2208)) if C > 4096 else (4 + (i * 389 + seed) % (C - 8))
        pos.append(p - p % 4 + i % 4)
        i += 1
    return pos, prefill


def dsa_front_inputs(B: int, S: int, cmax: int, C: int, seed: int, kind: str, w):
    """Host inputs of a dsa_front_vs_torch case (round 14), the `dsa_case_inputs` contract: x [B, 1, 4096] bf16, caches
    {lat, ik, ig [S, cmax, .] bf16, pk [S, cmax/4, 128] fp32} with stale random data everywhere, slots / start / n_valid
    int32 [B] (B - 1 valid rows in slots 1..B-1, the last row padded: slot 0, pos 0, n_valid 0), at the positions of
    `dsa_front_positions`. pk holds garbage (x50) except each valid row's complete pools before the step; a
    prefill-state row's pk[slot, :C/4] is `pool_keys` over the whole bucket instead (what a prefill chunk ending at pos
    leaves: complete pools final, the open and future pools from stale tokens). Designed exact ties (kind "long", rows
    0 and 1 when they see > 600 pools): DSA_FRONT_TIES - 1 low-scoring complete pools get a copy of the pooled key at
    rank ~508 of the CPU scores (`dsa.project` on the CPU shard `w`), so DSA_FRONT_TIES equal scores straddle the
    512-th. Returns (x, caches, slots, start, n_valid, info)."""
    import torch

    from glmflash.neuron.ops import dsa

    g = torch.Generator().manual_seed(seed)
    c = dsa.new_cache(S, cmax, pooled=True)
    for k in ("lat", "ik", "ig"):
        c[k] = (torch.randn(c[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    nv = B - 1
    pos, prefill = dsa_front_positions(B, C, seed, kind)
    slots = list(range(1, nv + 1)) + [0]
    start = pos + [0]
    nval = [1] * nv + [0]
    P4 = cmax // dsa.KPOOL
    ape = w["idx_ape"]
    c["pk"] = torch.randn(S, P4, dsa.IDX_DIM, generator=g) * 50.0
    for i, (s, p) in enumerate(zip(slots[:nv], pos)):
        if i in prefill:
            c["pk"][s, :C // dsa.KPOOL] = dsa.pool_keys(c["ik"][s:s + 1, :C], c["ig"][s:s + 1, :C], ape)[0]
        elif p // dsa.KPOOL:
            nc = p // dsa.KPOOL
            c["pk"][s, :nc] = dsa.pool_keys(c["ik"][s:s + 1, :nc * 4], c["ig"][s:s + 1, :nc * 4], ape)[0]
    x = _normed_rows(B, dsa.HIDDEN, seed + 1).view(B, 1, dsa.HIDDEN)
    ties = []
    if kind == "long":
        _, _, q_idx, _, _, wts = dsa.project(x.view(B, -1), w)
        for i in (0, 1):
            s, nc = slots[i], pos[i] // dsa.KPOOL  # complete pools before the step (the own pool is rewritten)
            if nc <= 600:
                continue
            sc = dsa.scores(q_idx[i:i + 1].view(1, 1, dsa.IDX_HEADS, dsa.IDX_DIM),
                            wts[i:i + 1].view(1, 1, dsa.IDX_HEADS), c["pk"][s:s + 1, :nc])[0, 0]
            order = torch.argsort(sc, descending=True, stable=True)
            src = int(order[dsa.TOPK_POOLS - 5])
            dst = order[-(DSA_FRONT_TIES - 1):].tolist()
            c["pk"][s, dst] = c["pk"][s, src].clone()
            ties.append((i, src, sorted(dst)))
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    info = dict(pos=pos, prefill_rows=prefill, ties=ties)
    return x, c, i32(slots), i32(start), i32(nval), info


def near_tie_gap(sc, start, n_valid) -> float:
    """The near-tie guard of dsa_front_vs_torch (round 14), on one block's scores [B, P] only: the smallest
    min |s - kth| over the visible s != kth, relative to the row's max |score|, over the valid rows that select the top
    512 (> 512 visible pools); exact ties (s == kth) do not count. inf when no row selects."""
    import torch

    from glmflash.neuron.ops import dsa

    sc = sc.float().view(sc.shape[0], -1)
    gap = float("inf")
    for b in range(sc.shape[0]):
        nvis = (int(start[b]) + 1) // dsa.KPOOL
        if int(n_valid[b]) <= 0 or nvis <= dsa.TOPK_POOLS:
            continue
        v = sc[b, :nvis]
        kth = torch.sort(v, descending=True).values[dsa.TOPK_POOLS - 1]
        other = v[v != kth]
        if other.numel():
            gap = min(gap, float((other - kth).abs().min() / v.abs().max().clamp_min(1e-30)))
    return gap


def _dsa_torch_region(x, w, lat, ik, ig, pk, slots, start, n_valid, C):
    """Round 14: the torch DSA decode block (`dsa_forward(..., front="torch")`: torch scores, `select_pools`,
    `compact_pools`, `decode_kernel_args`, then round 8's attention kernel), the compiled numerical reference of the NKI
    front (`_dsa_region`, the production default); outputs as `_dsa_region`."""
    from glmflash.neuron.ops import dsa

    out = dsa.dsa_forward(x, w, lat, ik, ig, slots, start, n_valid, C, debug=True, pk=pk, front="torch")
    return out["y"].contiguous(), out["scores"].contiguous(), out["poolsel"].to(x.dtype).contiguous()


def dsa_front_check(start, n_valid, nki, ref) -> tuple[float, dict]:
    """Score of the NKI front block's (y, scores, poolsel, caches) against the compiled torch block's on the same
    inputs (round 14): y rel over the valid rows / DSA_FRONT_Y_LIMIT; inf if any row of either block's y is not finite,
    the selected pool sets of a valid row differ, a cache (lat, ik, ig, pk) is not bitwise equal, or the NKI selection
    is not the exact rule (`select_pools`) on its own scores. Each of nki / ref: (y [B, 4096], scores [B, P], poolsel
    [B, P], {cache name: post-step cache}). Returns (score, detail)."""
    import torch

    from glmflash.neuron.ops import dsa

    (y_n, sc_n, sel_n, c_n), (y_t, sc_t, sel_t, c_t) = nki, ref
    valid = n_valid > 0
    B = y_n.shape[0]
    sel_n, sel_t = sel_n.view(B, -1) > 0, sel_t.view(B, -1) > 0
    sc_n, sc_t = sc_n.float().view(B, -1), sc_t.float().view(B, -1)
    exact = dsa.select_pools(sc_n.view(B, 1, -1), start.view(B, 1))[:, 0]
    P = sc_n.shape[-1]
    vis = (torch.arange(P)[None, :] < ((start + 1) // dsa.KPOOL)[:, None]) & valid[:, None]
    d = dict(finite=bool(y_n.isfinite().all()) and bool(y_t.isfinite().all()),
             sets_equal=bool(torch.equal(sel_n[valid], sel_t[valid])),
             rows_differing=int((sel_n != sel_t).any(-1)[valid].sum()),
             exact=bool(torch.equal(exact[valid], sel_n[valid])),
             caches_equal={k: bits_equal(c_n[k], c_t[k]) for k in c_t},
             y=_rel(y_n.view(B, -1)[valid], y_t.view(B, -1)[valid]),
             max_dscore=float((sc_n - sc_t)[vis].abs().max() / sc_t[vis].abs().max().clamp_min(1e-30))
             if bool(vis.any()) else 0.0,
             n_sel=sel_n.sum(-1).tolist())
    if not (d["finite"] and d["sets_equal"] and d["exact"] and all(d["caches_equal"].values())):
        return float("inf"), d
    return d["y"] / DSA_FRONT_Y_LIMIT, d


def dsa_front_qidx_probe(x, w, slots, start, n_valid, pk_post, sc_dev) -> dict:
    """Probe diagnostic of dsa_front_vs_torch (round 14; logged, no verdict): is the compiled torch block's device score
    closer to the CPU fp32 score built from an fp32 q_idx (the F.linear product kept fp32) or from the bf16-rounded
    q_idx (the source's rounding)? Both on the step's post-write pooled keys read back from the device, over the
    visible pools of the valid rows. Returns {rel_fp32_qidx, rel_bf16_qidx}."""
    import torch
    import torch.nn.functional as F

    from glmflash.neuron.ops import dsa
    from glmflash.neuron.ops.common import lin

    B = x.shape[0]
    x2 = x.view(B, -1)
    q_resid = dsa._rms(lin(x2, w["q_a"]), w["q_a_norm"])
    q32 = F.linear(q_resid.float(), w["idx_wq"].float()).view(B, 1, dsa.IDX_HEADS, dsa.IDX_DIM)
    q16 = q32.to(torch.bfloat16).float()
    wts = (F.linear(x2.float(), w["idx_wp"].float()) * (dsa.IDX_HEADS ** -0.5)).view(B, 1, dsa.IDX_HEADS)
    sc_dev = sc_dev.float().view(B, -1)
    P = sc_dev.shape[-1]
    pkc = dsa.read_ctx(pk_post, slots, P)
    valid = n_valid > 0
    vis = (torch.arange(P)[None, :] < ((start + 1) // dsa.KPOOL)[:, None]) & valid[:, None]
    if not bool(vis.any()):
        return dict(rel_fp32_qidx=0.0, rel_bf16_qidx=0.0)
    out = {}
    for name, q in (("rel_fp32_qidx", q32), ("rel_bf16_qidx", q16)):
        s = dsa.scores(q, wts, pkc)[:, 0]
        out[name] = _rel(sc_dev[vis], s[vis])
    return out


def dsa_prefill_inputs(T: int, S: int, cmax: int, start: int, n_valid: int, seed: int):
    """Host inputs of a DSA prefill self-test step (plan 6): x [1, T, 4096] bf16 (normed rows), bf16 caches lat / ik /
    ig [S, cmax, .] with random contents (the prefix below `start` and stale data beyond), the pooled-key cache pk
    holding garbage (prefill recomputes and stores every pool of [:C]), slot 1, start / n_valid int32 [1]."""
    import torch

    from glmflash.neuron.ops import dsa

    g = torch.Generator().manual_seed(seed)
    c = dsa.new_cache(S, cmax, pooled=True)
    for k in ("lat", "ik", "ig"):
        c[k] = (torch.randn(c[k].shape, generator=g) * (2.0 if k == "ig" else 1.0)).to(torch.bfloat16)
    c["pk"] = torch.randn(c["pk"].shape, generator=g) * 50.0
    x = _normed_rows(T, dsa.HIDDEN, seed + 1).view(1, T, dsa.HIDDEN)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    return x, c, i32([1]), i32([start]), i32([n_valid])


def dsa_prefill_rows(n_valid: int, n: int = DSA_PREFILL_ROWS) -> list[int]:
    """Sampled valid rows of the prefill reference: the first, the last and n evenly spread (every pool phase)."""
    step = max(1, n_valid // n)
    return sorted({0, n_valid - 1, *range(step // 2 + 1, n_valid, step)})


def dsa_prefill_check(x, c, slots, start, n_valid, C: int, y_dev, sc_dev, sel_dev, w_cpu, rows) -> float:
    """Compare a device DSA prefill step (y [1, T, 4096], scores [1, T, C/4], pool selection) with the CPU fp32
    reference on the sampled rows: inf if the device's selection is not the exact top-512 rule on its own scores (any
    valid row) or y is not finite (any row); else the max rel err of the scores (visible pools) and of y. The reference
    writes the chunk's latent / indexer keys for every row (fp32), recomputes the pooled keys over [:C], and for the
    sampled rows the scores and the retained dense masked attention (`dsa.mla_attention`) over the device's
    selection, then o_proj."""
    import torch
    import torch.nn.functional as F

    from glmflash.neuron.ops import dsa
    from glmflash.neuron.ops.common import Fp8W, lin

    T = x.shape[1]
    nv = int(n_valid[0])
    pos = start[:, None] + torch.arange(T, dtype=torch.int32)[None, :]
    sel = sel_dev.view(1, T, -1) > 0
    sc_dev = sc_dev.view(1, T, -1).float()
    exact = dsa.select_pools(sc_dev, pos)
    if not torch.equal(exact[:, :nv], sel[:, :nv]):
        return float("inf")
    if not bool(y_dev.isfinite().all()):
        return float("inf")
    f32 = torch.float32
    w32 = {k: (v if isinstance(v, Fp8W) else v.to(f32)) for k, v in w_cpu.items()}
    x2 = x.reshape(T, -1).to(f32)
    latent = dsa._rms(lin(x2, w32["kv_a"]), w32["kv_a_norm"])
    kg = F.linear(x2, w32["idx_kg"])
    ik = dsa._layer_norm(kg[:, :dsa.IDX_DIM], w32["idx_kn_w"], w32["idx_kn_b"])
    ig = kg[:, dsa.IDX_DIM:]
    cc = {k: c[k].to(f32) for k in ("lat", "ik", "ig")}
    for k, v in (("lat", latent), ("ik", ik), ("ig", ig)):
        dsa.cache_write(cc[k], slots, start, n_valid, v.view(1, T, -1))
    pk = dsa.pool_keys(dsa.read_ctx(cc["ik"], slots, C), dsa.read_ctx(cc["ig"], slots, C), w32["idx_ape"])
    r = torch.tensor(rows, dtype=torch.long)
    q, _, q_idx, _, _, wts = dsa.project(x2[r], w32)
    n = len(rows)
    sc = dsa.scores(q_idx.view(1, n, dsa.IDX_HEADS, dsa.IDX_DIM), wts.view(1, n, dsa.IDX_HEADS), pk)[0]
    vis = torch.arange(sc.shape[-1])[None, :] < ((pos[0, r] + 1) // dsa.KPOOL)[:, None]
    err_sc = _rel(sc_dev[0, r][vis], sc[vis]) if bool(vis.any()) else 0.0
    tmask = dsa.token_mask(sel[:, r], pos[:, r], C)
    o = dsa.mla_attention(q.view(1, n, -1, dsa.QK_DIM), w32, dsa.read_ctx(cc["lat"], slots, C), tmask)
    y_ref = lin(o.reshape(n, -1), w32["o"])
    err_y = _rel(y_dev.view(T, -1).float()[r], y_ref)
    return max(err_sc, err_y)


def mhc_case_inputs(N: int, seed: int):
    """Decode-like mHC inputs: streams [N, 4, 4096] bf16 (four distinct scales of a shared row + noise, like the
    residual streams) and a block output y [N, 4096] fp32 (round 13: the production dtype, the fp32 sum of the
    cross-rank partials; full fp32 values)."""
    import torch

    g = torch.Generator().manual_seed(seed)
    base = torch.randn(N, 1, 4096, generator=g)
    streams = base * torch.tensor([1.0, 0.7, -0.4, 1.3]).view(1, 4, 1) + 0.1 * torch.randn(N, 4, 4096, generator=g)
    return streams.to(torch.bfloat16), 0.3 * torch.randn(N, 4096, generator=g)


def _mhc_region(streams, y, w):
    """The fused decode mHC path as one region: hc_pre (N <= 16 rows, bf16 mix: the fused kernel) and hc_post on its
    coefficients with the fp32 block output y (round 13: as the engine feeds it). Outputs are made contiguous (post /
    comb are views of the kernel's coefficient output)."""
    from glmflash.neuron.ops import mhc

    col, post, comb = mhc.hc_pre(streams, w, mix_dtype="bf16")
    out = mhc.hc_post(y, streams, post, comb)
    return col.contiguous(), post.contiguous(), comb.contiguous(), out.contiguous()


def mhc_check(streams, y, w_cpu, outs) -> float:
    """rel err of a device (collapsed, post, comb, hc_post output) against the fp32 reference (`reference.ops`)."""
    from glmflash.reference import ops as R

    col, post, comb, out = outs
    s32 = streams.float()
    pre_r, post_r, comb_r = R.hc_weights(s32, w_cpu["fn"].float(), w_cpu["base"], w_cpu["scale"], eps_norm=1e-5,
                                         hc_eps=1e-6, iters=20)
    col_r = R.hc_collapse(s32, pre_r)
    out_r = R.hc_expand(y.float(), s32, post_r, comb_r)
    return max(_rel(col, col_r), _rel(post, post_r), _rel(comb, comb_r), _rel(out, out_r))


def kda_case_inputs(T: int, Hl: int, seed: int, norm_w=None):
    """Host inputs of a KDA prefill self-test case: x [T, 4096] bf16 (normed rows, the layer's input_layernorm), a
    non-zero incoming conv [3, 3C] bf16 and ssm [Hl, 128, 128] fp32."""
    import torch

    g = torch.Generator().manual_seed(seed)
    x = _normed_rows(T, 4096, seed, norm_w)
    conv = (torch.randn(3, 3 * Hl * 128, generator=g) * 0.5).to(torch.bfloat16)
    ssm = torch.randn(Hl, 128, 128, generator=g) * 0.05
    return x, conv, ssm


def _kda_region(x, w, conv, ssm, n_valid):
    """The production KDA prefill (`kda.kda_prefill` default: the NKI kernel) as one region; outputs contiguous."""
    from glmflash.neuron.ops import kda

    out, conv2, ssm2 = kda.kda_prefill(x, w, conv, ssm, n_valid)
    return out.contiguous(), conv2.contiguous(), ssm2.contiguous()


def kda_check(x, w_cpu, conv, ssm, nv: int, out_dev, conv_dev, ssm_dev) -> float:
    """rel err of a device KDA prefill (partial, new conv, new ssm) against today's torch prefill math in fp32 on the
    same shard (`kda.kda_prefill_reference`); inf if any device output (padded rows included) is not finite."""
    import torch

    from glmflash.neuron.ops import kda

    if not all(bool(t.isfinite().all()) for t in (out_dev, conv_dev, ssm_dev)):
        return float("inf")
    out_r, conv_r, ssm_r = kda.kda_prefill_reference(x, w_cpu, conv, ssm, torch.tensor(nv, dtype=torch.int32))
    return max(_rel(out_dev[:nv], out_r[:nv]), _rel(ssm_dev, ssm_r), _rel(conv_dev, conv_r))


def kda_vs_torch_inputs(T: int, Hl: int, seed: int, norm_w=None):
    """Host inputs of a kda_vs_torch case (round 10): `kda_case_inputs` with the in-projection input rows scaled by
    KDA_VS_TORCH_SCALE (bf16), so that a bf16-rounded gate product moves the new state far beyond its limit."""
    import torch

    x, conv, ssm = kda_case_inputs(T, Hl, seed, norm_w)
    return (x.float() * KDA_VS_TORCH_SCALE).to(torch.bfloat16), conv, ssm


def _kda_torch_region(x, w, conv, ssm, n_valid):
    """Round 10: the torch KDA prefill block (`kda.kda_prefill(..., impl="torch")`) as one region, the compiled
    numerical reference of the NKI block; outputs contiguous."""
    from glmflash.neuron.ops import kda

    out, conv2, ssm2 = kda.kda_prefill(x, w, conv, ssm, n_valid, impl="torch")
    return out.contiguous(), conv2.contiguous(), ssm2.contiguous()


def kda_vs_torch_check(nv: int, nki, ref) -> tuple[float, dict]:
    """Score of the NKI block's (partial, new conv, new ssm) against the compiled torch block's on the same inputs:
    max(ssm rel / 1e-4, partial rel over the valid rows / 1.5e-3) (KDA_VS_TORCH_LIMITS); inf if the conv states are not
    bitwise equal or any output of either block (padded rows included) is not finite. Returns (score, detail)."""
    import torch

    (out_n, conv_n, ssm_n), (out_t, conv_t, ssm_t) = nki, ref
    finite = all(bool(t.isfinite().all()) for t in (out_n, conv_n, ssm_n, out_t, conv_t, ssm_t))
    d = dict(ssm=_rel(ssm_n, ssm_t), out=_rel(out_n[:nv], out_t[:nv]), conv_equal=bool(torch.equal(conv_n, conv_t)),
             finite=finite)
    if not (finite and d["conv_equal"]):
        return float("inf"), d
    lim = KDA_VS_TORCH_LIMITS
    return max(d["ssm"] / lim["ssm"], d["out"] / lim["out"]), d


def kda_decode_vs_torch_inputs(B: int, Hl: int, S: int, seed: int, norm_w=None):
    """Host inputs of a kda_decode_vs_torch case (round 11): x [B, 4096] bf16 (normed rows, the layer's
    input_layernorm, x KDA_DEC_SCALE), fresh pools conv [S, 3, 3C] bf16 and ssm [S, Hl, 128, 128] fp32 with every slot
    non-zero, and B distinct slots int32 (a seeded permutation of 1..S-1; B <= S - 1)."""
    import torch

    assert 0 < B < S, (B, S)
    g = torch.Generator().manual_seed(seed)
    x = (_normed_rows(B, 4096, seed, norm_w).float() * KDA_DEC_SCALE).to(torch.bfloat16)
    conv_pool = (torch.randn(S, 3, 3 * Hl * 128, generator=g) * 0.5).to(torch.bfloat16)
    ssm_pool = torch.randn(S, Hl, 128, 128, generator=g) * 0.05
    slots = (torch.randperm(S - 1, generator=g)[:B] + 1).to(torch.int32)
    return x, conv_pool, ssm_pool, slots


def _kda_decode_region(x, w, conv_pool, ssm_pool, slots):
    """The production KDA decode (`kda.kda_decode` default; round 17: the fused kernel from x, which reads the slots
    from the pools) and the engine's pool writes, as one region; round 17: + the kernel's own yin (`with_yin`: the new
    conv state's last tap and the kernel's b | f_a | g_a output). Outputs contiguous."""
    from glmflash.neuron.ops import kda

    out, conv2, ssm2, yin = kda.kda_decode(x, w, conv_pool, ssm_pool, slots, with_yin=True)
    conv_pool[slots] = conv2
    ssm_pool[slots] = ssm2
    return out.contiguous(), conv2.contiguous(), ssm2.contiguous(), yin.contiguous()


def _kda_decode_in_place_region(x, w, conv_pool, ssm_pool, slots):
    """Plan 20: the engine's KDA decode (`kda.kda_decode_in_place`: the fused kernel stores the new state into the
    pools itself, hidden from torch) as one region, + yin. CONTRACT: the pools are not read after the kernel in this
    region; the caller reads them afterwards. Outputs contiguous: (partial, yin)."""
    from glmflash.neuron.ops import kda

    out, yin = kda.kda_decode_in_place(x, w, conv_pool, ssm_pool, slots, with_yin=True)
    return out.contiguous(), yin.contiguous()


def kda_in_place_check(ip_out, copy_out, ip_pools, copy_pools, pools0, slots, tol=None) -> dict:
    """Plan 20: the in-place region's partial / yin and the whole pools after it (every slot) against the copy region's
    (plan 9: kernel outputs + `pool[slots] = new`), bit for bit; the slots outside the batch unchanged. -> detail with
    `ok`. tol (plan 8 stage B, `kda.DECODE_IN_PLACE_TOL`: the in-place kernel's recurrence runs with the TensorE
    operand roles swapped): {"ssm": rel, "partial": rel} bounds for the batch slots' state and the partial instead of
    bitwise; yin, the conv pool and the untouched slots stay bitwise."""
    S = pools0[0].shape[0]
    rest = [s for s in range(S) if s not in set(slots.tolist())]
    d = dict(partial=bits_equal(ip_out[0], copy_out[0]), yin=bits_equal(ip_out[1], copy_out[3]),
             conv_pool=bits_equal(ip_pools[0], copy_pools[0]), ssm_pool=bits_equal(ip_pools[1], copy_pools[1]),
             untouched=bits_equal(ip_pools[0][rest], pools0[0][rest])
             and bits_equal(ip_pools[1][rest], pools0[1][rest]))
    if tol is None:
        d["ok"] = all(d.values())
        return d
    idx = slots.long()
    ssm_rel = _rel_err(ip_pools[1][idx].float(), copy_pools[1][idx].float())
    part_rel = _rel_err(ip_out[0].float(), copy_out[0].float())
    finite = bool(ip_out[0].float().isfinite().all()) and bool(ip_pools[1][idx].isfinite().all())
    d.update(ssm_rel=ssm_rel, partial_rel=part_rel, finite=finite, tol=dict(tol))
    d["ok"] = (d["yin"] and d["conv_pool"] and d["untouched"] and finite and ssm_rel <= tol["ssm"]
               and part_rel <= tol["partial"])
    return d


def _rel_err(a, b) -> float:
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def _kda_decode_torch_region(x, yin, w, conv_pool, ssm_pool, slots):
    """Round 17: the reference of the fused kernel: the compiled torch decode block (impl "torch": gathers
    `pool[slots]`; compiled, it keeps the gate products fp32) run from the kernel's yin (`kda.kda_decode_from_yin`) and
    the same pool writes, plus the compiled torch in-projection GEMM of x (round 11's production form, `fusion_barrier
    (F.linear(x, w_in))`) for the in-projection check. Outputs contiguous: (partial, new conv, new ssm, yin_ref)."""
    import torch.nn.functional as F

    from glmflash.neuron.ops import kda

    yin_ref = kda.fusion_barrier(F.linear(x, w["w_in"]))
    out, conv2, ssm2 = kda.kda_decode_from_yin(yin, w, conv_pool, ssm_pool, slots)
    conv_pool[slots] = conv2
    ssm_pool[slots] = ssm2
    return out.contiguous(), conv2.contiguous(), ssm2.contiguous(), yin_ref.contiguous()


def bf16_ulp(t):
    """One bf16 ulp at |t| (fp32 tensor): 2^(floor(log2 |t|) - 7), the smallest normal's below 2^-126."""
    import torch

    v = t.abs().float().clamp_min(2.0 ** -126)
    return torch.exp2(torch.floor(torch.log2(v)) - 7)


def inproj_check(yin, yin_ref, x, w_in) -> dict:
    """Round 17: the fused kernel's yin [B, W] bf16 against the compiled torch GEMM `F.linear(x, w_in)` (bf16):
    per element |a - b| <= KDA_DEC_INPROJ["ulps"] bf16 ulps of max(|a|, |b|) + KDA_DEC_INPROJ["cancel"] x sum_k
    |x_k w_k| (the fp32 accumulation order of a sum that cancels near zero can move it by more than its own ulp; the
    allowance is > 2000x the largest such excess seen on CPU (7.4e-9) and ~1000x below a wrong weight row), and rel <=
    KDA_DEC_INPROJ["rel"]. x, w_in: the CPU inputs / shard. -> {ok, rel, max_ulps, max_excess, n_diff}."""
    import torch
    import torch.nn.functional as F

    a, b = yin.float(), yin_ref.float()
    if a.shape != b.shape or not (bool(a.isfinite().all()) and bool(b.isfinite().all())):
        return dict(ok=False, rel=float("inf"), max_ulps=float("inf"), max_excess=float("inf"), n_diff=-1)
    lim = KDA_DEC_INPROJ
    d = (a - b).abs()
    u = bf16_ulp(torch.maximum(a.abs(), b.abs()))
    absum = F.linear(x.float().abs(), w_in.float().abs())
    excess = (d - lim["ulps"] * u).clamp_min(0.0) / absum.clamp_min(1e-30)
    out = dict(rel=_rel(a, b), max_ulps=float((d / u).max()), max_excess=float(excess.max()), n_diff=int((d > 0).sum()))
    out["ok"] = out["rel"] <= lim["rel"] and out["max_excess"] <= lim["cancel"]
    return out


def kda_decode_vs_torch_check(nki, ref, inproj: dict | None = None) -> tuple[float, dict]:
    """Score of the production decode region's (partial, new conv, new ssm[, yin]) against the torch decode region's
    on the same inputs: max(ssm rel / 1e-4, partial rel / 1.5e-3) (KDA_DEC_LIMITS); inf if the conv states are not
    bitwise equal, any output of either region is not finite, or (round 17) the in-projection check `inproj` failed.
    Round 17: the partial is compared at the reference's own output precision: if every value of the reference
    partial is a bf16 value (the compiler rounded its GEMM output), the production partial is rounded to bf16 first
    (`ref_partial_bf16` in the detail). Every row is a real row (distinct slots). Returns (score, detail)."""
    import torch

    (out_n, conv_n, ssm_n), (out_t, conv_t, ssm_t) = nki[:3], ref[:3]
    finite = all(bool(t.isfinite().all()) for t in (out_n, conv_n, ssm_n, out_t, conv_t, ssm_t))
    ref16 = bool(finite and bits_equal(out_t.float(), out_t.float().to(torch.bfloat16).float()))
    cmp = out_n.float().to(torch.bfloat16).float() if ref16 else out_n
    d = dict(ssm=_rel(ssm_n, ssm_t), out=_rel(cmp, out_t), conv_equal=bool(torch.equal(conv_n, conv_t)),
             finite=finite, ref_partial_bf16=ref16)
    if inproj is not None:
        d["inproj"] = inproj
    if not (finite and d["conv_equal"]) or (inproj is not None and not inproj["ok"]):
        return float("inf"), d
    lim = KDA_DEC_LIMITS
    return max(d["ssm"] / lim["ssm"], d["out"] / lim["out"]), d


def _mhc_norm_region(streams, y, y3, w_a, nw_a, w_b, nw_b):
    """Round 17: the production decode mHC block boundary as one region: `mhc.hc_pre_norm` (block a: weights w_a,
    norm weight nw_a) and `mhc.hc_post_pre_norm` (block a's hc_post with the fp32 y, then block b's hc_pre + norm);
    round 19: + block b's `mhc.hc_post_cf` with the fp32 y3 (the engine's third decode mHC kernel). At these sizes the
    `mhc.DECODE_IMPL` kernels (round 19: fused20). Outputs contiguous: (h_a, coef_a, streams2, h_b, coef_b, streams3)."""
    from glmflash.neuron.ops import mhc

    h, cf = mhc.hc_pre_norm(streams, w_a, nw_a, MHC_NORM_EPS, mix_dtype="bf16")
    s2, h2, cf2 = mhc.hc_post_pre_norm(y, streams, cf, w_b, nw_b, MHC_NORM_EPS, mix_dtype="bf16")
    s3 = mhc.hc_post_cf(y3, s2, cf2)
    return h.contiguous(), cf.contiguous(), s2.contiguous(), h2.contiguous(), cf2.contiguous(), s3.contiguous()


def _mhc_norm_torch_region(streams, y, y3, cf, s2, cf2, w_a, nw_a, w_b, nw_b):
    """The independent device path the production kernels are checked against (round 19: on the production region's
    own intermediate inputs, so each kernel is compared on the same inputs): the round-4 hc_pre kernel ->
    `common.rms_norm` on the streams (h, coefficients of block a), the round-4 hc_post kernel on the production
    coefficients cf (streams2), the round-4 hc_pre kernel -> `common.rms_norm` on the production streams2 (h, coefficients
    of block b), the round-4 hc_post kernel on cf2 with y3 (streams3). Outputs as `_mhc_norm_region` (the round-4
    kernels' coefficient tensors [2, N, 24])."""
    from glmflash.neuron.ops import common, mhc

    col, coef = mhc.hc_pre_fused_coef(streams, w_a)
    h = common.rms_norm(col, nw_a, MHC_NORM_EPS)
    s2_t = mhc.hc_post_fused(y, streams, *mhc.coef_post_comb(cf))
    col2, coef2 = mhc.hc_pre_fused_coef(s2, w_b)
    h2 = common.rms_norm(col2, nw_b, MHC_NORM_EPS)
    s3_t = mhc.hc_post_fused(y3, s2, *mhc.coef_post_comb(cf2))
    return h.contiguous(), coef.contiguous(), s2_t.contiguous(), h2.contiguous(), coef2.contiguous(), s3_t.contiguous()


def mhc_coef_diff(cf, ref) -> float:
    """Round 19: max over the coefficients of |cf - ref| / max(|ref|, 1e-2) (copy 0 of each [P, N, 24] tensor)."""
    a, b = cf[0].double(), ref[0].double()
    return float(((a - b).abs() / b.abs().clamp_min(1e-2)).max())


def mhc_norm_check(streams, y, y3, wc_a, nw_a, wc_b, nw_b, fused, ref, coef2_fp32: bool = False) -> tuple[float, dict]:
    """The production block-boundary outputs (h, coef, streams2, h2, coef2, streams3) against the independent device path
    `ref` (same tuple, `_mhc_norm_torch_region`) and the fp32 reference (`reference.ops`; wc_*: the CPU mHC weight sets,
    nw_*: the norm weights). Round 19 (the projection's fp32 summation order differs from round 4's kernel, so the
    coefficients are no longer bitwise round 4's): inf if an output is not finite, a coefficient tensor is not the same
    on every partition / program bit for bit, a stream element differs bit for bit from the round-4 hc_post kernel on
    the production coefficients (streams2, streams3), a coefficient differs from the round-4 kernel's on the same
    streams by more than MHC_COEF_LIMIT x max(|c|, 1e-2), or h / h2 is farther than MHC_NORM_H_LIMIT from the compiled
    torch norm; else the max rel err against the fp32 reference (h, post, comb, streams2, h2, post2, comb2, streams3),
    which passes at <= TOL. Returns (value, detail).
    C1 plan 8 (coef2_fp32: the l64 boundary kernel with the rs-folded projection, `mhc_l64_nki.RSF`): that kernel drops
    the round-4 kernel's bf16 rounding of the normed streams before the projection, so its coefficients cf2 are
    ~1e-3 (relative) from round 4's by design and closer to the fp32 ones; cf2 is then checked against the fp32
    coefficients (`reference.ops.hc_weights`) of the production streams2 instead (mhc_coef_diff's measure): within
    MHC_COEF_FP32_LIMIT and no farther than the round-4 kernel's coefficients on the same streams (CPU simulator,
    layer 44 / synthetic: 6e-7..1.2e-6 vs round 4's 1e-3..2.4e-3; a 1e-4 fault in the kernel's coefficients: 2.3e-4)."""
    from glmflash.reference import ops as R

    h, cf, s2, h2, cf2, s3 = fused
    h_t, cf_t, s2_t, h2_t, cf2_t, s3_t = ref
    finite = all(bool(t.float().isfinite().all()) for t in fused)
    c2v = mhc_coef_diff(cf2, cf2_t)
    if coef2_fp32:
        import torch

        kw2 = dict(eps_norm=MHC_NORM_EPS, hc_eps=1e-6, iters=20)
        p2, q2, m2 = R.hc_weights(s2.float(), wc_b["fn"].float(), wc_b["base"], wc_b["scale"], **kw2)
        f32c = torch.cat([p2, q2, m2.reshape(m2.shape[0], -1)], dim=-1).unsqueeze(0)  # [1, N, 24]
        d_new, d_r4 = mhc_coef_diff(cf2, f32c), mhc_coef_diff(cf2_t, f32c)
        c2v = 0.0 if d_new <= min(d_r4, MHC_COEF_FP32_LIMIT) else float("inf")
    d = dict(finite=finite, coef_vs_round4=max(mhc_coef_diff(cf, cf_t), c2v),
             programs_equal=all(bits_equal(c[0], c[i]) for c in (cf, cf2) for i in range(1, c.shape[0])),
             streams_bitwise=bits_equal(s2, s2_t) and bits_equal(s3, s3_t), h_vs_torch=_rel(h.float(), h_t.float()),
             h2_vs_torch=_rel(h2.float(), h2_t.float()),
             h_max_ulps=float(((h.float() - h_t.float()).abs() / bf16_ulp(h_t.float())).max()),
             h2_max_ulps=float(((h2.float() - h2_t.float()).abs() / bf16_ulp(h2_t.float())).max()))
    d["coef_bitwise"] = d["coef_vs_round4"] == 0.0  # logged (round 17: required; round 19: within MHC_COEF_LIMIT)
    if coef2_fp32:
        d.update(coef2_vs_fp32=d_new, coef2_round4_vs_fp32=d_r4, coef2_vs_round4=mhc_coef_diff(cf2, cf2_t))
    s32 = streams.float()
    kw = dict(eps_norm=MHC_NORM_EPS, hc_eps=1e-6, iters=20)
    pre_r, post_r, comb_r = R.hc_weights(s32, wc_a["fn"].float(), wc_a["base"], wc_a["scale"], **kw)
    h_r = R.rms_norm(R.hc_collapse(s32, pre_r), nw_a.float(), MHC_NORM_EPS)
    s2_r = R.hc_expand(y.float(), s32, post_r, comb_r)
    pre2_r, post2_r, comb2_r = R.hc_weights(s2_r, wc_b["fn"].float(), wc_b["base"], wc_b["scale"], **kw)
    h2_r = R.rms_norm(R.hc_collapse(s2_r, pre2_r), nw_b.float(), MHC_NORM_EPS)
    s3_r = R.hc_expand(y3.float(), s2_r, post2_r, comb2_r)
    c0, c2 = cf[0].float(), cf2[0].float()
    N = h.shape[0]
    errs = dict(h=_rel(h.float(), h_r), post=_rel(c0[:, 4:8], post_r), comb=_rel(c0[:, 8:].reshape(N, 4, 4), comb_r),
                streams=_rel(s2.float(), s2_r), h2=_rel(h2.float(), h2_r), post2=_rel(c2[:, 4:8], post2_r),
                comb2=_rel(c2[:, 8:].reshape(N, 4, 4), comb2_r), streams3=_rel(s3.float(), s3_r))
    d["vs_fp32"] = errs
    if not (finite and d["coef_vs_round4"] <= MHC_COEF_LIMIT and d["programs_equal"] and d["streams_bitwise"]
            and d["h_vs_torch"] <= MHC_NORM_H_LIMIT and d["h2_vs_torch"] <= MHC_NORM_H_LIMIT):
        return float("inf"), d
    return max(errs.values()), d


def device_cases(eng, rank: int, world: int, log, compile_fn=None) -> list[Case]:
    """The six tests (18 cases) on this rank's Engine (weights on device) with CPU fp32 references from the checkpoint
    shard.
    Round 9: + kda_prefill (2 cases, after them; KDA_TESTS). Round 10: + kda_vs_torch (2 cases, after kda_prefill).
    Round 11: + kda_decode_vs_torch (2 cases, after kda_vs_torch). Round 13: the MoE router cases run the production
    slot mapping on device (`_moe_router_region`) and check it against the table bit for bit; the mHC cases feed
    hc_post an fp32 y. `rank` is the EP rank within the replica (the placement table's).
    compile_fn: how a region is compiled (default `runtime.compile`; CPU tests pass the identity)."""
    from glmflash.neuron.ops import dsa, kda, mhc, moe
    from glmflash.neuron.ops import moe_placement as PL
    from glmflash.reference.weights import Checkpoint

    if compile_fn is None:
        from glmflash.neuron import runtime as rt

        compile_fn = rt.compile

    cfg = eng.cfg
    assert cfg.is_moe(LAYER) and cfg.is_dsa(LAYER) and LAYER in eng.w, LAYER
    ck = Checkpoint(cfg.model_dir)
    t0 = time.time()
    w_ffn = moe.shard_ffn(ck, LAYER, rank, world, cfg)  # CPU copy of exactly this rank's FFN shard
    w_attn = dsa.shard_dsa(ck, LAYER, eng.tp_rank, eng.tp)
    norm_w = ck.get(f"layers.{LAYER}.post_attention_layernorm.weight")
    log(f"self-test reference shards loaded in {time.time() - t0:.1f} s")
    dev = eng.dev
    wd_ffn, wd_attn = eng.w[LAYER]["ffn"], eng.w[LAYER]["attn"]
    EL = w_ffn["w_gu"].shape[0]
    table_ids = PL.experts(LAYER, rank)  # round 13: this rank's 9 experts of the placement table (table order)
    assert EL == PL.EXPERTS_PER_RANK and w_ffn["slot_ids"].tolist() == [float(e) for e in table_ids], (EL, rank)
    moe_fn = compile_fn(_moe_region)
    moe_router_fn = compile_fn(_moe_router_region)  # round 13: the production slot mapping + the kernel
    route_fn = compile_fn(_moe_route_region)  # i15 plan 21: the decode routing kernel (moe_m64_router)
    cases = []

    def moe_case(M: int, routing: str):
        def fn():
            x = _normed_rows(M, moe.HIDDEN, seed=1000 + M, norm_w=norm_w)
            exact = None
            if routing == "router":
                wts, ids = moe.router(x, w_ffn)  # the layer's real router (fp32, + bias, x2.5) on CPU
                aff = PL.python_affinities(wts, ids, LAYER, rank)  # independent plain-Python mapping from the table
                y, aff_dev = moe_router_fn(x.to(dev), wts.to(dev), ids.to(dev), wd_ffn)
                y, aff_dev = y.cpu().float(), aff_dev.cpu()
                exact = bits_equal(aff_dev, aff)  # the device's mapping must be the table's, bit for bit
                err = _rel(y, moe_reference(x, w_ffn, aff)) if exact else float("inf")
                if M == moe.ACTIVE_MAX_M and moe.ROUTE_KERNEL and "gate_kpx" in wd_ffn:  # i15 plan 21
                    outs = route_fn(x.to(dev), route_keep(M).to(dev), wd_ffn)
                    rerr, info = route_case_check(x, w_ffn, [o.cpu() for o in outs])
                    a, v = info["audit"], info["vs_fp64"]
                    log(f"selftest moe M={M} route kernel: top-8 exact {a['top8_exact']} (ties at the 8th "
                        f"{a['ties_at_8th']}), tables bitwise {a['tables_bitwise']} {a['tables_bad']}, padded rows 0 "
                        f"{a['padded_zero']}, aff vs own scores {a['aff_rel']:.2e}, local scores bitwise "
                        f"{a['local_scores_bitwise']}; vs fp64: {v['kernel']['mismatch_rows']} rows differ (near ties "
                        f"{v['kernel']['near_ties']}, delta {v['delta']:.2e}); aff vs CPU router {rerr:.3e} on "
                        f"{info['rows_same_as_cpu']} rows")
                    err = max(err, rerr)
            else:
                if routing == "hot":
                    aff = hot_affinities(M, EL, seed=4000 + M + rank)
                else:
                    aff = all_active_affinities(M, EL, seed=2000 + M)
                y = moe_fn(x.to(dev), aff.to(dev), wd_ffn).cpu().float()
                err = _rel(y, moe_reference(x, w_ffn, aff))
            n_act = int((aff != 0).any(0).sum())
            n_items = int(moe.row_items(aff, moe.item_rows(M))[4])
            log(f"selftest moe M={M} {routing}: {n_act} of {EL} local experts active, {n_items} work items, "
                f"max {int((aff != 0).sum(0).max())} rows per expert"
                + ("" if exact is None else f"; table experts {table_ids}, device mapping equals the table: {exact}"))
            return err

        return fn

    for M in (32, 64):
        for routing in MOE_ROUTINGS:
            cases.append(Case(f"moe_m{M}_{routing}", f"moe_m{M}", moe_case(M, routing)))

    # the cases' own test pools (not the engine's): at least 17 slots (B 16 rows on distinct slots) whatever the
    # profile's engine slots (C1 plan 1: the latency profile serves with 3)
    S, cmax = max(eng.ecfg.slots, 17), eng.ecfg.cmax
    C = cmax

    dsa_fns = {}  # the compiled DSA region per B (the edge case reuses its test's region: same shapes, no retrace)

    def dsa_case(B: int, nv: int, edge: bool = False):
        def fn():
            import functools

            if edge:
                x, c, slots, start, n_valid = dsa_edge_inputs(B, S, cmax, C, 6000 + B, w_attn["idx_ape"])
            else:
                x, c, slots, start, n_valid = dsa_case_inputs(B, nv, S, cmax, C, 3000 + B, w_attn["idx_ape"])
            cd = {k: v.to(dev) for k, v in c.items()}
            if B not in dsa_fns:
                dsa_fns[B] = compile_fn(functools.partial(_dsa_region, C=C))
            f = dsa_fns[B]
            y, sc, sel = f(x.to(dev), wd_attn, cd["lat"], cd["ik"], cd["ig"], cd["pk"], slots.to(dev), start.to(dev),
                           n_valid.to(dev))
            y, sc, sel = y.cpu().float(), sc.cpu().float(), sel.cpu().float()
            del cd
            return dsa_check(x, c, slots, start, n_valid, C, y, sc, sel, w_attn)

        return fn

    cases.append(Case("dsa_b8", "dsa_b8", dsa_case(8, 7)))
    cases.append(Case("dsa_b8_edge", "dsa_b8", dsa_case(8, 7, edge=True)))
    cases.append(Case("dsa_b16", "dsa_b16", dsa_case(16, 16)))
    cases.append(Case("dsa_b16_edge", "dsa_b16", dsa_case(16, 15, edge=True)))

    w_hc = mhc.shard_hc(ck, LAYER)  # CPU copy of the layer's mHC weights (replicated: every rank holds the same)
    mhc_fn = compile_fn(_mhc_region)

    def mhc_case(N: int, which: str):
        def fn():
            streams, y = mhc_case_inputs(N, seed=5000 + 31 * N + (which == "ffn"))
            outs = mhc_fn(streams.to(dev), y.to(dev), eng.w[LAYER]["hc"][which])
            return mhc_check(streams, y, w_hc[which], [o.cpu().float() for o in outs])

        return fn

    for test, rows in MHC_ROWS.items():
        for N in rows:
            for which in ("attn", "ffn"):
                cases.append(Case(f"{test}_n{N}_{which}", test, mhc_case(N, which)))

    # round 9: the KDA prefill NKI kernel on a KDA layer (this rank's TP head shard), T 2048, non-zero state
    assert not cfg.is_dsa(KDA_LAYER) and KDA_LAYER in eng.w, KDA_LAYER
    w_kda = kda.shard_kda(ck, KDA_LAYER, eng.tp_rank, eng.tp)  # CPU copy of exactly this rank's shard
    in_norm = ck.get(f"layers.{KDA_LAYER}.input_layernorm.weight")
    wd_kda = eng.w[KDA_LAYER]["attn"]
    Hl = kda.heads_of(w_kda)
    kda_fn = compile_fn(_kda_region)  # both cases: the same shapes (one compile)

    def kda_case(nv: int):
        def fn():
            import torch

            x, conv, ssm = kda_case_inputs(KDA_T, Hl, seed=7000 + nv, norm_w=in_norm)
            n = torch.tensor(nv, dtype=torch.int32)
            out, conv2, ssm2 = kda_fn(x.to(dev), wd_kda, conv.to(dev), ssm.to(dev), n.to(dev))
            out, conv2, ssm2 = out.cpu().float(), conv2.cpu().float(), ssm2.cpu().float()
            return kda_check(x, w_kda, conv, ssm, nv, out, conv2, ssm2)

        return fn

    for name, nv in KDA_CASES.items():
        cases.append(Case(name, "kda_prefill", kda_case(nv)))

    # round 10: the NKI block (kda_fn, the region above) against the compiled torch block, same shard and inputs
    kda_torch_fn = compile_fn(_kda_torch_region)  # both cases: the same shapes (one compile)

    def kda_vs_torch_case(nv: int):
        def fn():
            import torch

            x, conv, ssm = kda_vs_torch_inputs(KDA_T, Hl, seed=7000 + nv, norm_w=in_norm)
            n = torch.tensor(nv, dtype=torch.int32)
            outs = []
            for f in (kda_fn, kda_torch_fn):  # the NKI block, then the torch block: fresh device copies of the inputs
                o = f(x.to(dev), wd_kda, conv.to(dev), ssm.to(dev), n.to(dev))
                outs.append([t.cpu().float() for t in o])
            score, d = kda_vs_torch_check(nv, *outs)
            log(f"selftest kda_vs_torch n_valid {nv} (input rows x{KDA_VS_TORCH_SCALE:g}): new ssm rel {d['ssm']:.3e} "
                f"(<= {KDA_VS_TORCH_LIMITS['ssm']:g}), partial rel {d['out']:.3e} (<= {KDA_VS_TORCH_LIMITS['out']:g}), "
                f"conv equal {d['conv_equal']}, finite {d['finite']}: score {score:.3e} (<= 1)")
            return score

        return fn

    for name, nv in KDA_VS_TORCH_CASES.items():
        cases.append(Case(name, "kda_vs_torch", kda_vs_torch_case(nv)))

    # round 11: the decode NKI region against the torch decode region, same shard, fresh test pools, distinct slots
    dec_fns = {}  # (region, B) -> compiled region (each region and B compiles once)

    def kda_decode_case(B: int):
        def fn():
            x, cp, sp, sl = kda_decode_vs_torch_inputs(B, Hl, S, seed=9000 + B, norm_w=in_norm)
            for region in (_kda_decode_region, _kda_decode_torch_region, _kda_decode_in_place_region):
                if (region, B) not in dec_fns:
                    dec_fns[(region, B)] = compile_fn(region)
            # the copy region (plan 9's form), then the torch block from its yin: fresh copies of the pools each (the
            # regions write them in place)
            cpc, spc = cp.to(dev, copy=True), sp.to(dev, copy=True)
            o = dec_fns[(_kda_decode_region, B)](x.to(dev), wd_kda, cpc, spc, sl.to(dev))
            nki = [t.cpu() for t in o]
            # plan 20: the engine's in-place region on fresh copies: bitwise the copy region (outputs, every slot)
            cpi, spi = cp.to(dev, copy=True), sp.to(dev, copy=True)
            oi = [t.cpu() for t in dec_fns[(_kda_decode_in_place_region, B)](x.to(dev), wd_kda, cpi, spi, sl.to(dev))]
            ipd = kda_in_place_check(oi, nki, (cpi.cpu(), spi.cpu()), (cpc.cpu(), spc.cpu()), (cp, sp), sl,
                                     tol=kda.DECODE_IN_PLACE_TOL)
            tol_txt = "" if kda.DECODE_IN_PLACE_TOL is None else (
                f" (plan 8 stage B, within {kda.DECODE_IN_PLACE_TOL}: ssm rel {ipd['ssm_rel']:.3e}, partial rel "
                f"{ipd['partial_rel']:.3e}, finite {ipd['finite']})")
            log(f"selftest kda_decode_in_place B {B}: partial {ipd['partial']}, yin {ipd['yin']}, conv pool "
                f"{ipd['conv_pool']}, ssm pool {ipd['ssm_pool']} bitwise the copy region's; untouched slots "
                f"{ipd['untouched']}{tol_txt}: ok {ipd['ok']}")
            r = dec_fns[(_kda_decode_torch_region, B)](x.to(dev), o[3], wd_kda, cp.to(dev, copy=True),
                                                       sp.to(dev, copy=True), sl.to(dev))
            ref = [t.cpu() for t in r]
            inproj = inproj_check(nki[3], ref[3], x, w_kda["w_in"])
            score, d = kda_decode_vs_torch_check([t.float() for t in nki[:3]], [t.float() for t in ref[:3]], inproj)
            if not ipd["ok"]:
                score = float("inf")  # plan 20: the in-place region differs from the copy region
            log(f"selftest kda_decode_vs_torch B {B} (input rows x{KDA_DEC_SCALE:g}, slots {sl.tolist()}; fused kernel "
                f"vs the compiled torch block from its yin): new ssm rel {d['ssm']:.3e} (<= {KDA_DEC_LIMITS['ssm']:g}), "
                f"partial rel {d['out']:.3e} (<= {KDA_DEC_LIMITS['out']:g}; reference partial bf16-valued "
                f"{d['ref_partial_bf16']}), conv equal {d['conv_equal']}, finite {d['finite']}; in-projection vs the "
                f"compiled GEMM: rel {inproj['rel']:.2e} (<= {KDA_DEC_INPROJ['rel']:g}), max {inproj['max_ulps']:.2f} "
                f"ulps, excess {inproj['max_excess']:.2e} of sum|x w| (<= {KDA_DEC_INPROJ['cancel']:.2e}), "
                f"{inproj['n_diff']} elements differ, ok {inproj['ok']}: score {score:.3e} (<= 1)")
            return score

        return fn

    for name, B in KDA_DEC_CASES.items():
        cases.append(Case(name, "kda_decode_vs_torch", kda_decode_case(B)))

    # round 14: the NKI DSA decode front (the production default, `_dsa_region`) against the compiled torch DSA decode
    # block (`_dsa_torch_region`) on layer 3, this rank's shard, fresh device copies of the same host caches
    front_fns = {}  # (front, B, C) -> compiled region

    def front_region(front: str, B: int, C: int):
        import functools

        key = (front, B, C)
        if key not in front_fns:
            if front == "nki" and C == cmax and B in dsa_fns:
                front_fns[key] = dsa_fns[B]  # the dsa_b8 / dsa_b16 region: the same production path and shapes
            else:
                region = _dsa_region if front == "nki" else _dsa_torch_region
                front_fns[key] = compile_fn(functools.partial(region, C=C))
        return front_fns[key]

    def run_front(front: str, C: int, x, c, slots, start, n_valid):
        B = x.shape[0]
        cd = {k: v.to(dev, copy=True) for k, v in c.items()}  # the regions write the caches in place
        y, sc, sel = front_region(front, B, C)(x.to(dev), wd_attn, cd["lat"], cd["ik"], cd["ig"], cd["pk"],
                                               slots.to(dev), start.to(dev), n_valid.to(dev))
        out = (y.cpu().float(), sc.cpu().float(), sel.cpu().float(), {k: v.cpu() for k, v in cd.items()})
        del cd
        return out

    def dsa_front_case(name: str, B: int, kind: str):
        def fn():
            C = 2048 if kind == "c2048" else cmax
            for attempt in range(DSA_FRONT_RESEEDS + 1):  # seeds are rank-independent
                seed = 12000 + 1000 * attempt + 10 * B + ("long", "edge", "c2048").index(kind)
                x, c, slots, start, n_valid, info = dsa_front_inputs(B, S, cmax, C, seed, kind, w_attn)
                ref = run_front("torch", C, x, c, slots, start, n_valid)
                gap = near_tie_gap(ref[1], start, n_valid)  # the torch block's scores only, never the NKI outputs
                if gap >= DSA_FRONT_TIE_GAP:
                    break
                log(f"selftest {name}: near tie in the torch block's scores (gap {gap:.2e} < {DSA_FRONT_TIE_GAP:g} of "
                    f"the row max) at seed {seed}: re-seed ({attempt + 1} of {DSA_FRONT_RESEEDS})")
            nki = run_front("nki", C, x, c, slots, start, n_valid)
            score, d = dsa_front_check(start, n_valid, nki, ref)
            probe = dsa_front_qidx_probe(x, w_attn, slots, start, n_valid, ref[3]["pk"], ref[1])
            log(f"selftest {name} (B {B}, C {C}, seed {seed}, pos {info['pos']}, prefill-state rows "
                f"{info['prefill_rows']}, designed ties {[(r, s) for r, s, _ in info['ties']]}): sets equal "
                f"{d['sets_equal']} ({d['rows_differing']} rows differ), exact on its own scores {d['exact']}, caches "
                f"equal {d['caches_equal']}, finite {d['finite']}, y rel {d['y']:.3e} (<= {DSA_FRONT_Y_LIMIT:g}), "
                f"selected {d['n_sel']}; probe (no verdict): max |dscore| {d['max_dscore']:.2e} of the max, smallest "
                f"boundary gap {gap:.2e}, torch scores vs CPU fp32 q_idx {probe['rel_fp32_qidx']:.2e} / bf16 q_idx "
                f"{probe['rel_bf16_qidx']:.2e}: score {score:.3e} (<= 1)")
            return score

        return fn

    for name, (B, kind) in DSA_FRONT_CASES.items():
        cases.append(Case(name, "dsa_front_vs_torch", dsa_front_case(name, B, kind)))

    # round 17: the fused mHC block-boundary kernels against the compiled torch composition (layer 3's weights)
    hcd = eng.w[LAYER]["hc"]
    mn_fns = {}  # (region, N) -> compiled region

    def mhc_norm_case(N: int, which: str):
        def fn():
            a, b = ("attn", "ffn") if which == "attn" else ("ffn", "attn")
            na, nb = ("in_norm", "post_norm") if which == "attn" else ("post_norm", "in_norm")
            streams, y = mhc_case_inputs(N, seed=17000 + 31 * N + (which == "ffn"))
            _, y3 = mhc_case_inputs(N, seed=19000 + 31 * N + (which == "ffn"))  # round 19: block b's hc_post input
            for region in (_mhc_norm_region, _mhc_norm_torch_region):
                if (region, N) not in mn_fns:
                    mn_fns[(region, N)] = compile_fn(region)
            sd, yd, y3d = streams.to(dev), y.to(dev), y3.to(dev)
            o = mn_fns[(_mhc_norm_region, N)](sd, yd, y3d, hcd[a], hcd[na], hcd[b], hcd[nb])
            o_t = mn_fns[(_mhc_norm_torch_region, N)](sd, yd, y3d, o[1], o[2], o[4], hcd[a], hcd[na], hcd[b], hcd[nb])
            outs = [[t.cpu() for t in o], [t.cpu() for t in o_t]]
            val, d = mhc_norm_check(streams, y, y3, w_hc[a], w_hc[na], w_hc[b], w_hc[nb], *outs)
            log(f"selftest mhc_norm_vs_torch N {N} {which} (blocks {a} -> {b}): coef vs round 4 {d['coef_vs_round4']:.2e} "
                f"(<= {MHC_COEF_LIMIT:g}; bitwise {d['coef_bitwise']}; programs / partitions equal "
                f"{d['programs_equal']}), streams bitwise {d['streams_bitwise']}, h vs the compiled "
                f"torch norm rel {d['h_vs_torch']:.2e} / {d['h2_vs_torch']:.2e} (<= {MHC_NORM_H_LIMIT:g}; max ulps "
                f"{d['h_max_ulps']:.1f} / {d['h2_max_ulps']:.1f}), finite {d['finite']}; vs fp32 "
                + ", ".join(f"{k} {v:.2e}" for k, v in d["vs_fp32"].items()) + f": {val:.3e} (<= {TOL:g})")
            return val

        return fn

    for N in MHC_NORM_ROWS:
        for which in ("attn", "ffn"):
            cases.append(Case(f"mhc_norm_vs_torch_n{N}_{which}", "mhc_norm_vs_torch", mhc_norm_case(N, which)))
    # round 16: the prefill FP8 MoE kernel on device (layer 3, this rank's table experts) at M 4096 and the engine's
    # M 16384 (one region per M), from a routing through the production slot mapping, onto a shared partial; sparse
    # fp32 reference on sampled routed rows
    moe_p_fn = compile_fn(_moe_prefill_region)

    def moe_prefill_case(test: str, routing: str):
        def fn():
            import torch

            t0 = time.monotonic()
            M = MOE_PREFILL_M[test]
            x = _normed_rows(M, moe.HIDDEN, seed=13000 + M, norm_w=norm_w)
            g = torch.Generator().manual_seed(13100 + M + rank)
            sh = torch.randn(M, moe.HIDDEN, generator=g) * 0.05
            copy_slot = "pf_slot_ids" in w_ffn  # plan 14: the 10 prefill slots, rows split among holders
            if routing == "router":
                wts, ids = moe.router(x, w_ffn)  # the layer's real router (fp32, + bias, x2.5) on CPU
            else:
                if copy_slot:  # plan 14: an uncopied table expert on every row (all M rows here) + this rank's
                    #   copy on every row (split among its holders: this rank computes its part)
                    hold = PL.holders(LAYER)
                    hot = next((e for i in range(EL) for e in [table_ids[(rank + i) % EL]] if len(hold[e]) == 1),
                               table_ids[rank % EL])
                    wts, ids = prefill_hot_routing(M, hot, seed=13200 + M + rank, also=PL.copy_expert(LAYER, rank))
                else:
                    wts, ids = prefill_hot_routing(M, table_ids[rank % EL], seed=13200 + M + rank)
            if copy_slot:  # independent plain-Python mapping from the decode table + the copy table
                aff = PL.python_prefill_affinities(wts, ids, LAYER, rank)
            else:
                aff = PL.python_affinities(wts, ids, LAYER, rank)  # independent plain-Python mapping from the table
            # plan 4: the in-place kernel consumes its sh, so the region gets its own copy (sh is the reference's)
            y, aff_dev = moe_p_fn(x.to(dev), wts.to(dev), ids.to(dev), sh.to(dev, copy=True), wd_ffn)
            y, aff_dev = y.cpu().float(), aff_dev.cpu()  # (the device outputs are released here)
            exact = bits_equal(aff_dev, aff)  # the device's mapping must be the table's, bit for bit
            unrouted = (aff == 0).all(1)
            sh_kept = bits_equal(y[unrouted], sh[unrouted])  # unrouted rows: the shared partial, bit for bit
            finite = bool(y.isfinite().all())
            rows = prefill_reference_rows(aff)
            threads = torch.get_num_threads()
            torch.set_num_threads(min(threads, MOE_PREFILL_THREADS))
            try:
                ref = moe_prefill_reference(x, moe.prefill_weights(w_ffn) if copy_slot else w_ffn, aff, sh, rows)
            finally:
                torch.set_num_threads(threads)
            err = _rel(y[rows] - sh[rows], ref - sh[rows]) if exact and sh_kept and finite else float("inf")
            load = (aff != 0).sum(0)
            n_act = int((load > 0).sum())
            tiles = int(((load + 127) // 128).sum())
            log(f"selftest {test}_{routing} M={M}: {n_act} of {aff.shape[1]} local slots active, {tiles} tiles of 128 rows, "
                f"max {int(load.max())} rows per expert, FP8 bytes streamed {n_act * 25_165_824} ({n_act} x 25.2 MB); "
                f"device mapping equals the table: {exact}; unrouted rows ({int(unrouted.sum())}) equal sh bit for "
                f"bit: {sh_kept}; finite {finite}; {len(rows)} reference rows, routed rel err {err:.3e}, "
                f"{time.monotonic() - t0:.1f} s")
            return err

        return fn

    # i15 plan 2: padded rows leave the MoE (the engine's `moe.keep_routing` on device) at the engine's M 16384
    moe_pk_fn = compile_fn(_moe_prefill_keep_region)

    def moe_prefill_pad_case(test: str):
        def fn():
            import torch

            t0 = time.monotonic()
            M = MOE_PREFILL_M[test]
            T = M // len(MOE_PREFILL_PAD_NS)
            x = _normed_rows(M, moe.HIDDEN, seed=13300 + M, norm_w=norm_w)
            g = torch.Generator().manual_seed(13400 + M + rank)
            sh = torch.randn(M, moe.HIDDEN, generator=g) * 0.05
            wts, ids = moe.router(x, w_ffn)  # the layer's real router on CPU
            valid = torch.cat([torch.arange(T) < n for n in MOE_PREFILL_PAD_NS])
            keep = valid.to(torch.float32).view(M, 1)
            wk = moe.keep_routing(wts, keep)
            if "pf_slot_ids" in w_ffn:
                aff = PL.python_prefill_affinities(wk, ids, LAYER, rank)
            else:
                aff = PL.python_affinities(wk, ids, LAYER, rank)
            xd, wd, idd = x.to(dev), wts.to(dev), ids.to(dev)
            y, aff_dev = moe_pk_fn(xd, wd, idd, keep.to(dev), sh.to(dev, copy=True), wd_ffn)
            y, aff_dev = y.cpu().float(), aff_dev.cpu()
            yu, _ = moe_pk_fn(xd, wd, idd, torch.ones(M, 1).to(dev), sh.to(dev, copy=True), wd_ffn)
            yu = yu.cpu().float()
            exact = bits_equal(aff_dev, aff)  # the masked mapping must be the table's of the masked routing
            pad_sh = bits_equal(y[~valid], sh[~valid])  # padded rows: no routed work, the shared partial bit for bit
            same = bits_equal(y[valid], yu[valid])  # valid rows: unchanged by the mask, bit for bit
            finite = bool(y.isfinite().all())
            rows = prefill_reference_rows(aff)
            threads = torch.get_num_threads()
            torch.set_num_threads(min(threads, MOE_PREFILL_THREADS))
            try:
                ref = moe_prefill_reference(x, moe.prefill_weights(w_ffn) if "pf_slot_ids" in w_ffn else w_ffn, aff,
                                            sh, rows)
            finally:
                torch.set_num_threads(threads)
            ok = exact and pad_sh and same and finite
            err = _rel(y[rows] - sh[rows], ref - sh[rows]) if ok else float("inf")
            log(f"selftest {MOE_PREFILL_PAD_CASE} M={M} valid rows per group {MOE_PREFILL_PAD_NS}: "
                f"{int((~valid).sum())} padded rows, masked mapping equals the table: {exact}; padded rows equal "
                f"sh bit for bit: {pad_sh}; valid rows equal the unmasked call bit for bit: {same}; finite {finite}; "
                f"{len(rows)} reference rows, routed rel err {err:.3e}, {time.monotonic() - t0:.1f} s")
            return err

        return fn

    for test in MOE_PREFILL_TESTS:
        for routing in MOE_PREFILL_ROUTINGS:
            cases.append(Case(f"{test}_{routing}", test, moe_prefill_case(test, routing)))
        if test == "moe_prefill_m16384":
            cases.append(Case(MOE_PREFILL_PAD_CASE, test, moe_prefill_pad_case(test)))

    # plan 6: the production DSA prefill (the NKI prefill attention) at the served chunk, largest buckets
    def dsa_prefill_case(name: str, C: int, start: int, nv: int):
        def fn():
            import functools

            from glmflash.neuron.ops import dsa as D

            Cc = min(C, cmax)
            T = DSA_PREFILL_T
            x, c, slots, st, n_valid = dsa_prefill_inputs(T, S, cmax, start, nv, 18000 + Cc)
            cd = {k: v.to(dev) for k, v in c.items()}
            # plan 17: in a TP group (the inputs are the same on every rank of it) the engine's split front: this
            # rank's rows + the mask all-gather, as the prefill DSA region runs it
            from glmflash.neuron.engine import engine as E

            own = eng._own_rows(T) if (E._GROUPS.get("tp") is not None and hasattr(eng, "_own_rows")) else None
            f = compile_fn(functools.partial(_dsa_region, C=Cc, mask_gather=None if own is None else E._tp_gather))
            y, sc, sel = f(x.to(dev), wd_attn, cd["lat"], cd["ik"], cd["ig"], cd["pk"], slots.to(dev), st.to(dev),
                           n_valid.to(dev), own_rows=own)
            y, sc, sel = y.cpu().float(), sc.cpu().float(), sel.cpu().float()
            del cd
            rows = dsa_prefill_rows(nv)
            err = dsa_prefill_check(x, c, slots, st, n_valid, Cc, y, sc, sel, w_attn, rows)
            log(f"selftest {name} (T {T}, start {start}, C {Cc}, cmax {cmax}, n_valid {nv}, attn "
                f"{'nki_prefill' if D.prefill_kernel_ok(T, Cc) else 'dense'}, start_max "
                f"{D.prefill_start_max(T, Cc, cmax)}, front split {own is not None}, {len(rows)} reference rows): "
                f"{err:.3e} (<= {TOL:g})")
            return err

        return fn

    for name, (C, start, nv) in DSA_PREFILL_CASES.items():
        cases.append(Case(name, "dsa_prefill", dsa_prefill_case(name, C, start, nv)))
    return cases


L64_MOE_LAYER, L64_KDA_LAYER = 3, 4
L64_ROWS_CASES = (2, 4)  # C2 / C4 plan 1: the multi-row latency decode's row buckets (every l64 profile runs them)


def l64_cases(eng, log) -> list[Case]:
    """C1 plan 1: the latency layout's kernels on this rank's own latency shard, no collectives.
      l64_moe  (layer 3, 1 row, 3 seeds) the router fused into the packed k-64 slice kernel (`moe_slice.
               route_slice64_partial`, the decode path) on the rank's slice table vs the fp32 CPU reference of the
               same slice (`moe_slice.reference`: the 8 experts of the fp32 router's choice + the shared expert, slice
               = the launch rank); the kernel's selection must equal the fp32 router's (else inf)
      l64_moe  (C2 / C4 plan 1: R 2 and 4) the multi-row MoE path, see `moe_rows_case`
      l64_moe  (C1 plan 10, GLM_L64_MOE_LAT on) the latency variant bitwise today's kernel (`l64_moe_lat_cases`)
      l64_kda  (layer 4, B 1, 2, 4 and 8) the Hl-2 fused KDA decode kernel (`kda_hl2`, copy form; the in-place stage A form
               the decode runs is bitwise the copy form, j4) vs the compiled torch decode block from its yin
               (`kda_decode_vs_torch_check`, score <= 1), on this rank's TP32 KDA shard"""
    import torch

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import kda, moe_slice as MS
    from glmflash.neuron.ops.common import to_device
    from glmflash.neuron.ops.kda_hl2 import kernels
    from glmflash.reference.weights import Checkpoint

    L64 = eng.l64
    ck = Checkpoint(eng.cfg.model_dir)
    dev = eng.dev
    grank = L64.rank
    E = eng.cfg.num_experts
    w = L64.w[L64_MOE_LAYER]["ffn"]
    gate = w["gate"].cpu().float()
    bias = w["bias"].cpu().float()
    norm_w = ck.get(f"layers.{L64_MOE_LAYER}.post_attention_layernorm.weight")
    f_route = rt.compile(lambda x, g, b, t: MS.route_slice64_partial(x, g, b, t))

    def moe_case(seed):
        def fn():
            x = _normed_rows(1, 4096, seed, norm_w)
            y = f_route(x.to(dev), w["gkp"], w["bias"], w["tab"]).cpu()
            wts, ids = MS.route(x, gate, bias, "f32")
            ex = sorted(int(e) for e in ids[0])
            p = f"layers.{L64_MOE_LAYER}.mlp."
            rows = [MS.slice_layout(*MS.expert_weights(ck, L64_MOE_LAYER, e), 32, grank) for e in ex]
            rows.append(MS.slice_layout(*MS.expert_weights(ck, L64_MOE_LAYER, "shared"), 32, grank))
            tab = MS.stack_table(rows)
            pos = {e: i for i, e in enumerate(ex)}
            it, af = MS.pair_items(wts, torch.tensor([[pos[int(e)] for e in ids[0]]]), len(ex), len(ex))
            ref = MS.reference(x, tab, it, af)
            del p
            return _rel(y, ref)
        return fn

    from glmflash.neuron.engine import l64 as L64M

    f_rows = rt.compile(lambda x, g, b, t, k: L64M._ffn_partial(x, {"gate": g, "bias": b, "tab": t, "gkp": k}))

    def moe_rows_case(R, seed):
        """C2 / C4 plan 1: the multi-row MoE path (torch router: fp32 logits from the bf16 gate, sigmoid top-8, 8 R
        (row, expert) items + the shared slice -> the packed k-64 kernel) at R rows vs the per-row fp32 reference;
        inf unless every row's output is bitwise the same with its rows rolled (another position) and with its batch
        mates replaced (row isolation)."""
        def fn():
            x = _normed_rows(R, 4096, seed, norm_w)
            y = f_rows(x.to(dev), w["gate"], w["bias"], w["tab"], w["gkp"]).cpu()
            y_roll = f_rows(torch.roll(x, 1, 0).to(dev), w["gate"], w["bias"], w["tab"], w["gkp"]).cpu()
            x_mates = torch.cat([x[:1], _normed_rows(R - 1, 4096, seed + 100, norm_w)]) if R > 1 else x
            y_mates = f_rows(x_mates.to(dev), w["gate"], w["bias"], w["tab"], w["gkp"]).cpu()
            iso = all(bits_equal(y_roll[(r + 1) % R], y[r]) for r in range(R)) and bits_equal(y_mates[0], y[0])
            refs = []
            for r in range(R):
                wts, ids = MS.route(x[r:r + 1], gate, bias, "f32")
                ex = sorted(int(e) for e in ids[0])
                tab_rows = [MS.slice_layout(*MS.expert_weights(ck, L64_MOE_LAYER, e), 32, grank) for e in ex]
                tab_rows.append(MS.slice_layout(*MS.expert_weights(ck, L64_MOE_LAYER, "shared"), 32, grank))
                pos = {e: i for i, e in enumerate(ex)}
                it, af = MS.pair_items(wts, torch.tensor([[pos[int(e)] for e in ids[0]]]), len(ex), len(ex))
                refs.append(MS.reference(x[r:r + 1], MS.stack_table(tab_rows), it, af))
            rel = _rel(y, torch.cat(refs))
            log(f"l64_moe R {R}: rel {rel:.3e}, rows isolated (rolled, mates replaced): {iso}")
            return rel if iso else float("inf")
        return fn

    cases = [Case(f"l64_moe_s{s}", "l64_moe", moe_case(s)) for s in (11, 12, 13)]
    cases += [Case(f"l64_moe_r{R}", "l64_moe", moe_rows_case(R, 20 + R)) for R in L64_ROWS_CASES]
    if MS.MOE_LAT != "0":  # C1 plan 10: the latency variant the decode runs, bitwise today's kernel
        cases += l64_moe_lat_cases(w, dev, MS.MOE_LAT, norm_w, log)
    if L64M._W.get("mr"):  # plan 4 (c1-mtp): the fused rows kernel the verify runs, every row bitwise the 1-row kernel's
        cases += l64_moe_rows_cases(w, dev, norm_w, log)
    a = grank % 32
    w_kda = kda.shard_kda(ck, L64_KDA_LAYER, a, 32)
    wd = to_device(w_kda, dev)
    kc = kernels()[0]
    norm_k = ck.get(f"layers.{L64_KDA_LAYER}.input_layernorm.weight")

    def kda_case(B):
        def fn():
            x, cp, sp, sl = kda_decode_vs_torch_inputs(B, 2, 17, seed=600 + B, norm_w=norm_k)
            prev = kda.use_fused_decode_kernel(lambda *args: kc[kda.DECODE_PROGS](*args))
            try:
                prod = rt.compile(_kda_decode_region)
                ref = rt.compile(_kda_decode_torch_region)
                o = prod(x.to(dev), wd, cp.to(dev, copy=True), sp.to(dev, copy=True), sl.to(dev))
                nk = [t.cpu() for t in o]
                r = ref(x.to(dev), o[3], wd, cp.to(dev, copy=True), sp.to(dev, copy=True), sl.to(dev))
                rf = [t.cpu() for t in r]
            finally:
                kda.use_fused_decode_kernel(prev)
            inproj = inproj_check(nk[3], rf[3], x, w_kda["w_in"])
            score, d = kda_decode_vs_torch_check([t.float() for t in nk[:3]], [t.float() for t in rf[:3]], inproj)
            log(f"l64_kda B {B}: {d}")
            return score
        return fn

    cases += [Case(f"l64_kda_b{B}", "l64_kda", kda_case(B)) for B in (1,) + L64_ROWS_CASES + (8,)]
    if getattr(L64, "mtp", False):  # plan 13: the verify's KDA chain kernel
        cases += [Case(f"mtp_kda_chain_b{B}", "mtp_kda", mtp_kda_case(wd, norm_k, B, dev, log))
                  for B in (L64M_K() + 1,)]
    from glmflash.neuron.engine import l64 as L64M

    gather = L64M.gather_on() and getattr(eng.ecfg, "l64_rows", 1) == 1  # C1 plan 3: the decode sums in the mHC
    #   kernels at R 1 (`l64._gather`); the 2 / 4-row profiles keep fused20 + fold, which mhc_norm_vs_torch covers
    if L64M.MHC != "fused20" or L64M.MHC_SPLIT or gather:  # the latency decode runs mhc_l64_nki kernels (C1 plan 2:
        # the split z kernels + comb20; plan 3: the gather kernels, a 64-rank collective: every rank of the launch
        # appends these cases after the same device cases and runs them in the same order, as it runs the decode)
        cases += l64_mhc_cases(L64.w[LAYER]["hc"], log, rank=L64.rank, gather=gather)
    if gather and L64M._W.get("vg") and L64M._W.get("sp"):  # plan 5 (c1-mtp): the verify's N = k + 1 boundary
        # kernels with the spread Sinkhorn bitwise the replicated one's (a 64-rank collective, as the gather arm)
        cases += l64_mhc_spread_cases(L64.w[LAYER]["hc"], log, L64M.MTP_K + 1, rank=L64.rank)
    return cases


def L64M_K() -> int:
    from glmflash.neuron.engine import l64 as L64M

    return L64M.MTP_K


def _kda_chain_region(x, w, conv, ssm, slot_in, slots_out):
    """Plan 13: the chain-mode KDA kernel (in place: nothing reads the pools after it) -> the rank's fp32 partial."""
    from glmflash.neuron.ops import kda
    from glmflash.neuron.ops.kda_hl2 import chain_args, chain_kernel

    parts, _yq, _yx = chain_kernel()[kda.DECODE_PROGS](*chain_args(x, w, conv, ssm, slot_in, slots_out))
    return kda.sum_parts(parts)


def _kda_ip1_region(x, w, conv, ssm, slots):
    """Plan 13: the l64 decode's one-row in-place KDA kernel (stage A, Hl 2) -> the rank's fp32 partial."""
    from glmflash.neuron.ops import kda
    from glmflash.neuron.ops.kda_hl2 import ip_kernel

    parts, _yq, _yx = ip_kernel()[kda.DECODE_PROGS](*kda.decode_fused_args(x, w, conv, ssm, slots))
    return kda.sum_parts(parts)


def mtp_kda_case(wd, norm_w, B: int, dev, log):
    """Plan 13 (mtp_kda): the verify's KDA chain kernel at B rows of one request (input slot 3, snapshots into slots
    5, 9, 7, 11, ...) vs B sequential one-row in-place calls on a copy of the pools (the l64 decode's kernel, slot 3):
    -> the number of rows whose partial, conv snapshot or ssm snapshot differs bitwise (0 passes)."""
    def fn():
        import torch

        from glmflash.neuron import runtime as rt

        S, s_in = 16, 3
        outs = [5, 9, 7, 11, 13, 15, 4, 6][:B]
        x, cp, sp, _ = kda_decode_vs_torch_inputs(B, 2, S, seed=900 + B, norm_w=norm_w)
        f1, fc = rt.compile(_kda_ip1_region), rt.compile(_kda_chain_region)
        cs, ss = cp.to(dev, copy=True), sp.to(dev, copy=True)
        sl = torch.tensor([s_in], dtype=torch.int32).to(dev)
        ref_p, snaps = [], []
        for b in range(B):
            ref_p.append(f1(x[b:b + 1].to(dev), wd, cs, ss, sl).cpu())
            snaps.append((cs.cpu()[s_in].clone(), ss.cpu()[s_in].clone()))
        cc, sc = cp.to(dev, copy=True), sp.to(dev, copy=True)
        p = fc(x.to(dev), wd, cc, sc, sl, torch.tensor(outs, dtype=torch.int32).to(dev)).cpu()
        cch, sch = cc.cpu(), sc.cpu()
        bad = [b for b in range(B) if not (bits_equal(p[b:b + 1], ref_p[b]) and bits_equal(cch[outs[b]], snaps[b][0])
                                           and bits_equal(sch[outs[b]], snaps[b][1]))]
        kept = bits_equal(cch[s_in], cp[s_in]) and bits_equal(sch[s_in], sp[s_in])
        rel = max(float((p[b:b + 1] - ref_p[b]).norm() / ref_p[b].norm()) for b in range(B))
        log(f"mtp_kda B {B}: rows differing bitwise {bad}, max partial rel {rel:.3e}, input slot kept {kept}")
        return float(len(bad) + (0 if kept else 1))
    return fn


L64_MHC_ROWS = (1, 2, 4)  # C1 plan 1 mHC sub-step: the latency decode's rows (C1, and the 2 / 4-row buckets)


def _l64_mhc_region(streams, y, y3, w_a, nw_a, w_b, nw_b, variant, own=None, n_b=64, mode="sbuf", spread=None):
    """C1 plan 1 mHC sub-step: `_mhc_norm_region` with the latency decode's mHC kernels (`mhc_l64_nki` `variant`):
    hc_pre_norm (block a), the boundary kernel (block a's hc_post, block b's hc_pre_norm: with (b, a) = (attn, ffn)
    of the next layer this is the l64 fold), block b's hc_post. Outputs as `_mhc_norm_region`.
    C1 plan 3 ("gather"): the production gather kernels with their 64-rank all-gather; rank 0 contributes y / y3 and
    every other rank zeros (own [2]: the flags of the n_b-rank and the 64-rank kernel: 1.0 on rank 0, and for n_b 32 also
    on rank 32: the "ar" mode reduces each 32-rank half on its own), so every in-kernel sum is y exactly;
    the coefficients returned are comb20 of the z kernels' logits (the Sinkhorn the gather kernels run in-kernel must
    match them: the streams are checked bitwise against hc_post on these coefficients)."""
    from glmflash.neuron.ops import mhc_l64_nki as ML

    if variant == "gather":
        import torch

        zero = torch.zeros((), dtype=y.dtype, device=y.device)
        py, py3 = torch.where(own[0:1] > 0, y, zero), torch.where(own[1:2] > 0, y3, zero)
        h, cfz = ML.pre_norm_z(streams, w_a, nw_a, MHC_NORM_EPS)
        cf = ML.comb20(cfz)
        kw = {} if spread is None else dict(spread=spread)  # plan 5 (c1-mtp): l64_mhc_spread picks the Sinkhorn
        s2, h2, cfz2 = ML.gpost_pre_norm_z(py, streams, cfz, w_b, nw_b, n_b, MHC_NORM_EPS, mode=mode, **kw)
        cf2 = ML.comb20(cfz2)
        s3 = ML.gpost(py3, s2, cfz2, 64, mode=mode, **kw)
        return h.contiguous(), cf.contiguous(), s2.contiguous(), h2.contiguous(), cf2.contiguous(), s3.contiguous()

    if variant == "split":  # C1 plan 2: the z kernels + comb20 (the Sinkhorn in its own kernel)
        h, cf = ML.pre_norm_z(streams, w_a, nw_a, MHC_NORM_EPS)
        cf = ML.comb20(cf)
        s2, h2, cf2 = ML.post_pre_norm_z(y, streams, cf, w_b, nw_b, MHC_NORM_EPS)
        cf2 = ML.comb20(cf2)
        s3 = ML.post(y3, s2, cf2)
        return h.contiguous(), cf.contiguous(), s2.contiguous(), h2.contiguous(), cf2.contiguous(), s3.contiguous()
    h, cf = ML.pre_norm(streams, w_a, nw_a, MHC_NORM_EPS, variant=variant)
    s2, h2, cf2 = ML.post_pre_norm(y, streams, cf, w_b, nw_b, MHC_NORM_EPS, variant=variant)
    s3 = ML.post(y3, s2, cf2, variant=variant)
    return h.contiguous(), cf.contiguous(), s2.contiguous(), h2.contiguous(), cf2.contiguous(), s3.contiguous()


def l64_mhc_cases(hcd, log, compile_fn=None, w_cpu=None, dev=None, rank: int = 0, gather: bool | None = None,
                  rows: tuple | None = None) -> list[Case]:
    """C1 plan 1 mHC sub-step, l64_mhc (N 1 / 2 / 4, attn -> ffn and ffn -> attn): the latency decode's mHC kernels
    (`l64.MHC`'s `mhc_l64_nki` variant; "l64" when the decode runs the parent's fused20, which the mhc_norm_vs_torch
    cases cover) checked exactly as mhc_norm_vs_torch checks the engine's (`mhc_norm_check` against the round-4
    kernels on the production's intermediate inputs and the fp32 reference; inf on any exact check), on layer
    LAYER's mHC weights (`hcd`: the device weight set; `w_cpu`: its CPU copy, else from the checkpoint).
    C1 plan 3 (gather, default `l64.gather_on()`): the production gather kernels in the decode's mode
    (`l64.GATHER_MODE`, "ar") at the rows the decode runs them (rows default (1,): R 1 only), a 64-rank collective:
    every rank of the launch must run the same cases in the same order. Other variants: rows default L64_MHC_ROWS.
    j25: the "sbuf" mode's gather is rejected by the runtime ("Failed to schedule neff execution", "Two-dimensional
    input is only supported by mesh algorithm"); the "ar" arm passed on 64 ranks (N 1 / 2 / 4, max 3.4e-3).
    C1 plan 7: the gather kernels are built with `mhc_l64_nki.VEC` (GLM_L64_MHC_VEC), so this arm runs the post-AR
    chain variant the decode runs."""
    import functools

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import mhc, mhc_l64_nki as ML

    variant = L.MHC if L.MHC != "fused20" else "l64"  # (bench: the kernels whatever the decode runs)
    if gather is None:
        gather = L.gather_on()
    if rows is None:
        rows = (1,) if gather else L64_MHC_ROWS
    if L.MHC_SPLIT:  # C1 plan 2: the split kernels
        variant = "split"
        ML.split_kernels()
    if gather:  # C1 plan 3: the gather kernels (64-rank collective; `rank` picks the contributing rank)
        variant = "gather"
        ML.split_kernels()
        for n in (32, 64):
            ML.gather_kernels(n, L.GATHER_MODE, spread=False)
            if ML.SPREAD:  # plan 4 (c1-mtp): the N > 1 cases run the spread-Sinkhorn kernels
                ML.gather_kernels(n, L.GATHER_MODE, spread=True)
    ML.kernels("l64" if variant in ("split", "gather") else variant)  # outside any traced region
    compile_fn = compile_fn or rt.compile
    if w_cpu is None:
        from glmflash.reference.config import TextConfig
        from glmflash.reference.weights import Checkpoint

        w_cpu = mhc.shard_hc(Checkpoint(TextConfig.from_model_dir().model_dir), LAYER)
    if dev is None:
        dev = hcd["in_norm"].device
    fns = {}

    def case(N: int, which: str):
        def fn():
            a, b = ("attn", "ffn") if which == "attn" else ("ffn", "attn")
            na, nb = ("in_norm", "post_norm") if which == "attn" else ("post_norm", "in_norm")
            streams, y = mhc_case_inputs(N, seed=21000 + 31 * N + (which == "ffn"))
            _, y3 = mhc_case_inputs(N, seed=23000 + 31 * N + (which == "ffn"))
            n_b = 32 if which == "attn" else 64  # gather: the attention site sums ranks 0..31 (TP32), the FFN 0..63
            if (N, n_b) not in fns:
                kw = dict(n_b=n_b, mode=L.GATHER_MODE) if variant == "gather" else {}
                fns[(N, n_b)] = (compile_fn(functools.partial(_l64_mhc_region, variant=variant, **kw)),
                                 compile_fn(_mhc_norm_torch_region))
            prod, ref = fns[(N, n_b)]
            sd, yd, y3d = streams.to(dev), y.to(dev), y3.to(dev)
            if variant == "gather":
                import torch

                own = torch.tensor([1.0 if rank % n_b == 0 else 0.0, 1.0 if rank == 0 else 0.0]).to(dev)
                o = prod(sd, yd, y3d, hcd[a], hcd[na], hcd[b], hcd[nb], own=own)
            else:
                o = prod(sd, yd, y3d, hcd[a], hcd[na], hcd[b], hcd[nb])
            o_t = ref(sd, yd, y3d, o[1], o[2], o[4], hcd[a], hcd[na], hcd[b], hcd[nb])
            rsf = variant == "gather" and ML.RSF != "0" and (N == 1 or ML.NX)  # C1 plan 8: the rs-folded projection
            #   (N 1; plan 5 of c1-mtp: N > 1 with NX)
            val, d = mhc_norm_check(streams, y, y3, w_cpu[a], w_cpu[na], w_cpu[b], w_cpu[nb], [t.cpu() for t in o],
                                    [t.cpu() for t in o_t], coef2_fp32=rsf)
            tag = f"{variant} vec {ML.VEC}" if variant == "gather" and ML.VEC != "0" else variant  # C1 plan 7
            if variant == "gather" and ML.RSF != "0":
                tag += f" rsf {ML.RSF}"
            if variant == "gather" and ML.RSF == "1" and ML.NORM != "0":
                tag += f" norm {ML.NORM}"  # C1 plan 9 (h2 from the Gram-form block norm at N 1: within MHC_NORM_H_LIMIT)
            if rsf:
                log(f"selftest l64_mhc[{tag}] N {N} {which}: coef2 vs fp32 {d['coef2_vs_fp32']:.2e} (round 4 "
                    f"{d['coef2_round4_vs_fp32']:.2e}), vs round 4 {d['coef2_vs_round4']:.2e}")
            log(f"selftest l64_mhc[{tag}] N {N} {which} ({a} -> {b}): coef vs round 4 {d['coef_vs_round4']:.2e}, "
                f"partitions equal {d['programs_equal']}, streams bitwise {d['streams_bitwise']}, h vs torch norm "
                f"{d['h_vs_torch']:.2e} / {d['h2_vs_torch']:.2e}, finite {d['finite']}; vs fp32 "
                + ", ".join(f"{k} {v:.2e}" for k, v in d["vs_fp32"].items()) + f": {val:.3e} (<= {TOL:g})")
            return val

        return fn

    return [Case(f"l64_mhc_n{N}_{which}", "l64_mhc", case(N, which)) for N in rows for which in ("attn", "ffn")]


def l64_mhc_spread_cases(hcd, log, N: int, compile_fn=None, w_cpu=None, dev=None, rank: int = 0) -> list[Case]:
    """Plan 5 of glm-8k1k-c1-mtp (l64_mhc_spread, the judge's request on plan 4): the gather boundary kernels at the
    verify's N rows (N = k + 1) with the spread Sinkhorn (`mhc_l64_nki.SPREAD`, what the verify runs) against the
    same kernels with the replicated Sinkhorn (`_sinkhorn20` on [128, N, 5, 5]) on the same inputs, attn -> ffn and
    ffn -> attn: inf unless all six outputs (h, coef, streams2, h2, coef2, streams3) are bitwise equal; else the
    spread outputs' `mhc_norm_check` value (<= TOL passes). A 64-rank collective like the gather arm of
    `l64_mhc_cases`: every rank runs these cases in the same order."""
    import functools

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.engine import l64 as L
    from glmflash.neuron.ops import mhc, mhc_l64_nki as ML

    ML.split_kernels()
    for n in (32, 64):
        for sp in (False, True):
            ML.gather_kernels(n, L.GATHER_MODE, spread=sp)
    compile_fn = compile_fn or rt.compile
    if w_cpu is None:
        from glmflash.reference.config import TextConfig
        from glmflash.reference.weights import Checkpoint

        w_cpu = mhc.shard_hc(Checkpoint(TextConfig.from_model_dir().model_dir), LAYER)
    if dev is None:
        dev = hcd["in_norm"].device
    fns = {}

    def case(which: str):
        def fn():
            import torch

            a, b = ("attn", "ffn") if which == "attn" else ("ffn", "attn")
            na, nb = ("in_norm", "post_norm") if which == "attn" else ("post_norm", "in_norm")
            streams, y = mhc_case_inputs(N, seed=27000 + 31 * N + (which == "ffn"))
            _, y3 = mhc_case_inputs(N, seed=29000 + 31 * N + (which == "ffn"))
            n_b = 32 if which == "attn" else 64
            if n_b not in fns:
                kw = dict(variant="gather", n_b=n_b, mode=L.GATHER_MODE)
                fns[n_b] = (compile_fn(functools.partial(_l64_mhc_region, spread=True, **kw)),
                            compile_fn(functools.partial(_l64_mhc_region, spread=False, **kw)),
                            compile_fn(_mhc_norm_torch_region))
            f_sp, f_rep, ref = fns[n_b]
            sd, yd, y3d = streams.to(dev), y.to(dev), y3.to(dev)
            own = torch.tensor([1.0 if rank % n_b == 0 else 0.0, 1.0 if rank == 0 else 0.0]).to(dev)
            args = (sd, yd, y3d, hcd[a], hcd[na], hcd[b], hcd[nb])
            o_d = f_sp(*args, own=own)
            o_sp = [t.cpu() for t in o_d]
            o_rep = [t.cpu() for t in f_rep(*args, own=own)]
            names = ("h", "coef", "streams2", "h2", "coef2", "streams3")
            diff = [nm for nm, p, q in zip(names, o_sp, o_rep) if not bits_equal(p, q)]
            o_t = ref(sd, yd, y3d, o_d[1], o_d[2], o_d[4], hcd[a], hcd[na], hcd[b], hcd[nb])
            val, d = mhc_norm_check(streams, y, y3, w_cpu[a], w_cpu[na], w_cpu[b], w_cpu[nb], o_sp,
                                    [t.cpu() for t in o_t], coef2_fp32=ML.RSF != "0" and ML.NX)  # (NX: plan 8's check)
            log(f"selftest l64_mhc_spread N {N} {which} ({a} -> {b}): outputs differing bitwise spread vs replicated "
                f"Sinkhorn {diff}; spread vs round 4 / fp32: {val:.3e} (<= {TOL:g})")
            return float("inf") if diff else val

        return fn

    return [Case(f"l64_mhc_spread_n{N}_{which}", "l64_mhc", case(which)) for which in ("attn", "ffn")]


L64_MOE_LAT_SEEDS = (11, 12, 13)


def l64_moe_lat_cases(w, dev, mode: str, norm_w, log, rt_compile=None) -> list[Case]:
    """C1 plan 10 (l64_moe, with GLM_L64_MOE_LAT on): the latency variant `mode` of the fused R-1 router + slice kernel
    against today's kernel (`moe_route_slice64_tkg`) on this rank's layer-3 slice table, 3 seeds + the zero row
    (logits 0: the selection by the bias alone): the raw output parts bitwise equal (0), else inf."""
    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import moe_slice as MS

    MS.route_lat_kernel(mode)  # built outside the trace
    comp = rt_compile or rt.compile
    f_new = comp(lambda x, g, b, t: MS.route_parts(x, g, b, t, mode))
    f_old = comp(lambda x, g, b, t: MS.route_parts(x, g, b, t, "0"))

    def case(seed):
        def fn():
            x = _normed_rows(1, 4096, seed, norm_w) if seed is not None else torch_zeros_row()
            xd = x.to(dev)
            a = f_new(xd, w["gkp"], w["bias"], w["tab"]).cpu()
            b = f_old(xd, w["gkp"], w["bias"], w["tab"]).cpu()
            eq = bits_equal(a, b)
            log(f"l64_moe lat {mode} seed {seed}: parts bitwise today's {eq}")
            return 0.0 if eq else float("inf")
        return fn

    return [Case(f"l64_moe_lat_{s if s is not None else 'zero'}", "l64_moe", case(s))
            for s in L64_MOE_LAT_SEEDS + (None,)]


L64_MOE_ROWS_CASES = ((2, 31), (4, 32), (4, 33), (4, None))  # (rows, seed; None: zero rows + one random row)


def l64_moe_rows_cases(w, dev, norm_w, log, rt_compile=None) -> list[Case]:
    """Plan 4 of glm-8k1k-c1-mtp (l64_moe, with GLM_L64_MOE_ROWS on in an MTP engine): the fused router + slice kernel
    for R rows (`moe_slice.route_rows_parts`) against the 1-row fused kernel the R1 step runs (`route_parts`, the
    MOE_LAT variant) on each row alone, on this rank's layer-3 slice table: every row's raw output parts bitwise equal
    (0), else inf."""
    import torch

    from glmflash.neuron import runtime as rt
    from glmflash.neuron.ops import moe_slice as MS

    comp = rt_compile or rt.compile
    f_rows = comp(lambda x, g, b, t: MS.route_rows_parts(x, g, b, t))
    f_one = comp(lambda x, g, b, t: MS.route_parts(x, g, b, t))

    def case(R, seed):
        def fn():
            if seed is None:
                x = torch.cat([torch.zeros(R - 1, 4096, dtype=torch.bfloat16), _normed_rows(1, 4096, 34, norm_w)])
            else:
                x = _normed_rows(R, 4096, seed, norm_w)
            a = f_rows(x.to(dev), w["gkp"], w["bias"], w["tab"]).cpu().view(2, 128, 32, R)
            bad = [r for r in range(R)
                   if not bits_equal(a[..., r].contiguous(),
                                     f_one(x[r:r + 1].to(dev), w["gkp"], w["bias"], w["tab"]).cpu())]
            log(f"l64_moe rows R {R} seed {seed}: rows differing bitwise from the 1-row kernel {bad}")
            return 0.0 if not bad else float("inf")
        return fn

    return [Case(f"l64_moe_rows_r{R}_{s if s is not None else 'zero'}", "l64_moe", case(R, s))
            for R, s in L64_MOE_ROWS_CASES if MS.rows_ok(R)]


def torch_zeros_row():
    import torch

    return torch.zeros(1, 4096, dtype=torch.bfloat16)


def l64_mhc_cases_standalone(w_cpu, hcd, dev, log, rank: int = 0, rows: tuple | None = None) -> dict:
    """The l64_mhc cases run directly (bench / command job; the gather arm on every rank of the launch, in step):
    {case name: value}."""
    return {c.name: c.fn() for c in l64_mhc_cases(hcd, log, w_cpu=w_cpu, dev=dev, rank=rank, rows=rows)}


def run_engine(eng, rank: int, world: int, log, progress=None, stub: bool = False) -> list[dict]:
    """The rank's startup self-test (exits the process with the case's code on any failure)."""
    if stub:
        cases = stub_cases()
    else:
        try:
            cases = device_cases(eng, rank, world, log)
            if getattr(eng, "l64", None) is not None:
                cases += l64_cases(eng, log)
        except BaseException as exc:  # noqa: BLE001
            log(f"SELFTEST FAIL setup error {type(exc).__name__}: {str(exc)[:500]}")
            _exit(SETUP_CODE, log, True)
    t0 = time.time()
    out = run(cases, log, progress)
    log(f"SELFTEST all {len(out)} cases passed in {time.time() - t0:.0f} s")
    return out


# ---------------------------------------------------------------------------------------------- determinism (round 13)


def det_chunk(T: int) -> list[int]:
    """The determinism test's fixed synthetic prefill chunk: T token ids (a stride-7919 walk over [1000, 151000))."""
    return [1000 + (7919 * i + 104729) % 150000 for i in range(T)]


def det_token(g: int, slot: int) -> int:
    """The decode token of (DP group g, slot): distinct over every (group, slot) of the test (7919 is prime to
    150000)."""
    return 1000 + (7919 * (64 * g + slot) + 1299709) % 150000


def det_step_outputs(eng, h):
    """A launched step's outputs: (this rank's final residual streams of its rows, read back to the CPU from
    `StepHandle.streams` (a sync), the step's ids from `collect`)."""
    if getattr(h, "streams", None) is None:
        raise RuntimeError("the step handle carries no final streams (StepHandle.streams)")
    streams = h.streams.detach().cpu()
    return streams, eng.collect(h)


def valid_local_rows(rank: int, tp: int, B: int, m: int) -> int:
    """i15 plan 4: how many of this rank's B / tp local decode rows (rows [t * B / tp, (t + 1) * B / tp) of its group,
    t = rank % tp) are among the group's m valid rows; the rest are padding rows, which read and write the scratch slot
    0 (their streams depend on whatever earlier steps left there and are never used)."""
    n = B // tp
    return max(0, min(n, m - (rank % tp) * n))


def det_same(a, b) -> bool:
    """Two step outputs are equal: the streams bit for bit and the ids."""
    return bits_equal(a[0], b[0]) and a[1] == b[1]


def determinism_cases(eng, ecfg, rank: int, log, gather, admit=None, fb=None) -> list[tuple]:
    """The three determinism cases as (test, fn) in run order; fn() -> (local failure 0 / 1, detail dict). Every rank
    of the replica runs the same launches in the same order (they carry the engine's collectives). gather(value) ->
    every rank's value over the replica (the worker's gloo all_gather); admit(g, slot, prompt): the CPU stub's prompt
    registration (None on device). Plan 4: with fb (the pipelined decode launch fb(batches, prev, src_rows)), a fourth
    case `determinism_pipeline`: PIPE_DET_STEPS decode steps from identical prefilled states, synchronous (each step's
    ids fed back through the host) and pipelined (step n+1 launched before step n is collected, its tokens gathered on
    device), rows 1..8 then 1..7 (the last row's request ends after step 2, as a finished row leaves the batch); every
    step's streams and ids must be bitwise equal between the two runs."""
    import hashlib

    import torch

    from .scheduler import DecodeRow, PrefillChunk

    T = ecfg.prefill_buckets[-1]  # the served prefill chunk (4096): its warmed (T, T) prefill shape
    dp, tp = ecfg.dp, ecfg.tp
    l64 = getattr(eng, "l64", None) is not None  # C1 plan 1: decode on the 64-rank latency layout
    if l64:
        return determinism_cases_l64(eng, ecfg, rank, log, gather, fb=fb)
    if ecfg.slots - 1 < DET_SLOTS:
        raise ValueError(f"the determinism test needs {DET_SLOTS} request slots per group, the engine has "
                         f"{ecfg.slots - 1}")
    chunk = det_chunk(T)
    ref = {}  # the prefill reference output (the first prefill of the test)
    clean = set()  # slots holding exactly the chunk's prefill state

    def prefill(slots) -> int:
        """One prefill step per slot (the chunk at start 0 into that slot of every group); -> outputs differing from
        the reference."""
        diff = 0
        for s in slots:
            if admit is not None:
                for g in range(dp):
                    admit(g, s, chunk + [det_token(g, s)])
            h = eng.prefill_launch([PrefillChunk(s, 0, chunk) for _ in range(dp)])
            want = ("prefill",) + ecfg.prefill_shape([(0, T)])
            if tuple(h.shape) != want:
                raise RuntimeError(f"determinism prefill launched {h.shape}, expected {want}")
            out = det_step_outputs(eng, h)
            if "prefill" not in ref:
                ref["prefill"] = out
            elif not det_same(out, ref["prefill"]):
                diff += 1
            clean.add(s)
        return diff

    def decode(B: int):
        rows = [[DecodeRow(s, T, det_token(g, s)) for s in range(1, B + 1)] for g in range(dp)]
        h = eng.decode_launch(rows)
        want = ("decode",) + ecfg.decode_shape(B, T)
        if tuple(h.shape) != want:
            raise RuntimeError(f"determinism decode launched {h.shape}, expected {want}")
        clean.difference_update(range(1, B + 1))
        return det_step_outputs(eng, h)

    def case_prefill():
        diff = prefill(range(1, DET_SLOTS + 1))
        streams, ids = ref["prefill"]
        # informational (no verdict): the same chunk ran in every DP group; do the groups' outputs agree bit for bit?
        digest = hashlib.sha256(streams.contiguous().view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
        rows = gather((rank // tp, rank % tp, digest))
        by_t = {}
        for g, t, d in rows:
            by_t.setdefault(t, set()).add(d)
        agree = sum(1 for v in by_t.values() if len(v) == 1)
        detail = dict(steps=DET_SLOTS, differing=diff, streams=f"{tuple(streams.shape)} {streams.dtype}", ids=ids,
                      groups_agree=f"{agree} of {len(by_t)} row slices" if len(rows) > 1 else "n/a")
        return int(diff > 0), detail

    E = None  # plan 7: the device engine module (its DECODE_BLOCKS flag); None for the CPU stub engine
    if type(eng).__name__ == "Engine" and type(eng).__module__ == "glmflash.neuron.engine.engine":
        from glmflash.neuron.engine import engine as E

    def case_decode(B: int):
        def fn():
            restore = prefill([s for s in range(1, B + 1) if s not in clean])  # identical non-zero states
            a = decode(B)
            restore += prefill(range(1, B + 1))  # the same states again: re-prefill the slots
            b = decode(B)
            same = det_same(a, b)
            detail = dict(rows=B, pos=T, streams_equal=bits_equal(a[0], b[0]), ids_equal=a[1] == b[1],
                          restored_differing=restore, streams=f"{tuple(a[0].shape)} {a[0].dtype}")
            if E is not None and E.DECODE_BLOCKS:
                # plan 7: the decode block regions against the per-layer decode regions (DECODE_BLOCKS False: the
                # parent revision's decode) from the same states: bitwise equal (per-layer regions of one shape per B)
                restore += prefill(range(1, B + 1))
                E.DECODE_BLOCKS = False
                try:
                    c = decode(B)
                finally:
                    E.DECODE_BLOCKS = True
                vs_layers = det_same(a, c)
                same = same and vs_layers
                detail.update(blocks_vs_layers_equal=vs_layers)
            return int(not same or restore > 0), detail

        return fn

    def case_pipeline():
        B, n = PIPE_DET_ROWS, PIPE_DET_STEPS

        def rows_of(k, toks):  # step k: rows 1..B for the first two steps, then 1..B-1; position T + k
            m = B if k < 2 else B - 1
            return [[DecodeRow(s, T + k, toks[g][s - 1] if toks else -1) for s in range(1, m + 1)] for g in range(dp)]

        restore = prefill([s for s in range(1, B + 1) if s not in clean])  # identical non-zero states
        sync, toks = [], [[det_token(g, s) for s in range(1, B + 1)] for g in range(dp)]
        for k in range(n):
            h = eng.decode_launch(rows_of(k, toks))
            out = det_step_outputs(eng, h)
            sync.append(out)
            toks = [list(ids) + [0] * (B - len(ids)) for ids in out[1]]
        restore += prefill(range(1, B + 1))  # the same states again
        clean.difference_update(range(1, B + 1))
        pipe = []
        h = eng.decode_launch(rows_of(0, [[det_token(g, s) for s in range(1, B + 1)] for g in range(dp)]))
        for k in range(n):
            h2 = None
            if k + 1 < n:
                nxt = rows_of(k + 1, None)
                h2 = fb(nxt, h, [list(range(len(r))) for r in nxt])
                want = ("decode",) + ecfg.decode_shape(len(nxt[0]), T + k + 1)
                if tuple(h2.shape) != want:
                    raise RuntimeError(f"determinism pipelined decode launched {h2.shape}, expected {want}")
            pipe.append(det_step_outputs(eng, h))  # read while step k+1 is in flight
            h = h2
        # compare this rank's VALID rows only: a padding row (steps 2-3, row B) reads the scratch slot 0, which the
        # synchronous run's own padding rows wrote in between (j15: only tp rank 7's pad-row streams differed)
        same = []
        for k, (a, b) in enumerate(zip(sync, pipe)):
            v = valid_local_rows(rank, tp, B, B if k < 2 else B - 1)
            same.append(bits_equal(a[0][:v], b[0][:v]) and a[1] == b[1])
        detail = dict(rows=B, steps=n, pos=T, steps_equal=same, ids=[x[1] for x in pipe],
                      restored_differing=restore)
        return int(not all(same) or restore > 0), detail

    # plan 27: only the decode buckets the profile serves (a C<N> profile without bucket 16 skips _decode_b16)
    cases = [("determinism_prefill", case_prefill)] + [(t, case_decode(B)) for t, B in DET_DECODE_ROWS.items()
                                                        if B in ecfg.decode_buckets]
    if fb is not None:
        cases.append(("determinism_pipeline", case_pipeline))
    return cases


def determinism_cases_l64(eng, ecfg, rank: int, log, gather, fb=None) -> list[tuple]:
    """C1 plan 1 (decode_layout "l64"): the determinism cases of the latency-decode profile, every rank of the launch
    running the same launches.
      determinism_prefill   the served chunk into slots 1..slots-1 of every group of both prefill halves (plan 1
                            prefill split: each half its own groups' chunks, ids gathered over the launch): bitwise equal
                            outputs (streams, ids) every time
      determinism_decode_b8 the latency decode: L64_DET_STEPS steps of one row from group 0's slot 1 (the handoff of
                            the prefilled state, then decode), twice from the same handed-off state: streams and ids
                            bitwise equal; informational: the ids agree on every rank (gather)
      determinism_pipeline  (with fb) the same steps synchronous vs pipelined (each step launched before the previous
                            one is collected, its token gathered on device): bitwise equal
      l64_ar                (C4 plan 2: R > 1 and l64.SUM "ar*") the all_reduce cross-rank sum `l64._rsum` on
                            random fp32 partials [R', 4096] (one case per R' in 2, 4 and R and n = 64 / the TP32-masked
                            32): every row bitwise equal to the same row at row 0 with random mates, the call
                            deterministic, the result's digest equal on every rank (gather), and within L64_AR_REL of
                            the float64 sum of every rank's partial (rebuilt on the CPU from the rank seeds)
      l64_rows              (C2 / C4 plan 1: ecfg.l64_rows R > 1) row isolation of the multi-row decode: R rows (row i
                            = scheduler group i's slot 1, i.e. alternating prefill halves, every slot prefilled with the same chunk, distinct first tokens)
                            L64_DET_STEPS synchronous steps together, then each row alone (it then runs at row 0 with
                            padding mates): every row's streams and ids bitwise equal to its rows in the joint run;
                            and the joint run pipelined (with fb): bitwise equal
    Only the real rows' decode streams are compared (padding rows read and write the scratch slot 0)."""
    import hashlib

    import torch

    from .scheduler import DecodeRow, PrefillChunk

    T = ecfg.prefill_buckets[-1]
    dp = ecfg.dp
    pg = getattr(ecfg, "pgroups", dp)  # plan 1 prefill split: the scheduler's groups (dp per prefill half)
    n = ecfg.slots - 1
    chunk = det_chunk(T)
    ref = {}
    R = getattr(ecfg, "l64_rows", 1)

    def outs(h, n: int = 1):
        streams, ids = det_step_outputs(eng, h)
        return streams[:n], ids

    def prefill(slots) -> int:
        diff = 0
        for s in slots:
            h = eng.prefill_launch([PrefillChunk(s, 0, chunk) for _ in range(pg)])
            want = ("prefill",) + ecfg.prefill_shape([(0, T)])
            if tuple(h.shape) != want:
                raise RuntimeError(f"determinism prefill launched {h.shape}, expected {want}")
            out = det_step_outputs(eng, h)
            if "prefill" not in ref:
                ref["prefill"] = out
            elif not det_same(out, ref["prefill"]):
                diff += 1
        return diff

    def case_prefill():
        diff = prefill([1 + i % n for i in range(max(n, 2))])  # at least two runs
        streams, ids = ref["prefill"]
        return int(diff > 0), dict(steps=n, differing=diff, streams=f"{tuple(streams.shape)} {streams.dtype}", ids=ids)

    def rows(k, tok):
        return [[DecodeRow(1, T + k, tok)]] + [[] for _ in range(pg - 1)]

    def run_sync():
        eng._l64_dirty.add((0, 1))  # (re)take the prefilled state of group 0's slot 1
        if getattr(eng, "spec", None) is not None:  # plan 13: synthetic acceptance decides from the run's totals
            eng.spec.reset_accounting()
        out, tok, k = [], det_token(0, 1), 0
        for _ in range(L64_DET_STEPS):
            h = eng.decode_launch(rows(k, tok))
            o = outs(h)
            out.append(o)
            tok = o[1][0][0]
            k += 1
            if isinstance(tok, list):  # plan 13 (GLM_MTP=1): one speculative iteration's committed ids
                tok, k = tok[-1], k - 1 + len(tok)
        return out

    def case_decode():
        a = run_sync()
        b = run_sync()
        same = all(det_same(x, y) for x, y in zip(a, b))
        ids = [x[1][0][0] for x in a]
        digest = hashlib.sha256(str(ids).encode()).hexdigest()[:16]
        ranks = gather(digest)
        return int(not same), dict(steps=L64_DET_STEPS, pos=T, ids=ids, ranks_agree=len(set(ranks)) == 1,
                                   streams=f"{tuple(a[0][0].shape)} {a[0][0].dtype}")

    def case_pipeline():
        a = run_sync()
        eng._l64_dirty.add((0, 1))
        h = eng.decode_launch(rows(0, det_token(0, 1)))
        pipe = []
        for k in range(L64_DET_STEPS):
            h2 = fb(rows(k + 1, -1), h, [[0]] + [[] for _ in range(pg - 1)]) if k + 1 < L64_DET_STEPS else None
            pipe.append(outs(h))
            h = h2
        same = [det_same(x, y) for x, y in zip(a, pipe)]
        return int(not all(same)), dict(steps=L64_DET_STEPS, steps_equal=same, ids=[x[1][0][0] for x in pipe])

    prefill_done = {}

    def ensure(fn):
        def call():
            if not prefill_done:  # the decode cases need slot 1 prefilled
                prefill([1])
                prefill_done[1] = True
            return fn()
        return call

    # ---- C2 / C4 plan 1: row isolation of the R-row decode
    places = [(i % pg, 1 + i // pg) for i in range(R)]  # row i -> (scheduler group, slot): both prefill halves

    def rows_batch(which, k, toks):
        b = [[] for _ in range(pg)]
        for i in which:
            g, s = places[i]
            b[g].append(DecodeRow(s, T + k, toks[i]))
        return b

    def flat_rows(which, st, ids):
        order = sorted(which, key=lambda i: places[i])  # the launch's flattened row order (group order)
        flat = [t for grp in ids for t in grp]
        return {i: (st[j:j + 1], flat[j]) for j, i in enumerate(order)}

    def run_rows(which, pipelined: bool = False):
        """Rows `which` together for L64_DET_STEPS steps -> per step {row: (streams [1, hc, D], id)}."""
        for i in which:
            eng._l64_dirty.add(places[i])  # (re)take the prefilled state
        toks = {i: det_token(*places[i]) for i in which}
        res = []
        if not pipelined:
            for k in range(L64_DET_STEPS):
                res.append(flat_rows(which, *outs(eng.decode_launch(rows_batch(which, k, toks)), len(which))))
                toks = {i: res[-1][i][1] for i in which}
            return res
        h = eng.decode_launch(rows_batch(which, 0, toks))
        src = [list(range(len(b))) for b in rows_batch(which, 0, toks)]
        for k in range(L64_DET_STEPS):
            h2 = fb(rows_batch(which, k + 1, {i: -1 for i in which}), h, src) if k + 1 < L64_DET_STEPS else None
            res.append(flat_rows(which, *outs(h, len(which))))
            h = h2
        return res

    def same_rows(a, b, which) -> bool:
        return all(bits_equal(x[i][0], y[i][0]) and x[i][1] == y[i][1] for x, y in zip(a, b) for i in which)

    def case_rows():
        allr = list(range(R))
        joint = run_rows(allr)
        alone = {i: same_rows(joint, run_rows([i]), [i]) for i in allr}
        piped = same_rows(joint, run_rows(allr, pipelined=True), allr) if fb is not None else None
        ok = all(alone.values()) and piped is not False
        ids = [[st[i][1] for i in allr] for st in joint]
        d = dict(rows=R, steps=L64_DET_STEPS, alone_equal=alone, pipelined_equal=piped, ids=ids)
        if os.environ.get(L64_ROWS_INFO_ENV) == "1":  # probe jobs only: report, never fail
            return 0, dict(d, info_only=True, would_fail=not ok)
        return int(not ok), d

    def ensure_rows(fn):
        def call():
            if not prefill_done.get("rows"):  # every place's slot prefilled with the same chunk (all groups)
                prefill(sorted({s for _, s in places}))
                prefill_done["rows"] = True
            return fn()
        return call

    def case_ar(Rp: int, n: int):
        """One (R', n) case: compiles one small all_reduce region (within the case's watchdog)."""
        def fn():
            from glmflash.neuron import runtime as rt
            from glmflash.neuron.engine import l64 as L64M

            L = eng.l64
            f = rt.compile(lambda p, m: L64M._rsum(p, n, m))

            def part(r: int, k: int):  # rank r's k-th random partial (every rank can rebuild every rank's)
                g = torch.Generator().manual_seed(81000 + 1000 * Rp + 100 * k + r + (0 if n == L64M.WORLD else 50000))
                return torch.randn(Rp, L64M.D, generator=g)

            P, Mt = part(L.rank, 0), part(L.rank, 1)
            joint = f(P.to(L.dev), L.tpm).cpu()
            again = f(P.to(L.dev), L.tpm).cpu()
            rows_ok = []
            for j in range(Rp):
                x = Mt.clone()
                x[0] = P[j]
                rows_ok.append(bits_equal(f(x.to(L.dev), L.tpm).cpu()[0], joint[j]))
            ref = sum(part(r, 0).double() for r in range(n))  # ranks n.. contribute 0 (TP32 mask)
            rel = float((joint.double() - ref).abs().max() / ref.abs().max())
            det = bits_equal(joint, again)
            ranks = gather(hashlib.sha256(joint.numpy().tobytes()).hexdigest()[:16])
            agree = len(set(ranks)) == 1
            bad = not (all(rows_ok) and det and agree and rel <= L64_AR_REL)
            return int(bad), dict(sum=L64M.SUM, rows=Rp, n=n, rows_equal_at_row0_with_mates=rows_ok, deterministic=det,
                                  ranks_agree=agree, rel_vs_fp64=f"{rel:.2e}")
        return fn

    def case_vg(Rp: int, n: int):
        """Plan 2 of glm-8k1k-c1-mtp (an MTP engine's verify sums, `l64._gather` at R > 1): the gather kernels'
        in-kernel all_reduce on the column-block-major buffer (`mhc_l64_nki.gsum`, mode GATHER_MODE, groups of n
        contiguous ranks; rank r's partial is rank r % n's, as the TP32 attention sites' halves): every row bitwise
        equal to the same row at row 0 with random mates, deterministic, rank-equal, within L64_AR_REL of float64."""
        def fn():
            from glmflash.neuron import runtime as rt
            from glmflash.neuron.engine import l64 as L64M
            from glmflash.neuron.ops import mhc_l64_nki as ML

            L = eng.l64
            f = rt.compile(lambda p: ML.gsum(p, n, mode=L64M.GATHER_MODE))

            def part(r: int, k: int):
                g = torch.Generator().manual_seed(87000 + 1000 * Rp + 100 * k + (r % n) + (0 if n == L64M.WORLD else 50000))
                return torch.randn(Rp, L64M.D, generator=g)

            P, Mt = part(L.rank, 0), part(L.rank, 1)
            joint = f(P.to(L.dev)).cpu()
            again = f(P.to(L.dev)).cpu()
            rows_ok = []
            for j in range(Rp):
                x = Mt.clone()
                x[0] = P[j]
                rows_ok.append(bits_equal(f(x.to(L.dev)).cpu()[0], joint[j]))
            ref = sum(part(r, 0).double() for r in range(n))
            rel = float((joint.double() - ref).abs().max() / ref.abs().max())
            det = bits_equal(joint, again)
            ranks = gather(hashlib.sha256(joint.numpy().tobytes()).hexdigest()[:16])
            agree = len(set(ranks)) == 1
            bad = not (all(rows_ok) and det and agree and rel <= L64_AR_REL)
            return int(bad), dict(sum="in-kernel " + L64M.GATHER_MODE, bq=ML.AR_BQ, rows=Rp, n=n,
                                  rows_equal_at_row0_with_mates=rows_ok, deterministic=det, ranks_agree=agree,
                                  rel_vs_fp64=f"{rel:.2e}")
        return fn

    cases = [("determinism_prefill", case_prefill), ("determinism_decode_b8", ensure(case_decode))]
    if fb is not None:
        cases.append(("determinism_pipeline", ensure(case_pipeline)))
    from glmflash.neuron.engine import l64 as _l64m

    if R > 1 and _l64m.SUM != "ag":
        cases += [("l64_ar", case_ar(Rp, n)) for Rp in sorted({2, 4, R}) for n in (_l64m.WORLD, _l64m.TP)]
    if R == 1 and getattr(getattr(eng, "l64", None), "mtp", False) and _l64m._W.get("vg") and _l64m.gather_on():
        Rv = _l64m.MTP_K + 1  # plan 2 of glm-8k1k-c1-mtp: the verify's in-kernel sums
        cases += [("l64_ar", case_vg(Rv, n)) for n in (_l64m.WORLD, _l64m.TP)]
    if R > 1:
        if R > dp * n:
            raise ValueError(f"l64_rows {R} needs {R} request slots, the engine has {dp} x {n}")
        cases.append(("l64_rows", ensure(ensure_rows(case_rows))))
    from . import settings as _S

    if _S.prefill_xhalf(ecfg):  # plan 6 (c1-mtp): the cross-half wavefront prefill vs the sequential one
        cases.append(("xhalf_prefill", lambda: xhalf_check(eng, ecfg, gather, log)))
    return cases


XHALF_TIMEOUT_S = 900.0  # plan 6: three prefills, two handoffs and the pools' read-back on every rank
XHALF_N = 2 * 4096 - 293  # plan 6: the self-test's prefilled tokens (two chunks, as an 8k1k prompt[:L-1])


def _digest(tensors) -> tuple[str, str]:
    """(value digest with -0.0 folded into +0.0, raw-bits digest) of CPU tensors."""
    import hashlib

    import torch

    hv, hr = hashlib.sha256(), hashlib.sha256()
    for t in tensors:
        t = t.detach().contiguous()
        hr.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        v = t.float() + 0.0 if t.is_floating_point() else t
        hv.update(v.numpy().tobytes())
    return hv.hexdigest()[:16], hr.hexdigest()[:16]


def xhalf_engine_state(eng, slot: int, n: int):
    """Plan 6: this rank's prefill-layout state of `slot` after an n-token prefill, read to the CPU one pool at a time
    (a generator): every KDA layer's conv taps and recurrent state, every DSA layer's latent / indexer key / compress
    gate rows [0, n) and pooled keys [0, n // 4), the MTP layer's caches over the same ranges and its hidden."""
    for L in eng.layers:
        if eng.cfg.is_dsa(L):
            for p, m in ((eng.lat[L], n), (eng.ik[L], n), (eng.ig[L], n), (eng.pk[L], n // 4)):
                yield p.cpu()[slot, :m]
        else:
            yield eng.conv[L].cpu()[slot]
            yield eng.ssm[L].cpu()[slot]
    mp = getattr(eng, "mtp_pre", None)
    if mp is not None:
        for p, m in zip(mp["pools"], (n, n, n, n // 4)):
            yield p.cpu()[slot, :m]
        yield mp["hb"].cpu()[slot]


def xhalf_l64_state(L64, slot: int, n: int):
    """Plan 6: this rank's latency-layout state of `slot` (after a handoff), as `xhalf_engine_state`."""
    for L in L64.layers:
        p = L64.pools[L]
        if L64.cfg.is_dsa(L):
            for t, m in zip(p, (n, n, n, n // 4)):
                yield t.cpu()[slot, :m]
        else:
            yield p[0].cpu()[slot]
            yield p[1].cpu()[slot]
    if getattr(L64, "pool_mtp", None) is not None:
        for t, m in zip(L64.pool_mtp, (n, n, n, n // 4)):
            yield t.cpu()[slot, :m]
        yield L64.mtp_h.cpu()[slot]


def xhalf_check(eng, ecfg, gather, log=None, n: int = XHALF_N, slots=(1, 2), timing: dict | None = None):
    """Plan 6 of glm-8k1k-c1-mtp, the startup case xhalf_prefill (also the device probe's A / B check): one n-token
    prefill (two chunks) of a synthetic prompt (A) sequentially on scheduler group 0 (half 0) at slots[0], two steps,
    and (B) as one cross-half wavefront step (chunk 2 on half 1's group 0) at slots[1]. Equal bitwise (values; -0.0
    folded): the first token after the prefill (A's second step on half 0 vs B's chunk-2 head on half 1), the
    prefill-layout state of DP group 0 (every layer's KDA state, DSA caches over [0, n), the MTP caches and hidden)
    of TP rank t of half 0 (A) and of half 1 (B), and the latency layout's state after the handoff of A (from half 0)
    and of B (from half 1) into latency slot 1, on every rank. Also both halves hold the same MoE expert placement
    and attention shards (rank r and r + 32 equal digests). -> (local failure 0 / 1, detail)."""
    from collections import deque

    from glmflash.neuron import runtime as rt

    from .scheduler import xhalf_items

    sa, sb = slots
    W, half = eng.world, getattr(eng, "half", 0)
    ids = [1000 + (7919 * i + 15485863) % 150000 for i in range(n + 1)]
    t0 = time.perf_counter()
    a1, a2 = xhalf_items(ecfg, sa, n, ids, paired=False)
    eng.collect(eng.prefill_launch(a1))
    id_a = eng.collect(eng.prefill_launch(a2))[0]
    t1 = time.perf_counter()
    id_b = eng.collect(eng.prefill_launch(xhalf_items(ecfg, sb, n, ids)))[1]
    t2 = time.perf_counter()
    if timing is not None:
        timing.update(seq_ms=round((t1 - t0) * 1e3, 2), xhalf_ms=round((t2 - t1) * 1e3, 2))
    d_eng = _digest(xhalf_engine_state(eng, sa if half == 0 else sb, n)) if eng.group == 0 else ("-", "-")
    # the MoE expert placement of every layer (slot -> expert table) on this rank
    d_plc = _digest(eng.w[L]["ffn"]["slot_ids"].cpu() for L in eng.layers if "slot_ids" in eng.w[L]["ffn"])[1]
    # the handoff of each into latency slot 1 (every rank of the launch), then this rank's latency state
    L64 = eng.l64
    pools = {L: (eng.lat[L], eng.ik[L], eng.ig[L], eng.pk[L]) if eng.cfg.is_dsa(L) else (eng.conv[L], eng.ssm[L])
             for L in eng.layers}
    d_l64 = []
    for src_half, sl in ((0, sa), (1, sb)):
        pend: deque = deque()
        L64.handoff(pools, src_half * W, 0, sl, 1, pend)
        if getattr(eng, "mtp_pre", None) is not None:
            L64.handoff_mtp(eng.mtp_pre["pools"], eng.mtp_pre["hb"], src_half * W, 0, sl, 1, pend)
        while pend:
            rt.wait(pend.popleft())
        d_l64.append(_digest(xhalf_l64_state(L64, 1, n)))
    for v, sl in ((0, sa), (0, sb), (1, sb)):
        eng._l64_dirty.discard((v, sl))
        eng._l64_src.pop((v, sl), None)
    allv = gather((eng.group, eng.tp_rank, half, d_eng, d_plc))
    me = half * W + eng.rank
    peer = allv[(1 - half) * W + eng.rank]
    in_g0 = eng.group == 0
    eng_eq = (not in_g0) or peer[3][0] == d_eng[0]
    eng_raw = (not in_g0) or peer[3][1] == d_eng[1]
    plc_eq = peer[4] == d_plc
    l64_eq = d_l64[0][0] == d_l64[1][0]
    l64_raw = d_l64[0][1] == d_l64[1][1]
    ok = id_a == id_b and eng_eq and plc_eq and l64_eq
    detail = dict(n=n, first_token_seq=id_a, first_token_xhalf=id_b, engine_state_equal=eng_eq,
                  engine_state_raw_bits_equal=eng_raw, placement_equal=plc_eq, l64_state_equal=l64_eq,
                  l64_state_raw_bits_equal=l64_raw, rank=me, **(timing or {}))
    return int(not ok), detail


L64_DET_STEPS = 4
L64_AR_REL = 1e-5  # C4 plan 2: l64_ar's bound on max |all_reduce sum - float64 sum| / max |float64 sum| (fp32 sums
#   of 32 / 64 randn partials)
L64_ROWS_INFO_ENV = "GLM_L64_ROWS_INFO"  # "1": the l64_rows case logs its verdict and passes (device probe jobs only)


def run_determinism(eng, ecfg, rank: int, log, progress=None, *, combine, gather, admit=None, exit: bool = True,
                    timeout_s: float = DET_TIMEOUT_S, stub: bool = False, fb=None) -> list[dict]:
    """Round 13: the determinism test (module docstring), run by every rank of a replica after warm-up and before the
    cap probe. Each case runs its production steps, then the local verdicts are summed over the replica:
    combine(local 0 / 1) -> the number of ranks whose bits differ (the worker's gloo all_reduce; this module itself
    runs no collective); the case passes iff 0; `SELFTEST PASS|FAIL <case>` is logged on every rank, and on a failure
    every rank exits with the case's code (os._exit, or SelfTestExit when exit=False). An exception exits with the
    case's error code, its watchdog (timeout_s) with its timeout code; a failed combine / gather (a dead peer) raises
    ReplicaCommError to the caller instead. gather: see `determinism_cases`. stub=True honours the TEST-ONLY
    GLM_SELFTEST_INJECT=<case>:error|timeout (":fail" is the CPU stub engine's)."""
    inject = os.environ.get(INJECT_ENV, "") if stub else ""
    bad_test, _, bad_kind = inject.partition(":")

    def replica(fn):  # a failed replica collective is a ReplicaCommError, not a case error
        def call(*a):
            try:
                return fn(*a)
            except BaseException as exc:  # noqa: BLE001
                raise ReplicaCommError(f"replica collective failed: {type(exc).__name__}: {exc}") from exc
        return call

    combine, gather = replica(combine), replica(gather)
    cases = determinism_cases(eng, ecfg, rank, log, gather, admit=admit, fb=fb)
    out = []
    dog = _Watchdog(log, exit)
    t_all = time.monotonic()
    try:
        for test, fn in cases:
            dog.arm(test, max(timeout_s, XHALF_TIMEOUT_S) if test in XHALF_TESTS else timeout_s)
            t0 = time.monotonic()
            try:
                if test == bad_test and bad_kind == "error":
                    raise RuntimeError(f"{INJECT_ENV}={inject}: injected error")
                if test == bad_test and bad_kind == "timeout":
                    time.sleep(3600)
                local, detail = fn()
                n_fail = combine(int(local))
            except (SelfTestExit, ReplicaCommError):
                raise
            except BaseException as exc:  # noqa: BLE001 - an NRT fault surfaces as a RuntimeError here
                dog.cancel()
                log(f"SELFTEST FAIL {test} error {type(exc).__name__}: {str(exc)[:500]}")
                _exit(exit_code(test, "error"), log, exit)
            if dog.fired is not None:  # exit=False: the watchdog fired while the case ran
                _exit(dog.fired, log, exit)
            dog.cancel()
            secs = time.monotonic() - t0
            err = float(n_fail)
            ok = err <= tol_of(test)
            log(f"SELFTEST {'PASS' if ok else 'FAIL'} {test} {err:.3e} ({secs:.1f} s): {n_fail} rank(s) of the replica "
                f"differ; this rank: {'differs' if local else 'bitwise equal'} {detail}")
            rec = dict(name=test, test=test, rel_err=err, ok=ok, seconds=round(secs, 1), local_differs=bool(local))
            if progress is not None:
                progress(rec)
            if not ok:
                _exit(exit_code(test, "fail"), log, exit)
            out.append(rec)
    finally:
        dog.cancel()
    log(f"SELFTEST determinism: all {len(out)} cases passed in {time.monotonic() - t_all:.0f} s")
    return out
from glmflash.service.selftest_mhc_prefill import install as _install_mhc_prefill; _install_mhc_prefill(globals())  # plan 15

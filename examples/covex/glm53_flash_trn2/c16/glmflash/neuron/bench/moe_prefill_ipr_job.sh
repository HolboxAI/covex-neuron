#!/usr/bin/env bash
# i15 plan 6, kill-first device job (one NeuronCore): the two-tile peel + whole-phase FP8 ring prefill MoE kernel
# (`fp8_prefill_ipr`, 16-slot ring; `fp8_prefill_ipr12`, 12-slot fallback) against the served `fp8_prefill_ipq`.
#   1. background, device-free: the production regions (ffn_partial / selftest / layer_kda M 16384, layer_dsa M 16384
#      C 8192) compiled with ipr / ipr12 as the M > 8192 kernel (a copy of this tree with PREFILL_BY_M patched);
#   2. NTFF device profile of ipq and of ipr (2 calls each, M 16384 real routing, one fresh process and one profile
#      session each), then plain unprofiled runs on the same core (the benches below);
#   3. bench ipq / ipr / ipr12 (NRT device ms per call + bitwise check): M 16384 / 4096 real, then hot, then real again
#      in reverse impl order;
#   4. the startup self-test's four MoE prefill cases (M 4096 / 16384 x router / hot) on round 18's kernel, ipq, ipr,
#      ipr12 (bitwise round 18's).
# Private NEURON_LIBTORCH_CACHE_ROOT, every compile in a fresh temp dir, every step under `timeout`; outputs in
# $VIBESYS_ARTIFACTS_DIR. Usage (from the repository root): bash glmflash/neuron/bench/moe_prefill_ipr_job.sh
# Variants by environment (registry suffixes): P6_GATE (region gate, default "ipr ipr12"), P6_PROF (NTFF, default
# "ipq ipr"), P6_BENCH (bench, first = the bitwise reference, default "ipq ipr ipr12"), P6_ST (self-test kernels,
# default "ipq ipr ipr12").
set -u
R=$PWD
T=$(mktemp -d)
cd "$T" || exit 1
export NEURON_LIBTORCH_CACHE_ROOT=$(mktemp -d)/libtorch NEURON_RT_ROOT_COMM_ID=127.0.0.1:59660
export PYTHONPATH=$R${PYTHONPATH:+:$PYTHONPATH} TMPDIR=$T
O=${VIBESYS_ARTIFACTS_DIR:-$T/out}
mkdir -p "$O"
echo "cores=${NEURON_RT_VISIBLE_CORES:-} head=$(git -C "$R" rev-parse HEAD 2>/dev/null) tmp=$T"
B="python -m glmflash.neuron.bench.bench_moe_prefill_kernel"

# 1. region compile gate (background)
GP=""
GATE=${P6_GATE:-ipr ipr12}; PROF=${P6_PROF:-ipq ipr}; BEN=${P6_BENCH:-ipq ipr ipr12}; STK=${P6_ST:-ipq ipr ipr12}
for K in $GATE; do
  mkdir -p "$T/tree_$K" && cp -a "$R/glmflash" "$R/scripts" "$T/tree_$K/"
  sed -i "s/^PREFILL_BY_M = ((8192, \"fp8_prefill_ipz\"), (16384, \"fp8_prefill_ipq\"))/PREFILL_BY_M = ((8192, \"fp8_prefill_ipz\"), (16384, \"fp8_prefill_$K\"))/" \
    "$T/tree_$K/glmflash/neuron/ops/moe.py"
  grep -n '^PREFILL_BY_M = ' "$T/tree_$K/glmflash/neuron/ops/moe.py"
  for c in ffn_partial:16384 selftest:16384 layer_kda:16384 layer_dsa:16384:8192; do
    n=${K}_$(echo $c | tr ':' '_')
    ( mkdir -p "$T/gcwd_$n" && cd "$T/gcwd_$n" && timeout 4200 python "$R/scripts/region_compile_gate.py" --root "$T/tree_$K" \
        --cases $c --workdir "$T/gate_$n" --out "$O/gate_$n.jsonl" > "$O/gate_$n.log" 2>&1
      echo "RC_GATE_$n=$?" >> "$O/gate_$n.log" ) &
    GP="$GP $!"
  done
done

# 2. NTFF profiles (fresh process each), M 16384 real routing
for K in $PROF; do
  mkdir -p "$T/p_$K" && ( cd "$T/p_$K" && timeout 1200 $B --M 16384 --impls reg:fp8_prefill_$K --mode profile \
    --routing real --prof-iters 2 --out-dir "$O/prof" > "$O/prof_$K.log" 2>&1 ); echo "RC_PROF_$K=$?"
  grep '^{' "$O/prof_$K.log" | cut -c1-300
done

# 3. benches (plain runs on the profiled core)
IM=$(for K in $BEN; do printf 'reg:fp8_prefill_%s,' $K; done); IM=${IM%,}
IMR=$(for K in $BEN; do echo $K; done | tac | while read K; do printf 'reg:fp8_prefill_%s,' $K; done); IMR=${IMR%,}
mkdir -p "$T/b1" && ( cd "$T/b1" && timeout 1500 $B --M 16384,4096 --impls $IM --mode check,time --routing real --iters 20 \
  --out-dir "$O/kbench" > "$O/bench_real.log" 2>&1 ); echo "RC_BENCH_REAL=$?"
grep '^{' "$O/bench_real.log"
mkdir -p "$T/b2" && ( cd "$T/b2" && timeout 1200 $B --M 16384,4096 --impls $IM --mode check,time --routing hot --iters 10 \
  --out-dir "$O/kbench" > "$O/bench_hot.log" 2>&1 ); echo "RC_BENCH_HOT=$?"
grep '^{' "$O/bench_hot.log"
mkdir -p "$T/b3" && ( cd "$T/b3" && timeout 1200 $B --M 16384,4096 \
  --impls $IMR --mode check,time --routing real --iters 20 \
  --out-dir "$O/kbench" > "$O/bench_real2.log" 2>&1 ); echo "RC_BENCH_REAL2=$?"
grep '^{' "$O/bench_real2.log"

# 4. the self-test's MoE prefill cases (round 18's kernel is always the bitwise reference)
mkdir -p "$T/st" && ( cd "$T/st" && GLM_BENCH_SELFTEST_KERNELS=$(for K in $STK; do printf 'fp8_prefill_%s,' $K; done) \
  timeout 2400 $B --mode selftest > "$O/selftest.log" 2>&1 ); RC_ST=$?; echo "RC_SELFTEST=$RC_ST"
grep '^{' "$O/selftest.log" | cut -c1-300

wait $GP
for f in "$O"/gate_*.log; do tail -1 "$f"; done
for f in "$O"/gate_*.jsonl; do
  python -c "import json,sys; [print(json.dumps(r)[:700]) for r in map(json.loads, open(sys.argv[1]))]" "$f"
done
exit $RC_ST

#!/usr/bin/env bash
# i15 plan 35 step 1, kill-first device job (one NeuronCore): the h^T-kept prefill MoE kernel (`fp8_prefill_iprbh`,
# bf16 partial; fp32 twin `fp8_prefill_iprh`) against the served `fp8_prefill_iprb` (and `_ipr`).
#   1. background, device-free: the production regions (ffn_partial / selftest / layer_kda M 16384, layer_dsa M 16384
#      C 8192) compiled with iprh as the M > 8192 kernel and iprbh as its bf16 twin (a copy of this tree, patched);
#   2. NTFF device profile of iprb and iprbh (one call each after warm-up, M 16384 real routing, bf16 sh, a fresh
#      process each), ingested to summary-json + parquet (raw sessions deleted: the output cap);
#   3. benches on the profiled core (NRT device ms per call + bitwise check vs the first impl): bf16 sh M 16384 / 4096
#      real iprb,iprbh; hot; real again in reverse order; fp32 sh M 16384 real ipr,iprh;
#   4. the startup self-test's four MoE prefill cases (M 4096 / 16384 x router / hot) on round 18's kernel and iprh
#      (bitwise round 18's).
# Private NEURON_LIBTORCH_CACHE_ROOT, every step in a fresh temp dir under `timeout`; outputs in $VIBESYS_ARTIFACTS_DIR.
# Usage (repository root): timeout 3500 bash glmflash/neuron/bench/moe_prefill_hkeep_job.sh
set -u
R=$PWD
T=$(mktemp -d)
cd "$T" || exit 1
export NEURON_LIBTORCH_CACHE_ROOT=$(mktemp -d)/libtorch NEURON_RT_ROOT_COMM_ID=127.0.0.1:$((59700 + RANDOM % 200))
export PYTHONPATH=$R${PYTHONPATH:+:$PYTHONPATH} TMPDIR=$T PYTHONDONTWRITEBYTECODE=1
O=${VIBESYS_ARTIFACTS_DIR:-$T/out}
mkdir -p "$O"
echo "cores=${NEURON_RT_VISIBLE_CORES:-} head=$(git -C "$R" rev-parse HEAD 2>/dev/null) tmp=$T start=$(date +%T)"
B="python -m glmflash.neuron.bench.bench_moe_prefill_kernel"

# 1. region compile gate (background)
GP=""
G=$T/tree_hk
mkdir -p "$G" && cp -a "$R/glmflash" "$R/scripts" "$G/"
sed -i 's/^PREFILL_BY_M = ((8192, "fp8_prefill_ipz"), (16384, "fp8_prefill_ipr"))/PREFILL_BY_M = ((8192, "fp8_prefill_ipz"), (16384, "fp8_prefill_iprh"))/' \
  "$G/glmflash/neuron/ops/moe.py"
sed -i 's/^PREFILL_BF16 = {"fp8_prefill_ipr": "fp8_prefill_iprb", /PREFILL_BF16 = {"fp8_prefill_ipr": "fp8_prefill_iprbh", /' \
  "$G/glmflash/neuron/ops/moe.py"
grep -n '^PREFILL_BY_M = \|^PREFILL_BF16 = ' "$G/glmflash/neuron/ops/moe.py"
for c in ffn_partial:16384 selftest:16384 layer_kda:16384 layer_dsa:16384:8192; do
  n=hk_$(echo $c | tr ':' '_')
  ( mkdir -p "$T/gcwd_$n" && cd "$T/gcwd_$n" && timeout 3000 python "$R/scripts/region_compile_gate.py" --root "$G" \
      --cases $c --workdir "$T/gate_$n" --out "$O/gate_$n.jsonl" > "$O/gate_$n.log" 2>&1
    echo "RC_GATE_$n=$?" >> "$O/gate_$n.log" ) &
  GP="$GP $!"
done

# 2. NTFF profiles (fresh process each), M 16384 real routing, bf16 sh
for K in iprb iprbh; do
  mkdir -p "$T/p_$K" && ( cd "$T/p_$K" && timeout 1200 $B --M 16384 --impls reg:fp8_prefill_$K --mode profile \
    --routing real --sh-dtype bf16 --prof-iters 1 --out-dir "$O/prof" > "$O/prof_$K.log" 2>&1 ); echo "RC_PROF_$K=$?"
  grep '^{' "$O/prof_$K.log" | cut -c1-400
done

# 3. benches (plain runs on the profiled core)
run() { n=$1; shift; mkdir -p "$T/b_$n" && ( cd "$T/b_$n" && timeout 1200 $B "$@" --mode check,time --out-dir "$O/kbench" \
  > "$O/bench_$n.log" 2>&1 ); echo "RC_BENCH_$n=$?"; grep '^{' "$O/bench_$n.log"; }
run real1 --M 16384,4096 --impls reg:fp8_prefill_iprb,reg:fp8_prefill_iprbh --routing real --sh-dtype bf16 --iters 20
run hot --M 16384,4096 --impls reg:fp8_prefill_iprb,reg:fp8_prefill_iprbh --routing hot --sh-dtype bf16 --iters 10
run real2 --M 16384,4096 --impls reg:fp8_prefill_iprbh,reg:fp8_prefill_iprb --routing real --sh-dtype bf16 --iters 20
run fp32 --M 16384 --impls reg:fp8_prefill_ipr,reg:fp8_prefill_iprh --routing real --iters 20

# 4. the self-test's MoE prefill cases (round 18's kernel is always the bitwise reference)
mkdir -p "$T/st" && ( cd "$T/st" && GLM_BENCH_SELFTEST_KERNELS=fp8_prefill_iprh \
  timeout 1500 $B --mode selftest > "$O/selftest.log" 2>&1 ); RC_ST=$?; echo "RC_SELFTEST=$RC_ST"
grep '^{' "$O/selftest.log" | cut -c1-300

wait $GP
for f in "$O"/gate_*.log; do tail -1 "$f"; done
for f in "$O"/gate_*.jsonl; do
  python -c "import json,sys; [print(json.dumps(r)[:700]) for r in map(json.loads, open(sys.argv[1]))]" "$f"
done
echo "=== outputs $(du -sh "$O" | cut -f1) end=$(date +%T)"
( cd "$O" && find . -type f \( -name "*.json" -o -name "*.jsonl" -o -name "*.log" \) | sort | xargs sha256sum )
exit $RC_ST

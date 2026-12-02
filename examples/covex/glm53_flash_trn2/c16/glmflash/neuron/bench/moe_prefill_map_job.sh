#!/usr/bin/env bash
# i15 plan 36, kill-first device job (one NeuronCore): the prefill routing map kernel (`moe.prefill_map`) against the
# torch mapping it replaces (`prefill_affinities` + `prefill_tiles` with its two nkilib kernels), layer 3, the critical
# EP32 rank of the real routing (bench_moe_prefill_map.py):
#   1. interleaved A/B (A = torch mapping, B = the map kernel): the mapping alone and the composed prefill FFN partial
#      `ffn_fp8_prefill(bf16=True)`, NRT device ms per call, bitwise A vs B and 3-call determinism; M 16384 and 4096
#      real routing, then M 16384 hot routing
#   2. the self-test's map case (M 16384, router + hot routings: kernel vs torch mapping vs the plain-Python table)
#   3. NTFF device profile of the map kernel (M 16384 real, fresh process) + neuron-explorer summaries, then plain
#      runs on the same core
#   4. (P36_GATE=1) the device-free region compile gate with MAP_KERNEL on (a tree copy), in the background
# Private libtorch / NEFF caches, every compile from a fresh temp dir, every step under `timeout`; outputs in
# $VIBESYS_ARTIFACTS_DIR. Usage (repository root): timeout 3500 bash glmflash/neuron/bench/moe_prefill_map_job.sh
set -u
R=$PWD
T=$(mktemp -d)
cd "$T" || exit 1
O=${VIBESYS_ARTIFACTS_DIR:-$T/out}
mkdir -p "$O" "$T/cache/libtorch" "$T/cache/neff"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R${PYTHONPATH:+:$PYTHONPATH} HOME=$T TMPDIR=$T
export NEURON_LIBTORCH_CACHE_ROOT=$T/cache/libtorch TORCH_NEURONX_NEFF_CACHE_DIR=$T/cache/neff
export NEURON_RT_ROOT_COMM_ID=127.0.0.1:$((61000 + (RANDOM % 200) * 10))
echo "cores=${NEURON_RT_VISIBLE_CORES:-} head=$(git -C "$R" rev-parse HEAD 2>/dev/null) tmp=$T start=$(date +%T)"
B="python -m glmflash.neuron.bench.bench_moe_prefill_map"
RC=0

GP=""
if [ "${P36_GATE:-0}" = 1 ]; then
  mkdir -p "$T/tree" && cp -a "$R/glmflash" "$R/scripts" "$T/tree/"
  sed -i 's/^MAP_KERNEL = False$/MAP_KERNEL = True/' "$T/tree/glmflash/neuron/ops/moe.py"
  grep -n '^MAP_KERNEL = ' "$T/tree/glmflash/neuron/ops/moe.py"
  ( mkdir -p "$T/gcwd" && cd "$T/gcwd" && timeout 3000 python "$R/scripts/region_compile_gate.py" --root "$T/tree" \
      --cases layer_kda:16384 --workdir "$T/gate" --out "$O/gate.jsonl" > "$O/gate.log" 2>&1
    echo "RC_GATE=$?" >> "$O/gate.log" ) &
  GP=$!
fi

run() {  # name timeout args...
  local n=$1 to=$2; shift 2
  mkdir -p "$T/w_$n"
  ( cd "$T/w_$n" && timeout "$to" $B "$@" --out-dir "$O/bench" > "$O/$n.log" 2>&1 )
  local rc=$?
  echo "RC_$n=$rc $(date +%T)"
  grep '^{' "$O/$n.log" | cut -c1-600
  [ $rc -ne 0 ] && { tail -30 "$O/$n.log" | cut -c1-300; RC=1; }
  return 0
}

# 1. interleaved A/B
run real 1500 --M 16384,4096 --mode check,time --routing real --rounds 4 --iters 20
run hot 900 --M 16384 --mode check,time --routing hot --rounds 2 --iters 10
# 2. the self-test's map case
run selftest 600 --M 16384 --mode selftest
# 3. NTFF of the map kernel (fresh process), then plain runs on the same core
run profile 900 --M 16384 --mode profile --arms map --routing real --prof-iters 2
for s in $(find "$O/bench" -mindepth 2 -maxdepth 3 -type d -path '*prof_map_B*' 2>/dev/null); do
  for nt in $(find "$s" -name '*.ntff' 2>/dev/null); do
    for nf in $(find "$s" -maxdepth 1 -name '*.neff'); do
      b=$(basename "$nt" .ntff)_$(basename "$nf" .neff)
      if timeout 300 neuron-explorer view -n "$nf" -s "$nt" --output-format summary-json \
          --output-file "$O/ntff_${b}.summary.json" > "$O/ntff_${b}.view.log" 2>&1; then
        timeout 300 neuron-explorer view -n "$nf" -s "$nt" --output-format json --output-file "$O/ntff_${b}.json" \
          >> "$O/ntff_${b}.view.log" 2>&1
        echo "NTFF view ok: $b"
      fi
    done
  done
done
run plain 600 --M 4096 --mode check --arms map --routing real

if [ -n "$GP" ]; then wait $GP; tail -2 "$O/gate.log"; cut -c1-900 "$O/gate.jsonl" 2>/dev/null; fi
echo "=== outputs"
( cd "$O" && find . -type f \( -name '*.jsonl' -o -name '*.log' -o -name '*.summary.json' \) | sort | xargs sha256sum )
echo "RC:$RC end=$(date +%T)"
exit $RC

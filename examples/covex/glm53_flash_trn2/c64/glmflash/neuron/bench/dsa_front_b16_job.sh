#!/usr/bin/env bash
# Plan 6 (glm-8k1k-i15-gpu) job 1 body (one LNC2 core, --gpus 1): the DSA decode front alone, arms A (fp32, retained)
# / B (bf16 operands, this plan) / T (fp32, transposes skipped: diagnostic), checks + interleaved device timing, then
# one NTFF of A and B and a plain run (glmflash/neuron/bench/bench_dsa_front_b16.py). Fresh temp dir (neuronx-cc runs
# there); the shared compile cache is used, never purged. Submit as:
#   vibesys-cli submit command <sha> --image harness --gpus 1 --outputs --timeout 90m --plan 6 -- \
#     timeout 5000 bash glmflash/neuron/bench/dsa_front_b16_job.sh
R=$PWD; T=$(mktemp -d); cd "$T" || exit 1
export TMPDIR=$T PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R
export NEURON_RT_ROOT_COMM_ID=127.0.0.1:$((62300 + (RANDOM % 50) * 10))
O=${VIBESYS_ARTIFACTS_DIR:-$T/out}; mkdir -p "$O"
echo "head=$(git -C "$R" rev-parse HEAD 2>/dev/null) cores=${NEURON_RT_VISIBLE_CORES:-} start=$(date +%T)"
timeout ${STEP_TIMEOUT:-4500} python -m glmflash.neuron.bench.bench_dsa_front_b16 --out "$O" --profile "$@" \
  > "$O/bench.log" 2>&1
rc=$?
echo "RC=$rc end=$(date +%T)"
grep -hE "^FRONT_B16|Traceback|Error" "$O/bench.log" | grep -v WARN | cut -c1-1200 | tail -60
[ $rc -ne 0 ] && tail -40 "$O/bench.log" | cut -c1-400
du -sh "$O"; sha256sum "$O"/*.jsonl "$O"/summary_*.json 2>/dev/null
exit $rc

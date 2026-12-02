#!/usr/bin/env bash
# Plan 9 (glm-8k1k-i15-gpu) job 1 body (one LNC2 core, --gpus 1): the DSA decode attention kernel alone, arms K0 / K1 /
# K2 / K3 (glmflash/neuron/bench/bench_dsa_decode_pv.py): checks + interleaved device timing, then one NTFF of K0 and
# the best arm, then a plain run, each phase in its own process. Fresh temp dir (neuronx-cc runs there); the shared
# compile cache is used, never purged. Submit as:
#   vibesys-cli submit command <sha> --image harness --gpus 1 --outputs --timeout 150m --plan 9 -- \
#     timeout 8400 bash glmflash/neuron/bench/dsa_decode_pv_job.sh
R=$PWD; T=$(mktemp -d); cd "$T" || exit 1
export TMPDIR=$T PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R
export NEURON_RT_ROOT_COMM_ID=127.0.0.1:$((62300 + (RANDOM % 50) * 10))
O=${VIBESYS_ARTIFACTS_DIR:-$T/out}; mkdir -p "$O"
echo "head=$(git -C "$R" rev-parse HEAD 2>/dev/null) cores=${NEURON_RT_VISIBLE_CORES:-} start=$(date +%T)"
B=glmflash.neuron.bench.bench_dsa_decode_pv
timeout ${TIME_TIMEOUT:-5400} python -m $B --phase time --out "$O" "$@" > "$O/time.log" 2>&1
rc=$?
echo "time RC=$rc $(date +%T)"
timeout ${PROF_TIMEOUT:-1800} python -m $B --phase profile --out "$O" > "$O/profile.log" 2>&1
echo "profile RC=$? $(date +%T)"
timeout ${PLAIN_TIMEOUT:-900} python -m $B --phase plain --out "$O" > "$O/plain.log" 2>&1
echo "plain RC=$? $(date +%T)"
grep -hE "^DECODE_PV|Traceback|Error" "$O"/time.log "$O"/profile.log "$O"/plain.log | grep -v WARN | cut -c1-1500 | tail -60
[ $rc -ne 0 ] && tail -40 "$O/time.log" | cut -c1-400
du -sh "$O"; sha256sum "$O"/*.jsonl "$O"/summary_*.json 2>/dev/null
exit $rc

# C1 plan 1 mHC sub-step, device job body (ONE LNC2 core, --gpus 1): bench_mhc_l64 (the l64 decode mHC kernels and
# the fold against the parent at N 1 / 2 / 4, numerics on device, the l64_mhc self-test cases, one NTFF of the l64 +
# fold block at N 1). Private libtorch / NKI caches, a fresh temp working dir, `timeout` on the run.
#   vibesys-cli submit command <sha> --image harness --gpus 1 --outputs --timeout 60m --plan 1 -- \
#     timeout 3300 bash -c "$(cat glmflash/neuron/bench/mhc_l64_job.sh)"
R=$PWD; T=$(mktemp -d); cd "$T" || exit 1
export HOME=$T TMPDIR=$T PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R
O=${VIBESYS_ARTIFACTS_DIR:-$T/out}; mkdir -p $O
echo "head=$(git -C $R rev-parse HEAD 2>/dev/null) cores=$NEURON_RT_VISIBLE_CORES start=$(date +%T) load=$(cat /proc/loadavg)"
CC=$(mktemp -d); mkdir -p $CC/libtorch $CC/nki $CC/nki-trace
export NEURON_LIBTORCH_CACHE_ROOT=$CC/libtorch NKI_COMPILE_CACHE_URL=$CC/nki NKI_TRACE_CACHE_URL=$CC/nki-trace
export NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=256 NEURON_RT_ROOT_COMM_ID=127.0.0.1:64310
export NEURON_RT_VISIBLE_CORES=${NEURON_RT_VISIBLE_CORES%%,*}
timeout 3000 python -m glmflash.neuron.bench.bench_mhc_l64 --N 1,2,4 --out $O > $O/bench.log 2>&1
rc=$?
timeout 1500 python -m glmflash.neuron.bench.bench_mhc_l64 --profile-one ${PROF_ARM:-fused20_fold} 1 --out $O/prof \
  > $O/prof.log 2>&1; echo "profile rc $?"; grep -E "NTFF|summary-json" $O/prof.log | cut -c1-400
echo "RC=$rc end=$(date +%T)"
grep -E "^N |selftest l64_mhc|sha256|profile rc|Traceback|Error" $O/bench.log | cut -c1-1200 | tail -60
echo "=== outputs"; du -sh $O; sha256sum $O/*.json $O/*.log 2>/dev/null
exit $rc

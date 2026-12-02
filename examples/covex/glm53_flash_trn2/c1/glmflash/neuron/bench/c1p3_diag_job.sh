# C1 plan 3, device job 3 body (--gpus 64, diagnosis): j19 / j21 (with the collective-context flag) both found every
# rank's in-kernel all_gather sum equal to rank 0's partial. bench/c1p3_gather_probe.py phase x shows what each slot of
# the raw SBUF / HBM gather holds (which rank's partial, zeros, other), an in-kernel all_reduce, and the SBUF gather in a
# region that also holds an XLA all_reduce; run with the NRT execution barrier off (the engine's default) and on.
#   vibesys-cli submit command <sha> --image harness --gpus 64 --outputs --timeout 60m --plan 3 -- \
#     timeout 3300 bash -c "$(cat glmflash/neuron/bench/c1p3_diag_job.sh)"
R=$PWD; T=$(mktemp -d); cd "$T" || exit 1
export HOME=$T TMPDIR=$T PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R
O=${VIBESYS_ARTIFACTS_DIR:-$T/out}; mkdir -p $O
echo "head=$(git -C $R rev-parse HEAD 2>/dev/null) start=$(date +%T)"
CC=$(mktemp -d); mkdir -p $CC/libtorch $CC/nki $CC/nki-trace
export NEURON_LIBTORCH_CACHE_ROOT=$CC/libtorch NKI_COMPILE_CACHE_URL=$CC/nki NKI_TRACE_CACHE_URL=$CC/nki-trace
export NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=256 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 NEURON_RT_EXEC_TIMEOUT=300
rc=0
for B in 0 1; do
  ( cd $(mktemp -d) && GLM_EXEC_BARRIER=$B NEURON_RT_ROOT_COMM_ID=127.0.0.1:$((64400 + 100 * B)) timeout 1200 \
      python -m glmflash.neuron.bench.c1p3_gather_probe --phase x --cores 0-63 --port $((29910 + 100 * B)) --out $O \
      > $O/phase_x$B.log 2>&1 )
  r=$?; echo "PHASE x barrier $B RC=$r end=$(date +%T)"; [ $r = 0 ] || rc=1
  grep -hE "r0\] (X |RESULT)|Traceback|Error|error:" $O/phase_x$B.log | grep -v WARN | cut -c1-1600 | tail -10
done
echo "=== outputs"; sha256sum $O/*.json 2>/dev/null
exit $rc

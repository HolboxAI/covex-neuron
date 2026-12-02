# C1 plan 3, device job 1 body (--gpus 64, kill-first): bench/c1p3_gather_probe.py phases a (in-kernel AG + sum
# correctness vs the XLA form), b (chained cost per site: xla / k_sbuf / k_hbm / local), c (AG + Sinkhorn in one
# kernel: overlap; NTFF of the 11 arm), then, if a passed, d (one 64-rank D K K K block, fold vs fold + gather in the
# faster mode of b; NTFF of B). Each phase is its own 64-rank spawn with its own timeout.
#   vibesys-cli submit command <sha> --image harness --gpus 64 --outputs --timeout 150m --plan 3 -- \
#     timeout 8400 bash -c "$(cat glmflash/neuron/bench/c1p3_gather_job.sh)"
R=$PWD; T=$(mktemp -d); cd "$T" || exit 1
export HOME=$T TMPDIR=$T PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R
O=${VIBESYS_ARTIFACTS_DIR:-$T/out}; mkdir -p $O
echo "head=$(git -C $R rev-parse HEAD 2>/dev/null) start=$(date +%T) load=$(cat /proc/loadavg)"
CC=$(mktemp -d); mkdir -p $CC/libtorch $CC/nki $CC/nki-trace
export NEURON_LIBTORCH_CACHE_ROOT=$CC/libtorch NKI_COMPILE_CACHE_URL=$CC/nki NKI_TRACE_CACHE_URL=$CC/nki-trace
export NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=256 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 NEURON_RT_EXEC_TIMEOUT=600
rc=0
phase() {  # phase comm-port gloo-port timeout [extra args]
  p=$1; cp=$2; gp=$3; to=$4; shift 4
  ( cd $(mktemp -d) && NEURON_RT_ROOT_COMM_ID=127.0.0.1:$cp timeout $to python -m glmflash.neuron.bench.c1p3_gather_probe \
      --phase $p --cores 0-63 --port $gp --out $O "$@" > $O/phase_$p.log 2>&1 )
  r=$?; echo "PHASE $p RC=$r end=$(date +%T)"
  grep -hE "r0\] (A |B |C |D |RESULT|NTFF)|Traceback|Error|error:" $O/phase_$p.log | grep -v WARN | cut -c1-2000 | tail -14
  # a plain run on core 0 after a device profile (the profiler's driver memory)
  ( cd $(mktemp -d) && NEURON_RT_VISIBLE_CORES=0 timeout 300 python -c "import torch; from glmflash.neuron import runtime as rt; print(float((torch.ones(4).to(rt.device()) * 2).sum().cpu()))" ) > /dev/null 2>&1
  return $r
}
phase a 64400 29910 1500; ra=$?; [ $ra = 0 ] || rc=1
phase b 64500 30010 1800 || rc=1
phase c 64600 30110 1800 || rc=1
if [ $ra = 0 ]; then
  M=$(python - $O <<'PY'
import json, sys
try:
    b = json.load(open(f"{sys.argv[1]}/gather_b.json"))["arms"]
    print(min(("sbuf", "hbm"), key=lambda m: b[f"k_{m}"]["device_ms"] or b[f"k_{m}"]["wall_ms"]))
except Exception:
    print("sbuf")
PY
)
  echo "phase d mode $M"
  phase d 64700 30210 2400 --mode $M || rc=1
fi
echo "=== outputs"; du -sh $O; sha256sum $O/*.json 2>/dev/null
exit $rc

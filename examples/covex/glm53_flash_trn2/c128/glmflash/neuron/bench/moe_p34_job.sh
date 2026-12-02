# i15 plan 34 step 1 device job body (one LNC2 core, --gpus 1): the routed decode-MoE kernel with the last down window
# on ScalarE scale + GpSimd add at M 64 (this commit, "cand" = W1), W2 (this tree with windows 2 and 3 routed, a patched
# copy) vs the parent tree (git archive of 2b23ccb0: every window on the fused VectorE scale-accumulate). Interleaved
# processes parent / cand / w2 x 2 reps (+ a third parent / cand rep at the end if time allows) (device ms; bitwise outputs on rep 0), compare, then one NTFF profile process for
# parent and cand at M 64 (k9 / k1 -> per-item engine busy), then a plain run. Private libtorch / NEFF caches per tree,
# fresh temp dirs, every step under `timeout`. Submit as:
#   vibesys-cli submit command <sha> --image harness --gpus 1 --outputs --timeout 60m --plan 34 -- \
#     timeout 3500 bash glmflash/neuron/bench/moe_p34_job.sh
R=$PWD; T=$(mktemp -d); cd "$T" || exit 1
export HOME=$T TMPDIR=$T PYTHONDONTWRITEBYTECODE=1
O=${VIBESYS_ARTIFACTS_DIR:-$T/out}; mkdir -p $O
BASE=${P34_BASE:-2b23ccb0}
REPS=${P34_REPS:-2}
T0=$(date +%s)
echo "head=$(git -C $R rev-parse HEAD 2>/dev/null) base=$(git -C $R rev-parse $BASE 2>/dev/null) cores=${NEURON_RT_VISIBLE_CORES:-} start=$(date +%T) load=$(cat /proc/loadavg)"
B=$T/basetree; mkdir -p $B
git -C $R archive $BASE | tar -x -C $B && [ -f $B/glmflash/neuron/ops/moe_fp8_nki.py ] || { echo "base archive failed"; exit 3; }
grep -c "DN_ACT_POOL" $B/glmflash/neuron/ops/moe_fp8_nki.py | sed 's/^/base DN_ACT_POOL mentions: /'
W2=$T/w2tree; mkdir -p $W2 && cp -a $R/glmflash $W2/
sed -i 's/^DN_ACT_POOL_WINDOWS = (-1,)$/DN_ACT_POOL_WINDOWS = (-2, -1)/' $W2/glmflash/neuron/ops/moe_fp8_nki.py
grep -n "^DN_ACT_POOL_WINDOWS" $R/glmflash/neuron/ops/moe_fp8_nki.py $W2/glmflash/neuron/ops/moe_fp8_nki.py
P=$R/glmflash/neuron/bench/moe_p34_ab.py
declare -A CACHE
for t in parent cand w2; do CACHE[$t]=$(mktemp -d); mkdir -p ${CACHE[$t]}/libtorch ${CACHE[$t]}/neff; done
declare -A TREE=([parent]=$B [cand]=$R [w2]=$W2)
port=61960
run() {  # tag rep extra...
  tag=$1; rep=$2; shift 2
  port=$((port + 1))
  W=$(mktemp -d)
  ( cd $W && export PYTHONPATH=${TREE[$tag]} NEURON_LIBTORCH_CACHE_ROOT=${CACHE[$tag]}/libtorch \
      TORCH_NEURONX_NEFF_CACHE_DIR=${CACHE[$tag]}/neff NEURON_RT_ROOT_COMM_ID=127.0.0.1:$port && \
    timeout ${STEP_TIMEOUT:-1200} python $P run --tree $tag --rep $rep --out-dir $O "$@" \
      > $O/run_${tag}_${rep}$( [ $# -gt 0 ] && echo _${1#--} ).log 2>&1 )
  rc=$?; echo "RUN $tag rep $rep $* RC=$rc end=$(date +%T)"
  grep -hE "^(AB |AB_DONE|PROFILE|PLAIN|tree )|Traceback|Error" $O/run_${tag}_${rep}*.log | grep -v WARN | cut -c1-800 | tail -14
  [ $rc -ne 0 ] && tail -30 $O/run_${tag}_${rep}*.log | cut -c1-400
  return $rc
}
rc=0
for rep in $(seq 0 $((REPS - 1))); do
  run parent $rep || rc=1
  run cand $rep || rc=1
  [ $rep -lt 2 ] && { run w2 $rep || rc=1; }
done
PYTHONPATH=$R python $P compare --out-dir $O || rc=1
run parent 9 --profile || rc=1
run cand 9 --profile || rc=1
run cand 10 --plain || rc=1
if [ $(( $(date +%s) - T0 )) -lt ${P34_EXTRA_BEFORE_S:-2100} ]; then  # a third interleaved rep if time allows
  run parent $REPS || rc=1
  run cand $REPS || rc=1
fi
PYTHONPATH=$R python $P compare --out-dir $O > $O/compare_final.log 2>&1; grep AB_PROFILE $O/compare_final.log
echo "=== outputs end=$(date +%T)"; du -sh $O; sha256sum $O/*.json $O/*.jsonl 2>/dev/null
exit $rc

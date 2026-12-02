# C1 plan 3, device job 2 body (--gpus 64): j19 found the in-kernel all_gather compiles, loads and overlaps the
# Sinkhorn (NTFF: VectorE busy inside every AG window), but every rank's gather held only rank 0's chunk: the graph ran
# without "collective context" (lite's `_has_collectives_in_graph` does not see wrap_nki kernels;
# `mhc_l64_nki.install_collective_detection` now flags them). j21 (this body on ada7538) still failed phase a; j22 then
# showed the raw gathers are correct and the permuted tensor_reduce sum was wrong on device: the kernels now sum with
# `_tree_sum`. Rerun this body on the tree-sum commit. This job:
#   1. bench/c1p3_gather_probe.py phase a (in-kernel AG + sum vs the XLA form; must now be bitwise on exact partials)
#      -> stop here if it fails;
#   2. phase c (AG + Sinkhorn overlap arms; NTFF of sbuf_11 and hbm_11 for the in-kernel AG duration);
#   3. the composed C1 step (scripts/c1p2_l64_probe.py l64 phase, 4 prompts x 72 greedy ids, chained step at pos
#      ~8700) for A = fused20 + fold, B = fold + MHC_GATHER sbuf, C = fold + MHC_GATHER hbm;
#      and D = fold + MHC_GATHER ar (in-kernel all_reduce in place of gather + tree sum; lead, job 4);
#   4. phase s: the l64_mhc self-test gather arm on 64 ranks (sbuf, then ar).
#   vibesys-cli submit command <sha> --image harness --gpus 64 --outputs --timeout 150m --plan 3 -- \
#     timeout 8700 bash -c "$(cat glmflash/neuron/bench/c1p3_ab_job.sh)"
R=$PWD; T=$(mktemp -d); cd "$T" || exit 1
export HOME=$T TMPDIR=$T PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R
O=${VIBESYS_ARTIFACTS_DIR:-$T/out}; mkdir -p $O
echo "head=$(git -C $R rev-parse HEAD 2>/dev/null) start=$(date +%T) load=$(cat /proc/loadavg)"
CC=$(mktemp -d); mkdir -p $CC/libtorch $CC/nki $CC/nki-trace
export NEURON_LIBTORCH_CACHE_ROOT=$CC/libtorch NKI_COMPILE_CACHE_URL=$CC/nki NKI_TRACE_CACHE_URL=$CC/nki-trace
export NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=256 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 NEURON_RT_EXEC_TIMEOUT=600
rc=0
plain() {  # a plain run on core 0 after a device profile (the profiler's driver memory)
  ( cd $(mktemp -d) && NEURON_RT_VISIBLE_CORES=0 timeout 300 python -c "import torch; from glmflash.neuron import runtime as rt; print(float((torch.ones(4).to(rt.device()) * 2).sum().cpu()))" ) > /dev/null 2>&1
}
phase() {  # phase comm-port gloo-port timeout [extra args]
  p=$1; cp=$2; gp=$3; to=$4; shift 4
  ( cd $(mktemp -d) && NEURON_RT_ROOT_COMM_ID=127.0.0.1:$cp timeout $to python -m glmflash.neuron.bench.c1p3_gather_probe \
      --phase $p --cores 0-63 --port $gp --out $O "$@" > $O/phase_$p.log 2>&1 )
  r=$?; echo "PHASE $p RC=$r end=$(date +%T)"
  grep -hE "r0\] (A |B |C |D |S |RESULT|NTFF)|Traceback|Error|error:" $O/phase_$p.log | grep -v WARN | cut -c1-2000 | tail -14
  plain
  return $r
}
run() {  # tag comm-port gloo-port gather mode
  W=$(mktemp -d)
  ( cd $W && GLM_L64_MHC=fused20 GLM_L64_MHC_FOLD=1 GLM_L64_MHC_SPLIT=0 GLM_L64_MHC_GATHER=$4 GLM_L64_MHC_GATHER_MODE=$5 \
      NEURON_RT_ROOT_COMM_ID=127.0.0.1:$2 timeout 2700 \
      python $R/scripts/c1p2_l64_probe.py l64 --cores 0-63 --route fused --port $3 --out $O > $O/run_$1.log 2>&1 )
  r=$?; echo "STEP $1 (gather $4 $5) RC=$r end=$(date +%T)"
  [ -f $O/l64.json ] && mv $O/l64.json $O/l64_$1.json
  grep -hE "L64 |Traceback|Error" $O/run_$1.log | grep -v WARN | cut -c1-1500 | tail -6
  return $r
}
phase a 64400 29910 1500 || { echo "phase a failed: stop"; echo "=== outputs"; sha256sum $O/*.json 2>/dev/null; exit 1; }
phase c 64500 30010 1800 || rc=1
run A 64600 30110 0 sbuf || rc=1
run B 64700 30210 1 sbuf || rc=1
run C 64800 30310 1 hbm || rc=1
run D 64850 30360 1 ar || rc=1
python - $O <<'PY' || rc=1
import json, os, sys
o = sys.argv[1]
arms = {t: json.load(open(f"{o}/l64_{t}.json")) for t in "ABCD" if os.path.exists(f"{o}/l64_{t}.json")}
a = arms["A"]
for t, b in arms.items():
    ora = [c.get("agree_vs_oracle") for c in b["compare"]]
    ok_ora = all((cb.get("agree_vs_oracle") or 0) >= (ca.get("agree_vs_oracle") or 0)
                 for ca, cb in zip(a["compare"], b["compare"]) if ca.get("agree_vs_oracle") is not None)
    div = [next((j for j, (u, v) in enumerate(zip(p, q)) if u != v), None) for p, q in zip(a["outputs"], b["outputs"])]
    print("STEPS", t, json.dumps(dict(chained_ms=b["chained_step_ms"], service_ms=b["service_step_ms"],
          det=b["deterministic"], ranks_equal=b["ids_equal_all_ranks"], ids_equal_A=b["outputs"] == a["outputs"],
          first_div_vs_A=div, oracle_prefix=ora, oracle_not_worse_than_A=ok_ora,
          busy_ms=b["profile_rank0"].get("step_device_busy_ms"),
          per_launch=b["profile_rank0"].get("device_ms_per_launch"))))
PY
phase s 64900 30410 1800 --mode sbuf || rc=1
mv $O/gather_s.json $O/gather_s_sbuf.json 2>/dev/null; mv $O/phase_s.log $O/phase_s_sbuf.log 2>/dev/null
phase s 64950 30460 1800 --mode ar || rc=1
echo "=== outputs"; du -sh $O; sha256sum $O/*.json 2>/dev/null
exit $rc

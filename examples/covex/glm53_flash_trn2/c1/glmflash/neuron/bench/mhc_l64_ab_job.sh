# C1 plan 1 mHC sub-step / C1 plan 2, composed A/B device job body (--gpus 64): scripts/c1p2_l64_probe.py's l64 phase
# (the 64-rank latency decode step, fused router; 4 prompts x 72 greedy tokens, determinism, step time at pos ~8700)
# twice:
#   A  GLM_L64_MHC=fused20 GLM_L64_MHC_FOLD=${FOLD_A:-0} GLM_L64_MHC_SPLIT=${SPLIT_A:-0} GLM_L64_MHC_GATHER=${GATHER_A:-0}
#   B  GLM_L64_MHC=${MHC_B:-l64} GLM_L64_MHC_FOLD=${FOLD_B:-1} GLM_L64_MHC_SPLIT=${SPLIT_B:-0} GLM_L64_MHC_GATHER=${GATHER_B:-0}
#   (GLM_L64_MHC_GATHER_MODE=${GMODE:-sbuf} in both)
# then the two arms' greedy ids compared (must be equal: the kernels are bitwise the parent's).
#   (j14: MHC_B=fused20 FOLD_B=1) vibesys-cli submit command <sha> --image harness --gpus 64 --outputs --timeout 150m --plan 1 -- \
#     timeout 8400 bash -c "$(cat glmflash/neuron/bench/mhc_l64_ab_job.sh)"
#   (C1 plan 2: FOLD_A=1 MHC_B=fused20 FOLD_B=1 SPLIT_B=1 PROF=split: A = the fold, B = fold + split Sinkhorn; then
#    bench/l64_split_ntff.py: one 64-rank D K K K block A vs B, device ms on core 0 and one NTFF per arm)
#   (C1 plan 3: FOLD_A=1 MHC_B=fused20 FOLD_B=1 GATHER_B=1 GMODE=sbuf|hbm PROF=gather SELFTEST=1: B = fold + in-kernel
#    gather (ids may differ from A at near-ties: the fp32 sum order; the comparison also reports oracle-prefix counts),
#    then bench/c1p3_gather_probe.py phase s (the l64_mhc self-test gather arm on 64 ranks); no NTFF phase)
R=$PWD; T=$(mktemp -d); cd "$T" || exit 1
export HOME=$T TMPDIR=$T PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R
O=${VIBESYS_ARTIFACTS_DIR:-$T/out}; mkdir -p $O
echo "head=$(git -C $R rev-parse HEAD 2>/dev/null) start=$(date +%T) load=$(cat /proc/loadavg)"
CC=$(mktemp -d); mkdir -p $CC/libtorch $CC/nki $CC/nki-trace
export NEURON_LIBTORCH_CACHE_ROOT=$CC/libtorch NKI_COMPILE_CACHE_URL=$CC/nki NKI_TRACE_CACHE_URL=$CC/nki-trace
export NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=256 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 NEURON_RT_EXEC_TIMEOUT=3600
rc=0
run() {  # tag comm-port gloo-port mhc fold split gather
  W=$(mktemp -d)
  ( cd $W && GLM_L64_MHC=$4 GLM_L64_MHC_FOLD=$5 GLM_L64_MHC_SPLIT=$6 GLM_L64_MHC_GATHER=${7:-0} \
      GLM_L64_MHC_GATHER_MODE=${GMODE:-sbuf} NEURON_RT_ROOT_COMM_ID=127.0.0.1:$2 timeout 3900 \
      python $R/scripts/c1p2_l64_probe.py l64 --cores 0-63 --route fused --port $3 --out $O > $O/run_$1.log 2>&1 )
  r=$?; echo "PHASE $1 ($4 fold $5 split $6 gather ${7:-0}) RC=$r end=$(date +%T)"
  [ -f $O/l64.json ] && mv $O/l64.json $O/l64_$1.json
  grep -hE "L64 |weights in|Traceback|Error" $O/run_$1.log | grep -v WARN | cut -c1-1500 | tail -8
  return $r
}
run A 64400 29910 fused20 ${FOLD_A:-0} ${SPLIT_A:-0} ${GATHER_A:-0} || rc=1
run B 64500 30010 ${MHC_B:-l64} ${FOLD_B:-1} ${SPLIT_B:-0} ${GATHER_B:-0} || rc=1
python - $O ${GATHER_B:-0} <<'PY' || rc=1
import json, sys
o = sys.argv[1]
a, b = (json.load(open(f"{o}/l64_{t}.json")) for t in "AB")
same = a["outputs"] == b["outputs"]
print("AB", json.dumps(dict(ids_equal=same, det=(a["deterministic"], b["deterministic"]),
      ranks_equal=(a["ids_equal_all_ranks"], b["ids_equal_all_ranks"]),
      chained_ms=(a["chained_step_ms"], b["chained_step_ms"]), service_ms=(a["service_step_ms"], b["service_step_ms"]),
      busy_ms=[x["profile_rank0"].get("step_device_busy_ms") for x in (a, b)],
      per_launch=[x["profile_rank0"].get("device_ms_per_launch") for x in (a, b)],
      oracle_prefix=[[c.get("agree_vs_oracle") for c in x["compare"]] for x in (a, b)],
      first_div_ab=[next((j for j, (u, v) in enumerate(zip(p, q)) if u != v), None) for p, q in zip(a["outputs"], b["outputs"])])))
# C1 plan 3 (GATHER_B=1): the fp32 sum order changes, so B passes on ids equal OR oracle prefixes not worse than A's
ora = all((cb.get("agree_vs_oracle") or 0) >= (ca.get("agree_vs_oracle") or 0)
          for ca, cb in zip(a["compare"], b["compare"]) if ca.get("agree_vs_oracle") is not None)
ok = same or (sys.argv[2] == "1" and ora and b["deterministic"] and b["ids_equal_all_ranks"])
print("AB_OK", ok, "oracle_not_worse", ora)
sys.exit(0 if ok else 1)
PY
if [ "${SELFTEST:-0}" = 1 ]; then
  # C1 plan 3: the startup self-test's l64_mhc gather arm on all 64 ranks (production gather kernels, <= TOL)
  ( cd $(mktemp -d) && NEURON_RT_ROOT_COMM_ID=127.0.0.1:64650 timeout 1800 python -m \
      glmflash.neuron.bench.c1p3_gather_probe --phase s --mode ${GMODE:-sbuf} --cores 0-63 --port 30150 --out $O \
      > $O/selftest.log 2>&1 )
  r=$?; echo "selftest rc $r"; [ $r = 0 ] || rc=1
  grep -E "r0\] (S |RESULT)|Traceback|Error" $O/selftest.log | grep -v WARN | cut -c1-1500 | tail -6
fi
if [ "${PROF:-}" = gather ]; then echo "=== outputs"; du -sh $O; sha256sum $O/*.json 2>/dev/null; exit $rc; fi
if [ "${PROF:-}" = split ]; then
  # C1 plan 2: one 64-rank D K K K block, A (fold) vs B (fold + split): bitwise, device ms, one NTFF per arm (core 0)
  ( cd $(mktemp -d) && NEURON_RT_ROOT_COMM_ID=127.0.0.1:64600 timeout 3000 python -m \
      glmflash.neuron.bench.l64_split_ntff --cores 0-63 --port 30110 --out $O/ntff > $O/ntff.log 2>&1 )
  r=$?; echo "ntff rc $r"; [ $r = 0 ] || rc=1
  grep -E "BLOCK|NTFF|sha256|Traceback|Error" $O/ntff.log | grep -v WARN | cut -c1-1500 | tail -12
  # a plain run on core 0 after the device profile (the profiler's driver memory)
  ( cd $(mktemp -d) && NEURON_RT_VISIBLE_CORES=0 timeout 300 python -c "import torch; from glmflash.neuron import runtime as rt; print(float((torch.ones(4).to(rt.device()) * 2).sum().cpu()))" ) > /dev/null 2>&1
  echo "=== outputs"; du -sh $O; sha256sum $O/*.json $O/ntff/split_block.json 2>/dev/null
  exit $rc
fi
# one NTFF of the fold's 4-layer mHC block at N 1 on core 0 (own process, after the 64-rank phases)
( cd $(mktemp -d) && NEURON_RT_VISIBLE_CORES=0 NEURON_RT_ROOT_COMM_ID=127.0.0.1:64600 timeout 1500 python -m \
    glmflash.neuron.bench.bench_mhc_l64 --profile-one ${PROF_ARM:-fused20_fold} 1 --out $O/prof > $O/prof.log 2>&1 )
echo "profile rc $?"; grep -E "NTFF|summary-json" $O/prof.log | cut -c1-400
echo "=== outputs"; du -sh $O; sha256sum $O/*.json $O/prof/summary.json 2>/dev/null
exit $rc

# C1 plan 7, device job 1 body (--gpus 64): the mHC boundary kernels' post-AR chain (collapse + block norm) on VectorE
# instead of GpSimd (ops/mhc_l64_nki.py "C1 plan 7", GLM_L64_MHC_VEC). scripts/c1p2_l64_probe.py l64 (4 prompts x 72
# greedy ids, prompt 0 twice, ids on every rank, chained + service-loop step at pos ~8700, rank-0 system profile) for
#   A  = today's default (ad06f443: GLM_L64_MHC_VEC=0, _collapse_g + _norm_rows_g on GpSimd)
#   B  = GLM_L64_MHC_VEC=s (bitwise A in the NKI simulator; + a rank-0 NTFF of 2 steps)
#   C  = GLM_L64_MHC_VEC=1 (also the square / sum of squares on VectorE: exact fp32 squares, h within 1 bf16 ulp)
#   A2 = A again (drift check)
#   vibesys-cli submit command <sha> --image harness --gpus 64 --outputs --timeout 240m --plan 7 -- \
#     timeout 12000 bash glmflash/neuron/bench/c1p7_ab_job.sh
R=$PWD; T=$(mktemp -d); cd "$T" || exit 1
export TMPDIR=$T PYTHONDONTWRITEBYTECODE=1
O=${VIBESYS_ARTIFACTS_DIR:-$T/out}; mkdir -p $O
echo "head=$(git -C $R rev-parse HEAD 2>/dev/null) start=$(date +%T) load=$(cat /proc/loadavg)"
CC=$(mktemp -d); mkdir -p $CC/libtorch $CC/nki $CC/nki-trace  # the probes' compile caches (fresh)
PENV="NEURON_LIBTORCH_CACHE_ROOT=$CC/libtorch NKI_COMPILE_CACHE_URL=$CC/nki NKI_TRACE_CACHE_URL=$CC/nki-trace
NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=256 NEURON_LIBTORCH_COMPILATION_TIMEOUT=7200 NEURON_RT_EXEC_TIMEOUT=600"
rc=0
plain() {  # a plain run on core 0 after a device profile (the profiler's driver memory)
  ( cd $(mktemp -d) && NEURON_RT_VISIBLE_CORES=0 PYTHONPATH=$R timeout 300 python -c "import torch; from glmflash.neuron import runtime as rt; print(float((torch.ones(4).to(rt.device()) * 2).sum().cpu()))" ) > /dev/null 2>&1
}
probe() {  # tag comm-port gloo-port timeout env... (PARGS: extra probe args)
  TAG=$1; CP=$2; GP=$3; TO=$4; shift 4
  W=$(mktemp -d); t0=$(date +%s)
  ( cd $W && export HOME=$W PYTHONPATH=$R NEURON_RT_ROOT_COMM_ID=127.0.0.1:$CP && env $PENV "$@" timeout $TO \
      python $R/scripts/c1p2_l64_probe.py l64 --cores 0-63 --route fused --port $GP --out $O/probe_$TAG \
      $PARGS > $O/probe_$TAG.log 2>&1 )
  r=$?; echo "PROBE $TAG ($*) RC=$r wall=$(( $(date +%s) - t0 )) s end=$(date +%T) load=$(cat /proc/loadavg)"
  grep -hE "NTFF|Traceback|Error|error:" $O/probe_$TAG.log | grep -v WARN | cut -c1-600 | tail -6
  plain
  return $r
}
PARGS=""; probe A 64600 30110 2400 GLM_L64_MHC_VEC=0 || rc=1
PARGS="--ntff 1"; probe B 64700 30210 3000 GLM_L64_MHC_VEC=s || rc=1
PARGS=""; probe C 64800 30310 2400 GLM_L64_MHC_VEC=1 || rc=1
PARGS=""; probe A2 64900 30410 2400 GLM_L64_MHC_VEC=0 || rc=1
python - $O <<'PY' || rc=1
import hashlib, json, os, sys
o = sys.argv[1]
arms = {t: json.load(open(f"{o}/probe_{t}/l64.json")) for t in ("A", "B", "C", "A2")
        if os.path.exists(f"{o}/probe_{t}/l64.json")}
a = arms.get("A")
for t, b in arms.items():
    div = None if a is None else [next((j for j, (u, v) in enumerate(zip(p, q)) if u != v), None)
                                  for p, q in zip(a["outputs"], b["outputs"])]
    print("STEPS", t, json.dumps(dict(chained_ms=b["chained_step_ms"], service_ms=b["service_step_ms"],
          det=b["deterministic"], ranks_equal=b["ids_equal_all_ranks"],
          ids_equal_A=None if a is None else b["outputs"] == a["outputs"], first_div_vs_A=div,
          oracle_prefix=[c.get("agree_vs_oracle") for c in b["compare"]],
          outputs_sha256=hashlib.sha256(json.dumps(b["outputs"]).encode()).hexdigest(),
          compile_s=b.get("compile_s"), busy_ms=(b["profile_rank0"] or {}).get("step_device_busy_ms"))))
if a is not None:
    for t in ("B", "C"):
        if t in arms:
            print("SAVING", t, "chained ms vs A:", round(a["chained_step_ms"]["median"] - arms[t]["chained_step_ms"]["median"], 4),
                  "vs A2:", round(arms["A2"]["chained_step_ms"]["median"] - arms[t]["chained_step_ms"]["median"], 4)
                  if "A2" in arms else None)
PY
echo "=== outputs"; du -sh $O; sha256sum $O/*/l64.json 2>/dev/null
exit $rc

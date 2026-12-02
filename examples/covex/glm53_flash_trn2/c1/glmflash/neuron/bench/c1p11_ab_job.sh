# C1 plan 11, device job 1 body (--gpus 64): the batched routed-item chain of the latency-ordered fused R-1 MoE
# kernel (ops/moe_slice_nki.py "C1 plan 11", GLM_L64_MOE_LAT modes b / c; on plan 10's 7677bd72 over 123afd35).
# First the self-test's bitwise arm + isolated cost (c1p3_gather_probe --phase m: shpa, shab, shac vs today's kernel
# on each rank's layer-3 table), then scripts/c1p2_l64_probe.py l64 (4 prompts x 72 greedy ids, prompt 0 twice, ids
# on every rank, chained + service-loop step at pos ~8700, rank-0 system profile) for
#   H  = today's kernel (GLM_L64_MOE_LAT=0: 123afd35's, for the plan 10 + 11 stack delta)
#   A  = GLM_L64_MOE_LAT=shpa (plan 10 mode s: item 0 hoisted, routed items in lock-step pairs)
#   B  = GLM_L64_MOE_LAT=shab (A with the 4 routed items as one batch; + a rank-0 NTFF of 2 steps)
#   C  = GLM_L64_MOE_LAT=shac (two batches of 2: the fallback)
#   A2 = A again (drift check; B / C are read against mean(A, A2))
#   vibesys-cli submit command <sha> --image harness --gpus 64 --outputs --timeout 150m --plan 11 -- \
#     timeout 8400 bash glmflash/neuron/bench/c1p11_ab_job.sh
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
# the self-test's l64_moe latency arm (bitwise) + isolated kernel cost, 64 ranks
( cd $(mktemp -d) && export HOME=$PWD PYTHONPATH=$R NEURON_RT_ROOT_COMM_ID=127.0.0.1:65200 && env $PENV timeout 2400 \
    python -m glmflash.neuron.bench.c1p3_gather_probe --phase m --lat shpa,shab,shac --cores 0-63 \
    --port 30710 --out $O/m > $O/phase_m.log 2>&1 )
r=$?; echo "PHASE m RC=$r end=$(date +%T)"; [ $r -ne 0 ] && rc=1
grep -hE "r0\] M |l64_moe lat|Traceback|Error|error:" $O/phase_m.log | grep -v WARN | cut -c1-900 | tail -12
plain
PARGS=""; probe H 64550 30060 2400 GLM_L64_MOE_LAT=0 || rc=1
PARGS=""; probe A 64600 30110 2400 GLM_L64_MOE_LAT=shpa || rc=1
PARGS="--ntff 1"; probe B 64700 30210 3000 GLM_L64_MOE_LAT=shab || rc=1
PARGS=""; probe C 64800 30310 2400 GLM_L64_MOE_LAT=shac || rc=1
PARGS=""; probe A2 64900 30410 2400 GLM_L64_MOE_LAT=shpa || rc=1
python - $O <<'PY2' || rc=1
import hashlib, json, os, statistics, sys
o = sys.argv[1]
arms = {t: json.load(open(f"{o}/probe_{t}/l64.json")) for t in ("H", "A", "B", "C", "A2")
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
med = {t: b["chained_step_ms"]["median"] for t, b in arms.items()}
svc = {t: b["service_step_ms"]["median"] for t, b in arms.items()}
if "A" in med and "A2" in med:
    ma, ms_ = (med["A"] + med["A2"]) / 2, (svc["A"] + svc["A2"]) / 2
    for t in ("B", "C"):
        if t in med:
            print("SAVING", t, "chained ms vs mean(A, A2):", round(ma - med[t], 4), "vs A:", round(med["A"] - med[t], 4),
                  "vs A2:", round(med["A2"] - med[t], 4), "service ms vs mean(A, A2):", round(ms_ - svc[t], 4))
    if "H" in med:
        print("SAVING A(mean) vs H (plan 10 alone):", round(med["H"] - ma, 4))
        for t in ("B", "C"):
            if t in med:
                print("SAVING stack", t, "vs H:", round(med["H"] - med[t], 4), "service:", round(svc["H"] - svc[t], 4))
PY2
echo "=== outputs"; du -sh $O; sha256sum $O/*/l64.json $O/m/*.json 2>/dev/null
exit $rc

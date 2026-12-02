# C1 plan 4, device job 1 body (--gpus 64): the 1-row decode step as fewer compiled regions (engine/l64.py
# GLM_L64_REGIONS / GLM_L64_FUSE_EH). scripts/c1p2_l64_probe.py l64 (4 prompts x 72 greedy ids, prompt 0 twice, ids
# on every rank, chained + service-loop step at pos ~8700, rank-0 system profile: device ms per launch; compile s per
# region) for
#   A = block (today, 9273b94f: embed, KKK, DKKK x 10, DK, head = 14 launches)
#   B = pair + FUSE_EH (first_KKK, DKKKDKKK x 5, last_DK = 7 launches)
#   C = step + FUSE_EH (one launch per step)
#   D = half + FUSE_EH (2 launches) only if C fails (compile / load / timeout).
# The rest of the decode configuration is the production default (fused20 + fold + MHC_GATHER "ar").
#   vibesys-cli submit command <sha> --image harness --gpus 64 --outputs --timeout 240m --plan 4 -- \
#     timeout 14000 bash glmflash/neuron/bench/l64_regions_ab_job.sh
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
run() {  # tag comm-port gloo-port regions fuse timeout
  W=$(mktemp -d); t0=$(date +%s)
  ( cd $W && GLM_L64_REGIONS=$4 GLM_L64_FUSE_EH=$5 NEURON_RT_ROOT_COMM_ID=127.0.0.1:$2 timeout $6 \
      python $R/scripts/c1p2_l64_probe.py l64 --cores 0-63 --route fused --port $3 --out $O > $O/run_$1.log 2>&1 )
  r=$?; echo "STEP $1 (regions $4 fuse_eh $5) RC=$r wall=$(( $(date +%s) - t0 )) s end=$(date +%T)"
  [ -f $O/l64.json ] && mv $O/l64.json $O/l64_$1.json
  grep -hE "L64 |Traceback|Error|error:" $O/run_$1.log | grep -v WARN | cut -c1-1500 | tail -6
  plain
  return $r
}
run A 64600 30110 block 0 2400 || rc=1
run B 64700 30210 pair 1 3000 || rc=1
run C 64800 30310 step 1 4800 || { rc=1; run D 64850 30360 half 1 3600; }
python - $O <<'PY' || rc=1
import hashlib, json, os, sys
o = sys.argv[1]
arms = {t: json.load(open(f"{o}/l64_{t}.json")) for t in "ABCD" if os.path.exists(f"{o}/l64_{t}.json")}
a = arms.get("A")
for t, b in arms.items():
    ora = [c.get("agree_vs_oracle") for c in b["compare"]]
    ok_ora = a is not None and all((cb.get("agree_vs_oracle") or 0) >= (ca.get("agree_vs_oracle") or 0)
                                   for ca, cb in zip(a["compare"], b["compare"]) if ca.get("agree_vs_oracle") is not None)
    div = None if a is None else [next((j for j, (u, v) in enumerate(zip(p, q)) if u != v), None)
                                  for p, q in zip(a["outputs"], b["outputs"])]
    print("STEPS", t, json.dumps(dict(regions=b.get("regions"), fuse_eh=b.get("fuse_eh"),
          launches=b.get("launch_names"), chained_ms=b["chained_step_ms"], service_ms=b["service_step_ms"],
          det=b["deterministic"], ranks_equal=b["ids_equal_all_ranks"],
          ids_equal_A=None if a is None else b["outputs"] == a["outputs"], first_div_vs_A=div, oracle_prefix=ora,
          oracle_not_worse_than_A=ok_ora,
          outputs_sha256=hashlib.sha256(json.dumps(b["outputs"]).encode()).hexdigest(),
          compile_s_total=b.get("compile_s_total"), compile_s=b.get("compile_s"),
          busy_ms=(b["profile_rank0"] or {}).get("step_device_busy_ms"),
          span_ms=(b["profile_rank0"] or {}).get("step_span_ms"),
          per_launch=(b["profile_rank0"] or {}).get("device_ms_per_launch"))))
PY
echo "=== outputs"; du -sh $O; sha256sum $O/*.json 2>/dev/null
exit $rc

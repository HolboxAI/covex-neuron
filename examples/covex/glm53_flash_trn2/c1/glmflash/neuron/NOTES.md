# Device facts inherited from the Qwen3.8-Flash-Next Trainium2 campaign (seed records/notes.md, verbatim)

Paths refer to the Qwen repository. Same image and runtime here: use `scripts/nrun.sh`, cache /scratch/neuron-cache.
Do not call `.float()` on a device tensor; use `.cpu().float()`.

## TorchNeuron in the image (native "lite" route) — measured 2026-10-24
- No `torch_neuronx` package. The runtime is `libtorch_neuronx_lite` (vllm-neuron 0.29's native route). Device
  `neuron:N` (PrivateUse1); `torch.neuron` exposes only current_device/is_available/synchronize.
- Compile backend: `libtorch_neuronx_lite.compile.native_backend.register()` -> `"neuron_native_lite"`
  (vllm-neuron uses the same; "neuron" is reserved for full torch_neuronx). Eager mode also works (slow: 1024^3 bf16
  matmul 1.3 ms/call).
- Every NEFF loads collectives: set `NEURON_RT_ROOT_COMM_ID` (nrun.sh sets 127.0.0.1:63182) or nrt_load fails NRT_INVALID.
- `torch.neuron.synchronize()` does NOT wait for lite Executor executions; read back one output element instead.
- Runtime queue is small: set `NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS=256` or many back-to-back launches fail
  "Execution Queue Full" (NEURON_RT_ASYNC_EXEC_MAX_INFLIGHT_REQUESTS is ignored now).
- probe_overhead (logs/probe_overhead.json), one LNC2 core, wall clock:
  - trivial graph 0.086 ms/launch pipelined (0.14 ms synced) -> launch floor.
  - 8 chained 2560x2560 linears: one region 0.29/0.49/1.67 ms vs 8 regions 0.73/0.87/2.17 ms at T=1/128/2048
    -> ~0.06-0.07 ms per extra region boundary.
  - compiled GEMM 2048x2560x10240: 129 TFLOP/s; x31040: 147 TFLOP/s (catalog LNC2 peak 158).
  - Implication: engine must launch coarse regions (>= one layer); per-op L1 leaves need a measured launch term and
    an in-region vs standalone calibration.

## Collectives (scripts/probe_collectives.py, 2026-10-24)
- One process per logical core (NEURON_RT_VISIBLE_CORES=<core>, NEURON_RT_NUM_CORES=1), gloo world group,
  `torch.distributed._functional_collectives` inside a compiled region are traced into the NEFF (vllm-neuron does the
  same: gloo PGs, collectives traced, `vllm_neuron/envs.py:get_dist_backend`). `dist.barrier()` fails on PrivateUse1
  hooks; use a CPU all_reduce as barrier. `.float()` on a device tensor eagerly can fail; cast after `.cpu()`.
- Device-time slope (33 vs 1 chained all_reduce in one region, 4 cores of one chip): 12.5 us @16 KB, 63 us @4 MB;
  nccom-test on the same cores: 8.2 us @16 KB, 12 us @256 KB, 41 us @4 MB.
- Wall clock of multi-rank launches is dominated by cross-rank launch skew + host load (k=1 region: 0.06-0.12 ms
  device vs 0.6-2.5 ms wall while other jobs compile). => L1 leaves use NRT device time (`runtime.device_bench`);
  host/launch overhead is modeled separately and measured end-to-end on a quiet host.
- Trn2 refuses some cross-device rank strides (vllm_neuron/parallel/neuron_parallel_state.py: LNC2 refuses strides
  2, 8, 32 across devices; 1, 4, 16 work).

## GDN family findings (2026-10-25, details in (qwen) flashnext/neuron/ops/gdn.md)
- Every nkilib NKI kernel must be called with grid == LNC (2), even non-sharded ones: grid 1 under LNC2 ->
  `[NCC_EVRF066] NKI kernel '...' is configured with LNC=1, but neuronx-cc is using LNC=2`.
  `gdn_block_tkg` asserts grid 1 -> unusable at LNC2.
- Constant tensors (e.g. gdn_cte mask pack) baked into a region can stall neuronx-cc for > 15 min
  (Tensorizer/MaskPropagation); pass them as region inputs.
- In-place state pools: use `pool[idx]` / `pool[idx] = x`, not index_select/index_copy_ (9.4 vs 1.1 ms).
  Read+compute+write of the same pool can degrade to per-element DMA; an NKI HBM->HBM copy (custom call) is
  an effective fusion barrier (`gdn.fusion_barrier`). Indirect DMA in NKI: `ap(..., scalar_offset=<[1,1]
  int32 SBUF>, indirect_dim=0)` (`gdn.pool_gather_nki`).
- Region outputs that are views cannot be `.cpu()`'d (`Expected self.is_contiguous()`); `runtime.rel_err`
  fails on neuron bf16 tensors (`.float()` before `.cpu()`).

## Scratch storage (2026-10-25)
- /dev/md0 = RAID0 over the 4 instance-store NVMe (nvme1-4n1), xfs, mounted at /scratch (7 TB). No fstab entry:
  instance store is wiped on stop/start; recreate with `mdadm --create /dev/md0 --level=0 --raid-devices=4 ...`.
- Checkpoint copy: /scratch/models/Qwen3.8-Flash-Next (tmux `copy-model`, done marker /scratch/copy.done).
  Once copied, nrun.sh should mount /scratch/models as /models (the EBS copy stays as fallback).

## Engine slice findings (step 3, 2026-10-25; details in (qwen) flashnext/neuron/engine/README.md)
- 8-rank SPMD engine (cores 0-7, gloo, in-graph functional collectives) runs the 4-layer slice correctly in every
  region granularity; greedy ids match the truncated fp32 reference 100% (logs/engine/slice_correctness.jsonl).
- **Collective-bearing NEFF launches cost ~1.0-1.5 ms of host time each** (dispatch blocks), vs ~0.08 ms for a
  plain region, independent of how many collectives the region holds (scripts/probe_launch_cc.py,
  logs/engine/probe_launch_cc.jsonl: plain 0.075 ms; 1 all-reduce 1.0/1.5 ms at N=1/512; 2 all-reduces
  0.75/0.86 ms). Device time of a small all-reduce region is 0.2-0.35 ms. Decode steps are therefore host-bound
  (wall 2-4x device) and wall time tracks the number of collective regions, not their bytes.
- **QSA cache_write copied the whole aliased KV pool every call** (`pool.view(...).index_copy_`): decode front
  0.35 ms at 129 blocks -> 1.13 ms at 16384 blocks (~850 GB/s; logs/engine/probe_qsa_pool.log). Fixed in
  ops/qsa.py with a 2-index `pool[blk, off] = v` (flat in pool size, same results). Writes into a view of an
  aliased region input are the pattern to avoid; GDN/PLE pools use `pool[slots] = x` and are fine.
- `ple_ids_gather` (hash + gather fused) fails to compile at decode batch 2..64 ([NCC_ISIS901] SundaISel
  assertion on _xor, also visible in logs/bench/ple*.jsonl); the engine puts `gdn.fusion_barrier` between hash and
  gather at decode (exact, compiles).
- `libtorch_neuronx_lite.compile.native_backend.native_precompile()` traces all regions and compiles them in
  parallel without executing (collectives are not run), but in 8-rank processes it intermittently fails with
  `RuntimeError: posix_spawn failed: Bad address` and then poisons the cache key in-process ("Compilation
  failed for cache key ..."); compile-on-first-call with the cross-process file lock (all ranks wait for the
  winner; set NEURON_LIBTORCH_COMPILATION_TIMEOUT > 600 s) is reliable.
- NRT caps queued executions at 63 per core (NEURON_RT_XU_COMPUTE_MAX_QUEUED_REQUESTS > 63 is clamped);
  long prefill steps of 43 regions hit "Execution Queue Full", so the engine waits every 24 launches.
- A killed `docker run` client leaves the container (and its Neuron cores) running; slice runs are named
  `slice-<port>` (scripts/slice_run.sh) so they can be `docker kill`ed.
- Host wall clock is load-sensitive: other agents' compiles (load avg 40-100) moved the op-granularity decode
  B=1 step from 9 ms to 23-26 ms while device time stayed 6 ms. Calibration rows record host_loadavg and samples.
- Engine vs lane L1 rows at identical per-rank shapes: gdn_prefill/gdn_decode/moe_block match within 0-9%
  (logs/engine/calib_lane_check.md). The lane `qsa_mixer2_*` device rows are 1.8-2.6x too LOW: runtime.device_bench
  groups by model_name (None on the lite route), so a 2-NEFF row is the median over front+back executions, not
  their sum. Use per-launch attribution ((qwen) flashnext/neuron/engine/profile.py) for multi-NEFF rows.
- Composition on the slice (36 rows): step_device = f_g * sum(isolated op rows), f_op 1.10 (in-step collectives
  wait for launch skew), f_mixer 0.94, f_layer 0.88 (each fused boundary saves ~30-40 us of per-NEFF device
  overhead at decode); wall = sum_regions max(device_r, L_r) + ~4 ms with L_coll ~0.9-1.25 ms and L_plain
  ~0.05-0.1 ms, median residual 10-12% on a loaded host.

## device_bench multi-NEFF fix (2026-10-25)
- NRT system-trace `model_name` is None on this runtime, so the old per-NEFF grouping mixed all executions of a
  multi-NEFF call into one group and reported a median, not the sum (qsa_mixer2 rows 1.8-2.6x too low, found by the
  slice agent). runtime.device_bench now attributes by launch order: k = n_exec/iters launches per call, sums each
  call, returns the median over calls. Rows from before the fix are valid only for single-NEFF timed functions.

## Sim L1 findings (2026-10-25, step 4)
- Lite-route NRT traces carry model_name=None for every NEFF, so the old `runtime.device_exec_ms` merged a
  multi-NEFF call's regions (qsa mixer2 bench rows ~2x low); per-launch attribution is required (fixed in runtime).
- libtorch_neuronx_lite caches NKI compiles under HOME but the kernel binary under NKI_COMPILE_CACHE_URL
  (default /var/tmp): containers must keep both persistent or later compiles fail NCC_EVRF059.
- BF16 weights per LNC2 rank: ~24 GB at 16 ranks (EP16, PLE 16 shards) -> does not fit 24 GiB; ~12.5 GB at 32.
- One-core-per-chip all_to_all fails at every size ("Failed to schedule neff execution. status=2").

## Full engine (step 5, 2026-10-25; details in (qwen) flashnext/neuron/engine/README.md)
- **NRT per-execution barrier is the "collective launch cost".** `NEURON_RT_DISABLE_EXECUTION_BARRIER=1` drops the
  host dispatch of a collective-bearing NEFF from ~1.0 ms (8 ranks) / 2.3 ms (32 ranks, world all-reduce) / 3.5 ms
  (several collectives) to 0.10-0.15 ms, with identical results (scripts/probe_groups.py,
  logs/engine/probe_groups{,_nobarrier}.jsonl). The engine launcher sets it by default (FLASHNEXT_EXEC_BARRIER=1
  restores the barrier). The device then absorbs the cross-rank launch skew (world all-reduce device time 0.27 ->
  0.6-0.8 ms in the probe). Consequence: with the barrier off, a rank that reaches a collective first waits inside
  the NEFF; the default 30 s NRT execution timeout kills runs whose ranks finish first-call tracing/compiling at
  different times -> the launcher sets NEURON_RT_EXEC_TIMEOUT=3600.
- **Sub-group collectives work in-graph**: create every TP cell with `dist.new_group` on every rank and register
  the full partition with `libtorch_neuronx_lite.parallel.replica_mesh.register_mesh(pg.group_name, mesh)` (what
  vllm-neuron's NeuronGroupCoordinator does). Non-members get `GroupMember.NON_GROUP_MEMBER` (an int).
- **Compile cache was not persistent**: the lite backend caches under `~/.cache/neuron_libtorch` (HOME=/tmp/nhome
  inside the container, i.e. lost on exit). scripts/slice_run.sh now sets NEURON_LIBTORCH_CACHE_ROOT=/cache/libtorch
  (a host directory) and mounts a shared /var/tmp/nki-intermediate-cache: cached HLO references
  NKI kernel binaries there, and a module compiled from another container fails with `[NCC_EVRF059] Kernel file
  ... does not exist on the host` otherwise.
- `native_precompile` (compile-only, parallel) worked for the 48-layer shapes in a dedicated 32-rank group on cores
  32-63 (engine/precompile.py, 9 shapes in 565 s); NEFFs depend on rank ids, not core ids, so they serve cores 0-31.
- **Slot-reset race**: the per-request slot-zeroing launch (`Engine.new_request`) must be waited on. Without it,
  ~25% of requests got wrong tokens from the first token on (any DP group, nondeterministic; with a trace sync or a
  wait after the reset never; logs/engine/full_test_same*.log). Probable cause: its slot-index input was a temporary.
- Two process groups whose NEURON_RT_ROOT_COMM_ID ports are ~100 apart (63610 / 63720) hung each other at NEFF load
  (`CCOM WARN Timeout waiting for RX ... rx_validation_result`); keep >= 1000 between concurrent groups.
- torch's default intra-op pool in 32 rank processes drove the host load average to ~1500 while loading weights;
  the launcher sets torch.set_num_threads(4) per rank.
- **lm_head gather race (split DP)**: with the TP-group all-gather of the per-shard (max value, index) pairs and the
  combine inside the head region, ~1 in 8 requests intermittently got the runner-up token (all 48 layers' hidden
  states identical across runs, ids different; reproducible run to run, independent of the NRT barrier and of host
  syncs on inputs). Moving gather + combine + world id gather into their own region fixed it (24/24 in 3 repeated
  runs, logs/engine/full_test_dbg*.log). Identical prompts in all DP groups hide cross-group bugs: test with
  different prompts per group.
- neuronx-cc 2.28 `[NCC_IRAC901] ResolveAccessConflict assertion error: parent mismatch!` on the MoE all-to-all
  region when each rank owns a single token (decode B=4 x L=2 rows over 8 TP ranks); the a2a path falls back to the
  all-gather form below 2 rows per rank.
- Block granularity: tracing a 4-layer region takes ~100-200 s per prefill shape and prefill T=2048 compiles in
  ~9-15 min; the compile-only (native_precompile) NEFFs for block granularity were not hit by the later executing
  run (recompiled, 50 min warm-up), while layer-granularity compile-only NEFFs were. Not investigated.

## Tune loop on the engine (2026-10-25, step 8; Sim tools/trn2-tune-loop, doc TUNE_LOOP.md)
- **attn TP4 runs with flags only**: `serve.py --tp 4` (world 32 -> 8 attention-DP groups of one chip each, MoE EP32)
  loaded, compiled and served at block granularity + RS/AG + MTP k=1 with no code change (ops already shard 24 Q
  heads / 4 and replicate the KV head 2x; contiguous 4-core groups are one chip). Per-rank memory fits; MTP k=1
  acceptance 0.66 (same as TP8 runs: the numerics are sane).
- **Block-granularity prefill over 16384 gathered MoE rows does not load**: dp8 x T=2048 (`--max-batch-tokens 4096
  --prefill-buckets 128,512,2048`) compiled (~10 min per shape) but every rank failed `nrt_load` of the prefill
  block NEFF with `Could not load the model status=4 message=Allocation Failure` / `Failed to load collectives for
  model` (logs/engine/serve_tune_blind_w64_chunk4096_r*.log). dp4 x 2048 = 8192 rows loads (w64 block k1). Layer
  granularity at 16384 rows is untested. The Sim's HBM check counts weights + KV only.
- **all_to_all cost depends on the layout**: at dp8 x T=512 (S = 128 rows per rank) the exact-capacity a2a prefill
  forward is 2465 ms vs 1347 ms for all_gather (+1118 ms); at dp4 x T=2048 it was +837 ms. Decode +25 ms (97 vs 73 ms).
- First-use stalls after warm-up are larger at TP4 (step 0: 8-9 s, step 1: 3-4 s, vs 1.2-2.4 s at TP8).

## Device-safety rules for NKI kernels with runtime offsets (GLM round 3, 2026-11-17)
- Round 2's decode-MoE kernel faulted on its first device call ("scatter/gather (indirect memory copy via scalar DGE)
  out-of-bound access", NEFF instructions 41-46), while the NKI CPU simulator and BIRSim ran it correctly; the service
  then sat in collectives until a 60-minute warm-up watchdog. Indirect (runtime-offset) DMAs are bounds-checked at run
  time (`oob_mode.error`), so a wrong offset is a hard NRT fault on device only.
- Use only device-proven forms (Qwen round 12 `moe_active_nki`): read a runtime index from an HBM list with an HWDGE
  `dma_copy` whose `scalar_offset` is an SBUF counter tensor updated by `tensor_scalar`; gather per-expert data from a
  2-D HBM view `[E_L, row]` with `scalar_offset=<[1,1] int32 SBUF>`, `indirect_dim=0` and a two-level pattern whose
  partition step is non-zero and which stays inside one row; replicate data needed on every partition in HBM (or load
  it to partition 0 and `stream_shuffle_broadcast` it) instead of a stride-0 partition pattern; never read SBUF at a
  loop-register offset with a compute instruction. `ops/moe_fp8_nki.py` follows these; its tests check them at trace
  time (`test_moe_fp8.py`) and in the source (`tests/test_round3_static.py`).
- The service runs every new device path once per rank before warm-up (`glmflash/service/selftest.py`, no
  collectives, the rank's own Engine weights) and exits with a distinct code per (test, failure kind), so the protected
  check's "service exited N" names the failing path within minutes; `GLM_WARMUP_STALL_S` defaults to 1200 s.
- In the NKI CPU simulator a DMA source tensor exposes its access pattern: `get_pattern()`, `offset`, `_scalar_offset`,
  `_vector_offset`, `_indirect_dim`, `_indirect_stride`, `_storage_shape`, `buffer` (used by the trace-time check).

## NKI compile / hardware rules found by the round-4 kernels (GLM round 4, 2026-11-17; CPU-side, neuronx-cc + BIRSim)
- **`fori_loop` iterations do not overlap.** The compiled engine streams contain `Block1_LoopBody_1-barrier0/1` on every
  engine and a `-drain` on Pool: each iteration ends with a barrier and a DMA drain. Loads for iteration j+1 issued in
  iteration j+1 therefore never overlap iteration j's compute (round 3's decode-MoE kernel: ~2x its weight stream per
  expert). Prefetch explicitly inside the body (`ops/moe_fp8_nki.py`: item j+1's gate|up weights stream into each block
  row as soon as item j's matmuls release it).
- **A PSUM tile written both before and inside a `fori_loop`** makes neuronx-cc fail with `[NCC_IBIR092] Live-in/Live-out
  MemoryLocation ... not allocated to MemoryType: DRAM`; give the prologue its own PSUM tile (SBUF tiles live across the
  loop are fine).
- **No tensor-tensor `nl.divide` on the engines**: the NKI CPU simulator accepts it, BIR verification rejects it
  (`TensorTensorArithOp ... s3s3d3_tt_valid_op`). Use `nisa.reciprocal` (VectorE, fp32) and a multiply. `tensor_scalar`
  accepts a unary op (rsqrt, reciprocal) only as op0 (operand0 0); ALU rsqrt runs on GpSimd only.
- **ScalarE activation tables are approximate** (NKI ISA table, trn2): rsqrt ~40000 ULP (~5e-3 relative: not for a norm
  factor), reciprocal / exp 400 ULP, sigmoid 40, silu 32. Fused mHC uses the fp32 ALUs for rsqrt / reciprocal.
- **Do not reshape a tile with one partition** (e.g. [N, ...] coefficient tiles at N = 1): the reshape produces a
  partition step of 0 and BIR verification fails (`Argument access pattern illegal partition step`); allocate small
  tiles in their final shape and slice them.
- `nisa.tensor_reduce` reduces only the trailing free axes; reduce another axis through a permuted view
  (`t.permute((0, 2, 1))`).
- TensorE transposes are bit-accurate on trn2 (bf16 in, bf16 PSUM out); one-hot bf16 matmuls into fp32 PSUM select
  values exactly. For exact fp32 broadcasts / partition sums without relying on fp32 matmul precision, split fp32 into
  three bf16 parts (x1 + x2 + x3 == x) and sum them in PSUM (`ops/mhc_nki.py`).
- The NKI CPU simulator does not catch any of the above: every new kernel test compiles to a NEFF and runs BIRSim
  (`test_moe_fp8.py` (d), `test_mhc_nki.py` (c)).

## NKI compile rules and a static per-item model found by the round-7 kernel (GLM round 7, 2026-11-18; CPU-side)
- **The `nc_matmul` stationary takes ONE free dimension.** A [128, 8, 16] view (16 contiguous columns of each of 8
  blocks) passes the NKI CPU simulator but fails BIR verification: `RHS AP can only have one free dimension` (Matmult
  input 1, AP [[1024,128],[128,8],[1,16]]); the NKI doc's "up to three free dimensions" holds for moving / dst only. A
  single strided free dim is accepted: `w.ap(pattern=[[row, 128], [8, 128]], offset=t)` (every 8th column) compiles
  with no inserted copy (COPY / CAST counts equal round 4's), and the perf-sim issues it at the same 72 ns interval as a
  contiguous stationary (micro-kernel probe). Interleave blocks by stride, not by 2-level views.
- **`nisa.tensor_scalar(..., engine=nisa.engine.gpsimd)` (two-op form, fp32 SBUF) fails ISA validation**:
  `[NCC_IINAR001] ISA validation failed: inst failed assertion check: 'opcode_engine_check'` (TensorScalarArithOp on
  Pool0). GpSimd `tensor_tensor` and `memset` compile. The simulator accepts all three.
- **neuronx-cc perf-sim gives a per-item engine table without a device.** `CompileOptions.neuronx_cc_backend_opts=
  ("--enable-perf-sim",)` (i.e. `--internal-backend-options=--enable-perf-sim`) writes
  `perf_sim.nc0{0,1}_sg00.sg0000.Block1_LoopBody_1.json` (one `fori_loop` iteration = one work item) with every
  instruction's engine, opcode, start, duration, access patterns and source line (`Block1*.json` for the prologue /
  epilogue). `test_moe_fp8.py` (d) records it per case. Opcode names there: `TensorScalarPtr` = VectorE tensor_scalar /
  scalar_tensor_tensor with a [P, 1] operand, `Matmult` = LDWEIGHTS + MATMUL; in `nc00/sg00/instruction_stats.txt`
  `UNKNOWN(0x9d)` is scalar_tensor_tensor and `UNKNOWN(0xd4)` the DMA trigger. The model lists all HWDGE triggers in one
  serial queue (~0.77 us per 128 KB refill, ~1.84 us per 512 KB down block). Calibration on round 4's kernel: modeled
  96.9 / 138.9 us per item at M 32 / 64 against ~75-80 / ~95-100 us measured in the engine; its GpSimd adds are modeled
  at ~1.9-2.7 us each against ~1 us on device (round-6 profile), so read it as a relative, pessimistic-on-GpSimd model.
- `scalar_tensor_tensor(dst=acc, data=psum, op0=multiply, operand0=col[P, 1], op1=add, operand1=acc)` is the same fp32
  multiply then add as round 4's VectorE multiply + GpSimd add: simulator and BIRSim results are bitwise round 4's.

## NKI compile / hardware rules found by the round-8 kernel (GLM round 8, 2026-11-18; CPU-side, neuronx-cc + BIRSim)
- **Several matmul accumulation groups in one PSUM tile need compiler-inferred flags.** With explicit
  `accumulate=(c > 0)` on sub-region destinations of ONE PSUM `nl.ndarray` (e.g. 16 groups of [128, 8] fp32, 4 matmuls
  each, issued group after group or interleaved), BIRSim returns correct values for the last group only; the NKI CPU
  simulator accepts it. The same program with `accumulate=None` (the compiler infers first-write / accumulate) is
  correct, as are one PSUM tile per group with explicit flags (nkilib's mla_decode_attention form) and one single
  `accumulate=False` matmul per region (rounds 4 / 7). `ops/dsa_decode_nki.py` leaves the flags to the compiler on its
  two multi-group tiles (per-row logits, denominators) and keeps explicit flags on single-group tiles.
- **Vector-offset (gather) DMAs are software-DGE only.** `nisa.dma_copy(..., dge_mode=hwdge)` with a `vector_offset`
  fails at trace time ("dma_copy_indirect only supports SWDGE, got dge_mode=dge_mode.hwdge"); moe_cte's default form
  (no `dge_mode`) compiles to the GpSimd-generated `qPoolDynamic` queue. Scalar-offset reads stay on HWDGE.
- **BIRSim aborts on nkilib `find_nonzero_indices`** (`[NCC_ISIM019] Uninitialized read` at find_nonzero_indices.py:516:
  its TensorE transpose reads the unwritten columns of a 16-strided staging tile, whose rows nonzero_with_count never
  consumes). It compiles to a NEFF; check its values under the NKI simulator (`test_dsa_decode_nki.py` (a) / (f)).
- fp32 TensorE transposes (`nc_transpose` of an fp32 [128, n] tile into fp32 PSUM) compile and are exact in BIRSim; the
  kernel uses them only for the softmax max, where any consistent shift is exact math.
- BIRSim is the CPU-side gate that caught the PSUM rule above: run every new kernel through NEFF + BIRSim against an
  fp32 reference (here `test_dsa_decode_nki.py` (f)), not only the simulator.

## NKI compile / hardware rules found by the round-9 KDA prefill kernel (GLM round 9, 2026-11-18; CPU-side)
- **GpSimd must not consume the SBUF copy of a PSUM tile.** The NKI compiler forwards a plain PSUM -> SBUF
  `tensor_copy` into its consumer; a GpSimd `tensor_tensor` reading such a copy failed neuronx-cc with
  `[NCC_IBFD004] non-PSUM engine accesses PSUM memloc` (GpSimd cannot access PSUM). The NKI simulator accepts it. Keep
  GpSimd on tiles computed by an instruction that is not a plain copy (or move the op to VectorE).
- **GpSimd `tensor_scalar` with `nl.minimum` (one-op form) fails ISA validation** (`[NCC_IINAR001] ... 'opcode_engine_check'`),
  like round 7's two-op form; the one-op `nl.rsqrt` form (round 4) is the only GpSimd tensor_scalar the kernels use.
  GpSimd `tensor_tensor` (multiply / subtract, SBUF operands, free-axis broadcasts) compiles and matches BIRSim.
- **The default NKI -> NEFF flow keeps program order on every engine.** `CompileKernel._compile_opts()` (the path
  `wrap_nki` kernels take, also inside the lite runtime) applies `disable_backend_optimizations()`
  (`enable-instruction-scheduling=false`, `enable-linear-scan-allocation=false`) unless `NKI_COMPILE_MODE` is set.
  Unrolled loop iterations therefore overlap only as far as the program interleaves their instructions: in the round-9
  kernel's perf-sim every 64-token chunk ran after the previous one finished (~32 us each), with every engine idle
  ~35-70 % of the span. Software-pipeline explicitly (emit iteration i+1's independent work between iteration i's
  dependent steps) to get overlap; DMA loads of later iterations do run ahead.
- fp32 TensorE transposes (`nc_transpose`, fp32 in, fp32 PSUM) and fp32 `nc_matmul` (fp32 stationary and moving) compile
  and match the NKI simulator in BIRSim (round-9 kernel: z within 7e-5, the fp32 state within 6e-7 after 32 chunks).
- `tensor_tensor_scan` over a [P, G, 64] tile scans the flattened free axis; `data0 = 0` at each segment's first column
  (op0 multiply, op1 add, initial 0) restarts the running sum per segment (per head), in one instruction.
- 0/1 masks with block structure (e.g. "row block 2m, column block 2m+1" at block size bs) are not affine in the
  partition index, so one affine_select cannot build them; E O^T over 0/1 bf16 indicator tiles (two affine_selects
  each) on TensorE builds them exactly (integer sums in fp32 PSUM), once per kernel.
- perf-sim cost model (neuronx-cc 2.28, trn2): every matmul / transpose ~165 ns + ~0.42 ns per moving column,
  independent of fp32 vs bf16 (fp32 is 4x slower per column on the device: read fp32-heavy TensorE time as a lower
  bound); VectorE ~160 ns + ~1 ns per element per partition, so a [64, n] tile costs as much as a [128, n] one.

## The numerical reference of an NKI port is the compiled torch path (GLM round 10, 2026-11-18; Tick 10 on device)
- **neuronx-cc drops the bf16 rounding of a GEMM output that is upcast at once.** `F.linear(a_bf16, w_bf16).float()`
  reads as a bf16 rounding of the product (CPU torch performs it), but the compiled region keeps the fp32 product: the
  device KDA torch block matched the CPU math with its gate products `f_b(f_a)`, `g_b(g_a)` in fp32 (state rel 3.3e-6),
  not the source's bf16 rounding (4.3e-4). Round 9's NKI kernel followed the source text, rounded both products to
  bf16 and doubled the long-context passkey misses (15 / 128 against 7 / 128), enough to flip the evaluator's
  0.81-logit isolation prompt. Round 10 keeps both tiles fp32 (`ops/kda_prefill_nki.py`, `gpb` / `gbb`).
- Port against the compiled path: read which casts the compiled region keeps (Tick 10's
  `campaigns/glm8k1k/round10/tick10/kda_torch_semantics.py` compares the device block with CPU variants that differ
  only in where a GEMM output is rounded), and give every new kernel a startup case that runs it and the compiled torch
  block on device on the same inputs (`selftest` kda_vs_torch). On CPU, stand in for the compiled block with the
  variant the device matched (`glmflash/neuron/tests/kda_compiled_torch.py`).
- Size such a case's inputs so the wrong variant misses the limit by a margin on every shard: on real-scale rows the
  bf16-vs-fp32 gate difference was only 0.5-2.4x the state limit (1e-4); rows x5 give 6.2-24x. A bf16-rounded output
  of the compared block (here the o_proj partial) caps how far a sub-ulp perturbation shows in it (~2x the 1.5e-3
  limit at any input scale): carry the discrimination on an fp32 output (the state).

## NKI rules and facts found by the round-11 KDA decode kernel (GLM round 11, 2026-11-18; CPU-side: simulator, BIRSim)
- **A PSUM tile reused for a later group of matmuls ACCUMULATES onto the earlier group when the flags are inferred.**
  With rotating, preallocated PSUM tiles (`[nl.ndarray(..., buffer=nl.psum) for _ in range(2)]`) and `accumulate=None`,
  row b + 2 of the decode kernel added its products onto row b's (the NKI CPU simulator: rows 0-1 exact, every later row
  ~100 % wrong). Allocate a fresh PSUM tile per matmul group (`nl.ndarray` inside the per-row function; the allocator
  reuses the banks) and leave the flags to the compiler (round 8's multi-group rule); SBUF tiles can rotate freely.
- **Single-partition matmul operands start on a quadrant boundary.** An operand of 1..32 partitions must start at
  partition 0 / 32 / 64 / 96 (the start-partition rule of the arch guide), so `x[n:n + 1, :]` of a transposed
  `[N, 128]` tile is not a legal K = 1 operand for n not in {0, 32, 64, 96}. To put four per-head rows where K = 1
  matmuls can use them, write the four columns into a zero-padded `[128, 128]` tile at columns 32 h and transpose it once
  (row h lands on partition 32 h; the zero rows are free). `ops/kda_decode_nki.py` does this for u and k.
- **Vector-matrix products: the matrix is the stationary.** `S^T [m_u, m_o]` with S `[128 k, 128 v]` fp32 as the
  stationary (fast weight load) and the two vectors as the moving `[128, 2]` costs one weight load + a 2-column matmul
  (MM_INIT_LATENCY-bound) instead of a 128-column fp32 moving pass (4 cycles per column), and leaves the results as
  columns over v on the partitions, where every row's u / o arithmetic is one batched VectorE instruction.
- **The perf-sim merges the HWDGE trigger queues.** DMAs issued with `engine=nisa.engine.sync` and `engine=
  nisa.engine.scalar` both appear on one serial `SyncDMA0` track (~0.6 us per 64 KiB, ~1.3 us per 256 KiB), so a
  DMA-heavy kernel's span is DMA-paced in the model whatever the queue split. The compiler also placed static stores of
  the default `dma_copy` form at the END of that queue even when the program issues them early (the round-11 new-conv
  stores ran last); an explicit `dge_mode=hwdge, engine=` moves them, but no device-proven kernel issues a static DMA
  that way, so the round-11 kernel keeps the default form for every static DMA (HWDGE only on its scalar-offset reads).
- **CPU harness of a region that writes its inputs: `.to("cpu")` does not copy.** A self-test region that writes the
  pools in place (`pool[slots] = new`) mutates the host tensors in the CPU emulation, so the next region would see the
  first one's writes; pass `tensor.to(dev, copy=True)` (on device `.to` copies anyway).
- **One decode step separates bf16 from fp32 gate products less than a prefill chunk.** On the self-test inputs (layer
  4, every tp-8 shard) the state moves by 1.5-2.7x the 1e-4 limit at input rows x1 and saturates at ~5-8x by x10 (the
  2048-token prefill reached ~24x): the step touches the state only through e^g and u. The decode case ships rows x10.

## Round 13 (GLM, 2026-11-19): deterministic MoE placement, fp32 cross-rank sums, prefill chunk 4096 (CPU-side)
- **Expert placement without replicas keeps round 11's shapes.** The shipped table (`ops/moe_placement.json`, a byte
  copy of Tick 13's `placement_r13.json`) gives each EP rank 9 experts per MoE layer; the per-rank placement enters the
  graph only as a `slot_ids` [9] fp32 tensor (one graph for all ranks), and the slot mapping is one fp32 compare +
  `where` (exact: the top-8 ids of a row are distinct). Round 12's 10-slot replica path was nondeterministic on device;
  no kernel shape changes here. A CPU replay of the evaluator-seed routing dump through every rank's production mapping
  reproduces the table's statistics exactly (max active experts per rank 5.833 / 7.063 at M 32 / 64; contiguous 6.335 /
  7.529).
- **fp32 partials at the source cost no cast op.** `.float()` directly after the producing F.linear (shared expert /
  dense FFN shard, KDA `_output`, the NKI prefill and decode blocks, DSA's o_proj) is compiled by neuronx-cc as an fp32
  GEMM output (Tick 10's rule); the routed MoE partial is fp32 already, so routed + shared needs no final cast. Casting
  around a collective instead (Tick 12's diagnostic) cost +2.0 ms per 8-row decode step. The embedding's reduce-scatter
  stays bf16 (one nonzero shard per token: the sum is exact).
- **The fused hc_post takes an fp32 y with one change.** `hc_post_tkg` allocates its y tile in y's dtype: the static DMA
  pattern is in elements, the fp32 tensor_tensor FMAs are unchanged, and the output keeps its one bf16 rounding; the
  simulator and neuronx-cc + BIRSim give bitwise `hc_post_torch` with an fp32 y (`test_mhc_nki.py`).
- **CPU check of the engine's region bodies.** With `engine._rs` replaced by a recorder (a one-rank group: the
  reduce-scatter of one partial is the partial) and `_ag` by the identity, the unchanged region bodies run on CPU with
  real layer shards and the fused mHC / KDA / DSA kernels under the NKI simulator (`tests/test_round13_static.py`):
  every FFN / KDA / DSA reduce-scatter input is fp32 at decode and prefill sizes.
- **Determinism self-test.** After warm-up and before the cap probe, every rank runs the same 4096-token chunk into
  slots 1..16 of every group (16 prefill steps) and the same decode step at B 16 / B 8 (pos 4096, distinct tokens)
  twice from identical states, restored by re-prefilling the slots (the DSA caches below pos 4096 equal the prefill's;
  the step rewrites pos 4096 before it reads it, so only the KDA states needed restoring; re-prefilling restores both).
  The step's outputs are the rank's final streams (`StepHandle.streams`: a reference, no copy or sync in serving) and
  the ids; the local verdicts are summed over the replica's gloo world (`worker.replica_failures`), so one
  nondeterministic rank fails every rank with the case's code (48-56). ~48 prefill + 4 decode steps (~1.5 min on device
  at ~1.7 s per 4096-token prefill step).

## Round 14 (GLM, 2026-11-19): the DSA decode front in NKI (CPU-side: simulator, neuronx-cc + BIRSim, perf-sim)
- **`nonzero_with_count` writes only partitions 0, 16, ..., 112** (one row per GpSimd core) and leaves every other
  partition of its destination untouched: zero the destination first when a later instruction (here 4 fp32 transposes of
  the first 512 entries) reads whole partitions (BIRSim flags the uninitialized rows otherwise, as with nkilib's own
  staging tile in round 8). Its input row must sit on partition 16 r in index order: a 0 / 1 mask in column 16 r of a
  [128, n, 128] bf16 tile, n bf16 TensorE transposes and one PSUM eviction into an fp32 tile (the eviction may write a
  permuted view: `x.reshape((P, 128, NT))[:, :, t0:t1].permute((0, 2, 1))`). perf-sim models the instruction at ~0.1 us.
- **An exact radix select over fp32 keys without integer arithmetic.** With the running key L XOR'ed into its fp32 image
  (L = key ^ (sign ? 0x7FFFFFFF : 0); 0 or -1 after the sign pass), every candidate's image is `L ^ (c << sh)` because
  the candidate bits are disjoint from L's set bits, and the update is `L ^= digit << sh`: only xor / shifts on int32
  tiles and `.view(f32)` bitcasts, no arithmetic on keys (`nki.api.shared`: arithmetic ALU ops and int <-> int
  conversions go through fp32, exact only below 2^24). `iota` of small ints + `left_shift` builds the candidate offsets;
  `tensor_reduce(add)` into an int32 dst gives the digit (small counts). Rows with too few finite values may compare
  against NaN images; their result is overridden.
- **Broadcast operands on both sides of a tensor_tensor** (stride-0 free dims on data1 and data2: [128, Bp, T, NT] from
  vals [128, Bp, 1 -> T, NT] and thresholds [128, Bp, T, 1 -> NT]) compile and match the simulator in BIRSim.
- **perf-sim: GpSimd `tensor_tensor` is ~10x VectorE** ([128, 512] fp32 multiply 4.9 us vs ~0.55 us), so the first front
  draft was GpSimd-bound in its score epilogue; it runs on VectorE (the round-7 note: GpSimd ops are modeled pessimistic,
  but ~1 us on device is still slower). fp32 TensorE transposes ([128, 128]) and fp32 matmuls (stationary [128, 128],
  moving [128, 32]) issue every ~0.12 / ~0.08 us; a radix pass at 4-8 rows per program is ~2.1-2.4 us, half of it the
  fixed cost of its 8 dependent instructions (compare, count, ones matmul, >= 512, digit, shift, xor, thresholds), so 3
  key bits per pass win at 4 rows and 2 bits at 8 (`RADIX_BITS`). The modeled HWDGE track runs a 590 KiB pk half-row read
  in ~3.3 us (~2 us apart when queued): a 16-row front is pk-read-bound until ~37 us.
- **`wrap_nki` static kwargs** (`n_pools=`, `debug=`) are compile-time constants; a static flag can add kernel outputs
  (the debug scores / selection), the production call returns three.
- **The numerical reference is the compiled block (round 10's rule), operand by operand.** The front takes the exact
  fp32 tensor `scores` feeds its matmul (`dsa.score_operands`), so whatever the compiler keeps for q_idx both fronts see;
  the self-test logs which CPU variant (fp32 / bf16-rounded q_idx) the device's torch scores are closer to. NKI vs torch
  scores differ by <= 2.3e-7 rel per row (the head sum's order); selections can only differ at near ties, which the
  startup case avoids by re-seeding on the torch block's own scores (gap < 1e-5 of the row max: ~1 re-seed per 2-4
  cases on CPU).

## Round 15 (GLM, 2026-11-19): the prefill FP8 MoE kernel (CPU-side: simulator, neuronx-cc + BIRSim, perf-sim)
- **A vector-offset DMA skips a -1 pad only if row -1 lies outside the tensor.** The out-of-bound check of an indirect
  DMA is on the final address within the whole HBM tensor, not on the index: with one scratch tensor [3M, I] and a
  static plane offset `plane * M * I`, a -1 id of plane 1 or 2 addressed the previous plane's last row (valid memory),
  so `oob_mode.skip` wrote the pad row's garbage there and slot s + 1 overwrote slot s's h of row M - 1 (the NKI
  simulator reproduces it; small CPU tests at M 1 / 127 / 129 / 1025 caught it, larger random ones mostly did not: the
  last row must be routed to the earlier slot). Give every indexed array its own tensor and use static offsets on
  indirect DMAs only as column offsets inside a row (`ops/moe_fp8_prefill_nki.py`: three h planes, `p * H/2` / `p * I/2`
  column offsets, row offsets never).
- **SBUF budget: the compiler reserves 16 KiB per partition for dynamic-DMA scratch** (`--dynamic-dma-scratch-size-per-
  partition=16384` in the neuronx-cc log), so a kernel has ~176 KiB of the 192 KiB; the prefill kernel's static
  allocation (a 128 KiB BF16 weight panel + rings and tiles) is exactly that and M-independent (every row count compiles
  with the same allocation). No spills (`LayerSpill: To Spill 0`).
- **`nki.jit(mode="trace")` is deprecated and its mode ignored** in this NKI (a DeprecationWarning): the inherited
  vLLM-Neuron wrapper's `nki.jit(mode="trace")(f)` is `nki.jit(f)`; nkilib's `find_nonzero_indices` / `indexed_flatten`
  are wrapped `nki.jit()(f)` exactly as before, so their NEFFs are the device-proven ones.
- **36 sequential single-level `fori_loop`s in one kernel compile** (one `register_alloc` + `register_load` per loop,
  each bound loaded from its own [1, 1] SBUF tile right before the loop; PSUM tiles allocated inside each body) and run
  under the simulator and BIRSim, including zero-trip loops and `core_barrier`s between loops (run 01's candidate ran
  5 such loops, zero-trip ones included, on device).
- **perf-sim costs** (neuronx-cc 2.28, trn2): VectorE `tensor_tensor` fp8 x fp32 (stride-0 broadcast) -> bf16, 1024
  elements per partition: 690 ns; ScalarE `activation` copy x per-partition scale on a 128-element block: 278-384 ns
  (fixed cost dominated: 8 blocks per VectorE instruction are ~4x cheaper per block); 512-wide bf16 matmuls: ~0.26 us
  each in a dense sequence (TensorE union 39.6 us for 128 matmuls + 32 transposes); static [128 x 1 KB] weight DMAs
  modeled at ~127 GB/s on one track (Tick 15 measured ~287 GB/s for static descriptors on device).
- `local_affinities` (one fp32 compare per top-k column) on device is the prefill slot mapping; the self-test's
  `moe_prefill_router` case requires its output to equal the plain-Python table mapping bit for bit (as the decode
  cases do for `local_affinities_dense`).

## Round 16 (GLM, 2026-11-19): the prefill FP8 MoE kernel with a sliced 32 KiB panel (CPU-side: simulator, neuronx-cc + BIRSim, perf-sim, device-free region compiles)
- **A standalone NEFF build does not see a production region; compile the region itself, device-free.**
  `scripts/region_compile_gate.py` runs the lite native backend (dynamo -> AOTAutograd -> StableHLO -> neuronx-cc, trn2,
  LNC2) on `meta` tensors under `compile_only(CompileOptions(target="trn2", logical_nc="2"))`, `lite_compile_only()` and
  `native_backend.native_precompile()` with NEURON_RT_FAKE_INSTANCE_TYPE set: no NRT, no device tensor, every cache /
  temp / debug dir under /tmp (the image's TORCH_NEURONX_NEFF_CACHE_DIR, NKI_TRACE_CACHE_URL, TMPDIR etc. point at
  /opt/... and are overridden). It reproduced round 15's device failures exactly (the self-test region's [NCC_IGCA040]
  at the same instruction id as the device log), in 25-45 s per FFN region and ~3-4 min per prefill layer region on 4
  vCPUs. The layer bodies take rank 0's real shards moved to `meta` and shape-keeping stand-ins for `_ag` (repeat) /
  `_rs` (slice); the retained code's KDA layer region compiles there.
- **neuronx-cc's SBUF spill report needs a debug-level log**: NEURON_CC_FLAGS=--logfile-verbose=debug writes
  `[SB_Allocator]: SB spills = N tensors` per NeuronCore, `LayerSpill: To Spill N` and `Allocating <memloc> to
  [lo,hi)x[p0,p1)` for every placement (~0.1-0.5 GB per region). Spills of an NKI kernel's memlocs carry its instruction
  id (`inst__I-N-0:_mem_..._SpillSave` / `_Reload`); a big XLA region spills hundreds of its own tensors routinely (the
  retained KDA prefill layer region: 671 / 628), which is not a kernel problem.
- **Write every tile a dynamic loop reads before the first loop that may run zero times.** The prefill kernel's row
  loops read the panel / x^T / h^T that only the weight loops (trip count 0 or 1) write; the coloring allocator then
  treats those reads as reaching the kernel's entry and keeps the tiles live from the START OF THE ENCLOSING REGION. In
  the FFN region that cost nothing visible; in the KDA prefill layer region the 32 KiB panel sat under the attention
  kernels' buffers (every other kernel's SBUF moved above it) and the kernel's scale tile could not be placed:
  [NCC_IGCA040] at the `nc_stream_shuffle` (round 15's kernel had ~140 KiB of such tiles, a likely reason it failed even
  in the FFN region; not separately tested). One full `memset` of those tiles before the loops fixes it (the layer
  region then compiles with fewer SB spills than the retained code's and no kernel memloc spilled). Tiles written and
  read inside one body need nothing; tiles memset for finite pad rows (rows, h rows, old) were already bounded.
- **The coloring allocator can place a tile on the bytes of a loop-carried tile written earlier in the same body.** x^T
  for the next 128-row tile is written at the end of iteration j and read by iteration j+1's matmuls; the [128, 1] int32
  offset tile of the h scatter, written after it, was placed on x^T's bytes (BIRSim [NCC_ISIM019] uninitialized read,
  only at H 4096 and only when an expert has >= 2 tiles: M 300 "partial" passed, M 300 "hot" failed). Round 15's kernel
  had the same order and passed BIRSim (a different placement). Write a loop-carried tile LAST in its body, and run
  BIRSim on multi-tile routings at the production H. Both flows run the same walrus allocator (`--allocator coloring
  --policy 3 -O2`), so the standalone BIRSim is the check for the region too (BIRSim inside the region flow wants the
  region's inputs as value_inputN.npy in neuronx-cc's temporary program dir).
- **Slicing a resident panel costs TensorE re-transposes, not bytes.** With gate|up in four 256-column I-slices every
  tile's x is gathered and transposed four times (32 bf16 transposes per slice-tile): perf-sim per slice-tile GU 14.9 us
  (TensorE 12.8: 32 matmuls of 512 + 32 transposes), DN 13.0 us; per expert and program 4 x GUw 20.1 + 2 x DNw 17.3 us
  of weight phases; per call 2.3 ms at M 4096 and 5.4 ms at M 16384 on a critical-rank routing (round 15's 128 KiB
  panel: 1.95 / 4.27 ms modeled), against cte_hybrid's measured 5.9 / 11.97 ms. An HBM x^T cache would remove the
  re-transposes but needs runtime-offset writes (not device-proven).

## Round 17 (GLM, 2026-11-20): the fused KDA decode kernel and the mHC block boundary (CPU-side: simulator, neuronx-cc + BIRSim, perf-sim, device-free region compiles)
- **A decode projection streamed in-kernel needs the weight tile as the stationary to come out channel-major.** With
  the load-time layout `w_in_t[p, t, k, 128 kt + n]` (each partition's 32 k-tiles of a 128-column n-tile contiguous,
  8 KiB) one `[128 x 8 KiB]` DMA per tile feeds 32 matmuls (stationary `[128 k, 128 n]`, moving x^T `[128 k, B]`, fp32
  PSUM in k order), and the result `[128 n, B]` is already the conv window's channel-major tap and the gate operand;
  the token-major orientation (x^T stationary, 512-column weight moving: nkilib qkv_tkg's) would need transposes back
  for every q / k / v / f_a / g_a column. o_proj the other way round: z `[128 ch, B]` stationary, o_proj^T `[128 ch,
  512 out]` moving, so the partial comes out token-major for its store.
- **`nl.program_id(0)` is a Python int per program in both the NKI simulator and the neuronx-cc flow** (`CompileKernel`
  traces each LNC program separately): program-specific branches (`if s % nprog != pid`) and free-dim indexing with the
  program id are fine.
- **A fixed-size weight ring can stage the activations too.** x `[B, 4096]` is staged in the ring's last slot for its
  bit-exact transposes before that slot's first tile; the o_proj^T heads refill the slots the last in-projection tiles
  release. Every ring DMA is issued in program order right after the matmuls that free its slot, so no trigger waits
  on a later instruction of its own engine.
- **A rotating row ring needs its refills placed after the consumer in program order.** The states sit in an 8-row
  ring; row b >= 8's scalar-offset read is issued right after row b - 8's store (SP queue). A refill issued early on the
  ACT queue would block ScalarE behind a DMA that waits for ScalarE's own later work (deadlock); the SP queue only
  blocks other SP triggers.
- **The in-projection's fp32 accumulation order shows as > 1 ulp differences near zero.** Kernel (32 PSUM-accumulated
  k-tiles) vs a CPU GEMM: ~0.01-0.03 % of yin's elements differ, by up to 20 ulps where the sum cancels; every excess
  beyond 1 ulp is < 2^-27.5 sum_k |x_k w_k|. A per-element check must allow for that (`selftest.inproj_check`: 1 ulp +
  2^-16 sum|x w|), or it fails correct kernels.
- **perf-sim prices a short-moving matmul at ~0.17 us** (device ~27 ns, round 8): the fused kernel's 480 in-projection
  matmuls dominate its modeled span (B 16: ~133 us), and its DMA track lists the default-form static DMAs as SWDGE and
  serializes them with the HWDGE reads. Read the span as a TensorE-pessimistic model; the device estimate in kda.md is
  built from DMA bytes and device rates.
- **The round-4 mHC kernels refactored into helpers keep their instruction streams.** Traced per program thread under
  the simulator (the simulator runs the two programs concurrently: compare per-thread sequences, not the interleaved
  log), hc_pre_tkg / hc_post_tkg emit the same instructions with the same operands as before; the fused kernels call
  the same helpers, so their coefficients and streams are bitwise the unfused kernels'.
- **Region compiles stay small at decode.** The decode layer regions with the fused kernels compile device-free in
  11-35 s with 0 SB spills, 0 kernel spills, 0 layer spills (`scripts/region_compile_gate.py`, round 16's gate with the
  decode and self-test regions added).
- **The gate's debug log level is not neutral for every region.** With NEURON_CC_FLAGS=--logfile-verbose=debug (the
  gate's default, for the SBUF spill report) the torch KDA decode block (impl "torch", gathering `pool[slots]`: round
  11's self-test reference, compiled and run on device in rounds 11-16, and round 17's reference from yin) fails
  neuronx-cc with `[NCC_IMGN901] MacroGeneration assertion error`; without the flag the same regions compile. Gate such
  regions with `--cc-flags ""` (a compile check without the spill report); every region holding a new kernel compiles
  with the debug log.

## Round 18 (GLM, 2026-11-20): rounds 16 + 17 merged; the prefill FP8 MoE kernel restructured from an on-device profile (device: NRT device time, NTFF device profiles; CPU: simulator, device-free region compiles)

First round with on-device measurement by the implementer (SUPERVISOR_GUIDANCE-20261120). Facts found on the device:

- **A `nl.fori_loop` iteration ends with an engine barrier and a DMA drain.**
  - Per iteration, the critical path is the whole chain: tok read -> gather -> transposes -> evacuation -> scatter ->
    barrier. TensorE work alone does not set it.
  - Round 16's gate|up row iteration took 20.6 us with its matmuls done at 8.9 us.
  - Carrying the row ids one tile ahead makes the next tile's gather the iteration's first DMA. It then lands under
    the matmuls: 17.0 us per iteration, bitwise the same outputs.
- **A kernel's dynamic DMAs share one queue (`qGpSimdDynamic`).** Every dynamic DMA of the prefill kernel goes through
  it, except the HWDGE tok reads (`qSyncDynamicHW`): the weights, gathers, scatters and the static init copy. FIFO order
  holds across 16 DMA engines.
  - A 128 MiB copy issued first is head-of-line for everything behind it.
  - In round 16, the 18 trip-count loads waited behind the `out <- sh` copy: ~0.93 ms of dead time per call at M 16384.
- **An HWDGE `dma_copy` blocks its issuing engine's sequencer until its descriptors are queued.**
  - On the ScalarE, the 8 copy DMAs held the ScalarE for ~755 us.
  - The weight phases' ScalarE dequant then waited just as long, so the move gained nothing.
  - Only issue HWDGE DMAs on an engine with nothing else to do meanwhile.
- **The compiler hoists independent TensorE work across the matmul chunks.** An `nc_transpose` writes PSUM, not the
  stationary tile, so it may run before independent matmuls in the same body.
  - Round 18's down body had the next tile's h^T transposes between its two 512-wide chunks. They waited for a late
    h-rows gather and stalled the second chunk by ~5 us.
  - Fix: issue the gather that feeds hoisted PE work first.
- **TensorE throttles.** For ~35% of the kernel's span the PE ran at a 50% utilization limit
  (`throttle_activity_1_avg_util_limit = 0.5`).
  - A 512-column bf16 matmul measured a 379 ns median: about half the 2.4 GHz rate.
  - A 128-column transpose measured ~229 ns (when not pipelined).
- **Profiling recipe that worked.**
  1. `neuron-explorer view -n <region.neff> -s <profile_nc_0_session_0.ntff> --output-format json --output-file x.json`.
     It gives every instruction with its engine, timestamp, duration and `nki_source_location` (file:line), plus an
     `active_time` table per physical core; ~0.9 GB for 2 calls of the 9 ms kernel.
  2. `--output-format summary-json -d <session>` gives the summary.
  3. The NEFF comes from wrapping `native_backend._resolve_neff`.
  4. After a capture, ~2.55 GB of profiler memory stays on the core until one plain run on it.
- **Round 18's measured result** (same device session; ops/moe.md "Round 18" has the tables).
  - **Prefill MoE kernel alone**, layer 3, critical rank, M 16384: 8.93 -> 8.28 ms, bitwise equal to round 16's kernel
    in all four cases: M 4096 / 16384 x real / hot-expert routing.
  - **`ffn_partial` region:** 11.37 -> 10.86 ms.
  - **Composed prefill step** (region probe, 4096 tokens, ctx 4096): 1,711.4 ms (plain merge, round 16's kernel) ->
    1,651.2 ms; KDA+MoE / DSA+MoE layers 38.48 / 40.70 -> 36.95 / 39.53 ms.
  - **Round 17's decode is carried unchanged.** The merged decode path is code-identical to `23718f7`. The decode
    probe's KDA+MoE / DSA+MoE layers match round 17's probe within 0.02 ms per layer.
- **Decode probe totals pick up host load in the forward's first regions.** Run with neuronx-cc compiles and test
  suites on the host, the embed region read 0.49 ms and the three dense layers +0.10 ms each, against round 17's quiet
  probe (embed 0.22 ms). Total +0.9 / +0.7 ms at 8 / 16 rows, with unchanged code. Run decode probes on a quiet host.

## C1 plan 1 stage 1 (glm-8k1k-c1, jobs j3 / j4, one LNC2 core, 2026-11-23)
- A region holding one trivial op costs 15.5 us of device time (noop region): subtract it from isolated kernel rows
  before composing them.
- An output DMA that scatters [H, R] fp32 in 4R-byte runs (128 partitions x 32 windows) cost ~35-40 us at R 1 (j3 -> j4:
  the slice-MoE kernel 74.6 -> 39.6 us region with one contiguous run per partition and a torch permute after).
- bf16 PSUM transposes must start 4-byte aligned: the fused KDA decode kernels (pxT at B 1) and the DSA decode kernel
  (ps_q at (B / 2) * Hl odd, i.e. tp 64 with B <= 2) fail neuronx-cc at those shapes (NCC_INLA001 "PSUM access must be
  4 byte aligned"); pad the PSUM columns to even (scripts/c1p1_kda_variant.py).
- `F.linear(x_bf16, gate_bf16).float()` gives bf16-valued logits on device here (rel 1.6e-3 vs fp64): the compiler
  rounds the GEMM output; `F.linear(x.float(), gate.to(float32))` is exact and as fast (router region ~51 us at R 1,
  dominated by the sigmoid / top-8 / gather ops, not the 2.4 MB gate).
- The NKI python simulator canonicalises NaN/inf fp8 byte patterns when a tile is typed fp8: raw byte payloads (fp32
  scales packed into an fp8 row) must be DMAed into a uint8 tile and bit-viewed (`t[:, a:b].view(nl.float32)`); BIRSim
  and the device keep the bytes either way.

## C1 plan 1 stage 2: the 64-rank latency decode step (engine/l64.py, scripts/c1p2_l64_probe.py; jobs j5-j7)
- 64 ranks, residual replicated, KDA / DSA at 2 heads per rank (TP32 shards on ranks r % 32; ranks 32..63 recompute
  and are left out of the sum), k-64 packed MoE slices, 92 AG(world) + local fixed-order fp32 sums per step, 14
  launches (embed, KKK, D K K K x 10, D K, head): 15.16 ms/step one step ahead at ctx ~8700 (torch router), 14.89 ms
  with the router fused into the slice kernel; +1.6 ms with a host read of each token. Rank-0 device busy 15.35 ms.
- Greedy ids are bitwise equal on all 64 ranks and deterministic. Against a 32-token CPU FP32 oracle (france_think,
  france_eos) the L64 step matches 32 / 27 tokens, today's engine 26 / 24.
- NRT: an eager `zero_()` of a pool the decode kernels have written fails ("Can't call ReserveSpace on shared
  storage"): give a new request a fresh (zero) slot or reset in-graph. Keep at most ~1 decode step (14-17 launches)
  in flight per rank when steps chain device ids: j5 overflowed the 63-execution queue with 12 tracked launches + the
  untracked embed / H2D launches.
- Per-rank device bytes of the decode layout: 6.95 GB with 2 slots (MoE slice tables 5.29, attention 1.22, mHC 0.14,
  head 0.04, pools 0.35 GB; 8 slots: 8.08 GB).

## C1 plan 1 stage 3: `--profile C1` serves on the 64-rank latency decode (jobs j8, j9)
- One 64-rank service replica; its Engines are two 32-rank halves of today's prefill layout (sub-world groups,
  `engine._make_sub_groups`); both halves prefill the same chunk; at a request's first decode step its KDA / DSA state
  moves from half 0's pools to the latency pools in-graph (one-source all_reduce per layer, exact; l64.r_handoff_*).
- j9: ready in 810 s; 3 x 7900-token prompts x 256 tokens: TTFT 1.34 s, TPOT 14.83 ms (67.4 tok/s/user) vs today's
  C1 layout (profile C1DP, j8) TTFT 1.33 s, TPOT 24.26 ms (41.2). Self-tests pass on all 64 ranks (l64_moe 1.2e-7,
  l64_kda score 0.48 / 0.17, L64 determinism and pipelined-vs-synchronous bitwise). Per rank: 20.91 GB weights +
  1.08 GB pools (3 slots).
- The self-test cases' own test pools need >= 17 slots whatever the profile's engine slots (j8: IndexError at 3).

## C2 / C4 plan 1: the latency decode at 2 / 4 rows (profiles C2 / C4; jobs j13, j16)
- `L64Decode.launch_rows`: a fixed row bucket per profile (C2 2, C4 4 rows), padding rows on scratch slot 0 with n_valid
  0 (as the engine pads); R > 1 routes with the torch router (fp32 logits from the bf16 gate) + one (row, expert) item
  per routed pair; C1 keeps the fused 1-row router. No op reduces across rows: a row's items sit at the same item
  parity / program for every R (8 r + k), other rows' items add an exact +0.0, the cross-rank sums stay AG + a local
  fixed-order sum per element. The startup case `l64_rows` (codes 81-83) checks each row bitwise against the same row
  decoded alone (it then runs at row 0 with padding mates) and the pipelined joint run.
- Slots: engine slots 2 (scratch + one request per DP group), latency slot = 1 + group (5 latency slots); per-rank pools
  ~0.37 GB (engine) + ~0.87 GB (latency) vs C1's 1.08 GB total.
- Scheduling as C1: one 64-rank replica, a wave of up to N requests (one per DP group of the prefill halves) prefills in
  parallel on both halves, each request's state is handed off at the wave's first decode step, the wave decodes in
  one N-row step until its last request ends. C2DP / C4DP keep today's layouts as controls.
- j13 (service, N x 7900-token prompts x 256 tokens, N at once): C4 TPOT 22.14 ms (45.2 tok/s/user), TTFT 1.72 s vs
  C4DP 25.52 ms / 1.43 s; C2 16.79-17.25 ms (58-60 tok/s/user), TTFT 1.47-1.55 s vs C2DP 24.25 ms / 1.32 s. Latency step
  (rows probe, ctx ~8700, one step ahead / host read per step): R1 14.95 / 16.71, R2 17.28 / 18.73, R4 22.35 / 23.88,
  R8 31.86 / 33.44 ms: ~2.4 ms per extra row (not free: per-row mHC / MoE items / AG volume), so C 8 at ~33 ms is not
  wired. Per rank 20.91 GB weights + 1.24 GB pools.
- Row isolation: at R2 both rows are bitwise equal to the same row decoded alone; at R4 rows 1 and 3 differed (rows 0
  and 2 equal): a program-local row index effect. Suspect: the DSA decode attention kernel puts row b's open-pool tail
  tokens on partitions 4 b'..4 b' + 3 of its program and sums them into those partitions' selection sums before the
  partition sum, so the fp32 denominator's rounding depends on b' (the NKI simulator and BIRSim do not reproduce it:
  the bf16 output rounding absorbs a 1-ulp denominator; a one-layer, one-step sweep on one core (j16) showed every op
  bitwise equal either way: too few elements to flip). ops/dsa_decode_iso.py sums the tail separately (rows > 1):
  j16 C4 l64_rows all 4 rows bitwise equal alone vs joint (C2 too), TPOT unchanged (C4 22.17-22.30, C2 16.81-17.20 ms).
- Service texts concurrent vs sequential differ for one prompt in some passes for C2, C4 and C4DP alike (C2DP: equal):
  the requests of a wave share a prefill half, whose EP32 prefill MoE mixes their tokens (the prefill layout's accepted
  placement rounding); C2DP has one request per replica. Prefilling different requests on the two halves (instead of
  the same chunk on both) would remove it at C2 and halve the per-half prefill tokens at C4.

## Plan 1 prefill split: each prefill half prefills its own requests (profiles C1 / C2 / C4)
- `EngineConfig.halves` (2 for the "l64" profiles) and `pgroups` = dp x halves: the replicated scheduler holds 8 groups,
  group v = DP group v // 2 of prefill half v % 2 (interleaved, so least-loaded placement alternates halves: C2 one
  request per half, C4 groups 0 / 1 of each half, C1 half 0 group 0). Every rank passes the same 8-entry item list to
  `Engine.prefill_launch`; a half launches only items[half::2] (the step's (T, C) is the whole list's, as planned), and
  a half with no chunk launches nothing (its collectives are the half's own groups). `collect` reads the half's ids and
  sums them over the launch's gloo world (rank 0 of each half contributes its groups' ids + 1), so every rank gets every
  group's token. The handoff at the first decode step takes group v's state from ranks [32 (v % 2), 32 (v % 2) + 32).
- Same compiled shapes as e2e40a34 (no new NEFF); latency slots unchanged (1 + dp x (slots - 1), groups 0..R-1 used).
- The cross-half id exchange (a 64-rank gloo all_reduce of 8 int64) runs only when a one-token prompt ends in the step
  (`Plan.need_ids`); otherwise `collect` waits for the step and returns None per group (the ids are unused).
- j18 / j20 (N x 7900-token prompts x 256 tokens; j20 a same-load A/B against e2e40a34): C2 concurrent TTFT 1.46 ->
  1.37 s, texts concurrent == sequential in every pass (e2e40a34: one differs); C4 concurrent TTFT 1.72 -> 1.52-1.59 s
  (C4DP 1.43: the C4 handoff of 4 rows and the 64-rank loop remain), texts still differ for one prompt in some passes
  (two requests share a half's EP32 MoE); TPOT unchanged (C2 16.79, C4 22.17-22.23 ms); C1 TTFT 1.342 vs 1.360 s,
  TPOT 14.82 ms, texts equal; sequential texts equal e2e40a34's for C1 / C2 / C4.

## C4 plan 2: one fp32 all_reduce per l64 cross-rank sum at R > 1 (GLM_L64_SUM; jobs j7, j8, j9 of glm-8k1k-c4)
- `l64._rsum` (GLM_L64_SUM=ar, the default since j9; R > 1 only, R 1 keeps AG + local sums): each of the 90 layer
  sums is ONE fp32 `fc.all_reduce(sum, world)` of the partial laid out column-block-major [128, R, 32] (element (r, d)
  at (d // 32, r, d % 32); ar_col: column-major [4096, R]; "ag" restores the AG + local sums); attention sites
  zero ranks 32..63 with `torch.where(tpm > 0, ...)` (tpm: per-rank [1] fp32 input, passed to the block regions only
  when R > 1 and SUM != ag, so R 1 / ag regions are the same graphs as before). Startup self-test `l64_ar` (codes 84-86,
  determinism stage, one case per (R' in 2, 4, R) x (n 64, 32)): rows bitwise equal at row 0 with random mates,
  deterministic, rank-equal digests, <= 1e-5 of the float64 sum (rebuilt on the CPU from the rank seeds).
- j7 (scripts/c4_ar_probe.py, 64 ranks): row-major [R, 4096] AR is deterministic, rank-equal and mate-independent but
  row-POSITION dependent (every position differs from R 1 alone, also within a fixed R): the collective's per-chunk
  order follows the buffer offset. [128, R, 32] and [4096, R] are bitwise position / mate / R stable, rank-equal and
  deterministic (masked too). 90 chained sites + 8 MiB stream per layer, step ms R 1 / 2 / 4 / 8: ag 5.66 / 6.49 /
  8.34 / 12.05, ar col 5.56 / 6.05 / 6.72 / 5.38, ar blk 6.84 / 6.99 / 7.00 / 7.37, ar row 5.78 / 6.45 / 6.51 / 5.72.
- j8 (composed rows step, ctx ~8700, chained one step ahead, ag vs ar_col back to back; j8 ran the column-major
  layout under the name "ar"): R 1 14.98 (ag), R 2 17.07 vs
  19.81, R 4 22.30 vs 23.26, R 8 31.88 vs 28.70 ms: the chain's gain does NOT carry into the real step at R 2 / 4
  (kill line 21.85 ms at R 4); only R 8 gains 3.2 ms (chain predicted 6.7). `--profile C4` with ar_col: self-tests pass
  (l64_ar, l64_rows, determinism), TPOT 23.02-23.04 ms vs ag 22.17-22.25 (j20), TTFT 1.51-1.53 s; sequential texts vs
  ag (c1 j20): 2 of 4 equal, 2 diverge at char 574 / 60 (summation order at near ties); concurrent vs sequential
  differs for one prompt per pass, as with ag (prefill-half EP32 mixing).
- j9 (the same rows step, ag / [128, R, 32] / [4096, R] / row-major (diagnostic: no layout copies) back to back), chained
  ms R 2 / 4 / 8: ag 16.99 / 22.32 / 31.88, [128, R, 32] 16.00 / 19.51 / 25.45, [4096, R] 19.87 / 23.19 / 28.67,
  row-major 14.79 / 18.58 / 25.33 (R 1 ag 14.96). The column-major transposes ([R, 4096] <-> [4096, R], rows of R
  fp32) cost more in the real step than the collective saves; the [128, R, 32] permute (128-byte runs) is within
  ~0.9 ms of the copy-free floor at R 4. [128, R, 32] -> the default "ar": C4 4-row step 22.32 -> 19.51 ms (-2.8 ms),
  C2 -1.0 ms, R 8 -6.4 ms (C 8 at ~25.5 ms). Not yet run in a service (l64_ar runs it at startup; j7 checked its
  stability on all 64 ranks). Next: fold the permute into the producers (sum_parts64 / kda.sum_parts / the DSA
  o_proj partial already permute) to reach the row-major floor (~-0.9 ms at R 4).

## Plan 13 stage 1 (C1 MTP, GLM_MTP=1): speculative decode with the MTP layer (CPU side)
- Checkpoint layers.45 is a DeepSeek-V3-style MTP block WITHOUT mHC: eh_proj [4096, 8192] bf16 on cat(enorm(emb(tok
  t+1)), hnorm(h_t)), DSA attention + MoE (288 experts + shared) as the main DSA / MoE layers, shared_head.norm, the
  main embed / lm_head. No reference implements it: tests/mtp_cpu_ref.py builds it from glmflash.reference ops.
- The hidden h_t, by real acceptance on the FP32 reference (scripts/mtp_cpu_accept.py: 3 prompts x 64 greedy tokens,
  k 3, the spec loop's AL = committed / verifies incl. the bonus): the FINAL-NORMED hidden (what the head reads) wins,
  and the chained steps want shared_head.norm(z): normed/norm 3.34 (P(draft 1 ok) 0.94), normed/raw 3.22, mean of the
  4 streams/norm 2.97, mean/raw 2.88, stream 0 2.72 / 2.65. Defaults GLM_MTP_H=normed, GLM_MTP_CHAIN=norm.
- The reference spec loop (`mtp_cpu_accept.py spec`: one 4-token verify forward, restore + re-run the accepted rows on
  a rejection, MTP caches truncated to the committed positions) commits exactly the plain greedy ids: code_completion
  and france_think x 40 tokens equal, AL 3.33 / 3.50 (the first verify's drafts are dummies).
- KDA chain mode (`kda_decode_fused_tkg_ip_a_chain`, hl2 variant `kda_hl2.chain_kernel`): stage A's in-place kernel
  with the rows of ONE request processed in order: row 0 reads slots[0]; row b > 0 starts from row b - 1's state in
  SBUF (one state tile, the rows' mm1 / u / update not software-pipelined) and its conv window's old taps are row
  b - 1's taps 1..3 (F[:, :, b, 0:9] = F[:, :, b - 1, 3:12]); row b's post-row conv taps + state go to slots_out[b].
  NKI simulator (tests/test_mtp_kda_chain.py): yin and conv snapshots bitwise the sequential one-row calls, partial /
  ssm within 1.4e-7 rel: the simulator's numpy matmuls depend on B (the NON-chain kernel B 4 vs B 1 differs by 1e-7 the
  same way); the device self-test mtp_kda (codes 93-95; 90-92 are selftest_mhc_prefill's) checks bitwise.
- The verify keeps the DSA caches consistent without rollback: one cache_write / pk_write per region writes every row
  before any read; rows sharing a pool write identical pooled keys; rejected positions (>= the new committed length)
  are rewritten by the next verify, which starts at the new p - 1 <= the first rejected position. Rows past the cache
  (pos >= cmax) get n_valid 0 (8k1k: prompt + output can reach exactly cmax = 9216).
- Device job j53 (glm-8k1k-c1, 2b92be85, scripts/c1p13_mtp_probe.py, 64 ranks, k 3, normed/norm): the spec loop is
  LOSSLESS: committed ids == the verify path's plain greedy ids bitwise on all 4 prompts (3 CPU prompts + a 1500-token
  NOTES prompt, 64 tokens each), with the MTP caches filled over the prompt (B) or zeroed (C, the service's stage-1
  form), deterministic, equal on all 64 ranks. Verify path vs the R1 step (A): 2 of 4 prompts diverge at near ties
  (R1 margins 0.40 at token 57, 0.25 at token 26): the 4-row path's sums differ from R1's (AR / torch router vs the
  in-kernel gather / fused router). Real AL (B) 3.67 / 2.83 / 3.42 / 2.48 (mean 3.02); zeroed MTP caches (C)
  3.14 / 2.50 / 3.10 / 1.76 (2.49): the MTP prompt prefill is worth ~0.5 AL, most on the long prompt.
- Chained timings at ctx ~8700 (median over ranks): R1 step 10.11 ms; verify R4 (KDA chain kernel) 19.69 ms (C4's
  non-chain R4 step: 19.51); MTP extend R4 1.62 ms, MTP one-row step 1.22 ms (plan's guess 0.47 / 0.35: each MTP
  launch is ~6 standalone AG collectives (embed, eh_proj, attention sum, MoE sum, head x 2) + the DSA front + MoE on
  one layer); one iteration chained 25.87 ms (parts 23.76 + ~2 ms launch gaps) -> 8.63 ms/token at AL 3.00 (8.56 at
  the probe's real AL 3.02) vs 10.11 ms R1: -15%, but OVER the plan's 22.5 ms kill line. Host-synced loop 28.0 ms.
  First-call compiles: vblk_DKKK / vblk_DK 13-15 s, mtp4 / mtp_next 9-12 s per context bucket.
- Service (task glm-8k1k-c1-mtp, C1, MTP on by default, k 3; 3 x 7900-token prompts x 256 tokens one at a time):
  j3 (host-synced loop, 2 host reads per iteration, ~29 ms/iteration): synthetic TPOT 9.49 ms but /state.spec AL 3.135
  (+4.5%: the warm-up / self-test steps on scratch slot 0 commit 1 token each and sat in the diffusion totals -> the
  diffusion now resets when serving starts); real TPOT 9.50 ms, AL 2.77; GLM_MTP=0 TPOT 9.68 ms; real vs GLM_MTP=0
  texts: 1 of 3 equal, 2 diverge at char 92 / 274 (the verify path's sums vs R1's, as j53). j4 (the drafts' ids kept
  on device: `r_mtp_ext` gathers the extend's tokens from the verify's ids, `r_mtp_next_acc` assembles the next
  verify's ids; synthetic mode launches the next iteration before reading this one): synthetic TPOT 7.59 ms (131.8
  tok/s/user, -22% vs 9.68), AL 768 / 256 = 3.000 exactly, iteration 23.4 ms; real TPOT 9.33 ms, AL 2.77, texts
  identical to j3's. Ready 1160-1170 s (each decode bucket's first warm step ~55 s: the verify blocks + MTP regions;
  under the 1200 s stall limit). Self-tests pass incl. mtp_kda (bitwise on device) and the spec determinism case.
- Not done (stage 2): MTP prompt prefill (layer 45 over the prompt on the prefill halves + the hidden at L-2 handed to
  the latency layout; real AL 2.77 -> ~3.0 on these prompts, + ~1/45 of TTFT); real mode is still host-synced (device-
  side acceptance would pipeline it as synthetic is).

## C1-MTP plan 2 (task glm-8k1k-c1-mtp): device acceptance + the iteration's launches / collectives (job j10)
- DEVACC (judge finding on plan 1: synthetic launched ahead, real blocked on the ids): `l64.r_spec_draft` computes a
  on device (leading run of draft == verify argmax; synthetic: an input target, `use_in` selects), the rows' tokens,
  the MTP extend + k - 1 one-row drafts, and the next iteration's ids / positions / n_valid / KDA in-out slots. Both
  modes: verify + spec_draft per iteration, one iteration in flight, host reads (a, tokens) one iteration late. Cb
  from the bound p + 4k on the in-flight positions (warm-up rows at C - 4k - 2). j10: real 18.226 vs synthetic
  18.214 ms per iteration in the same loop (plan 1's host-synced real loop 27.92 vs 23.25).
- Levers, synthetic loop at ctx ~7900 (median of 64 ranks): plan 1 23.25 ms; + one-launch draft chain (DRAFT1, head
  ids in the values' AG) 22.13 (-1.13; draft 3.59 -> 2.50 ms); + one-launch 4-row verify (VREGIONS step) 21.80
  (-0.33; verify 19.68 -> 19.34: 14 -> 1 launches gains little at R 4); + in-kernel 4-row sums (VGATHER) 18.21 (-3.59;
  verify 15.81 ms); + MTP-layer sums in-kernel (MTP_GSUM) 17.92 (-0.30; draft 2.12). R1 step 9.80 ms.
- VGATHER: the gather kernels at N > 1 all_reduce a column-block-major buffer (AR_BQ 16; one in-kernel HBM -> HBM
  permute): rows position / mate independent (startup self-test l64_ar gains the in-kernel case at R 4).
- Lossless with every lever on (j10): B == D and C == D bitwise on 4 prompts (incl. a 2030-token prompt whose decode
  crosses the 2048 bucket, so the DEVACC Cb bound differs from D's bucket), deterministic, rank-equal; real AL 2.72
  (MTP caches over the prompt) / 2.38 (zeroed). Verify-path ids vs the R1 step: diverge at token 24 (france_think,
  R1 margin 8.25 there) and 4 (notes2030, margin 3.2); plan 1's verify path diverged at 57 / 4. MOE_ROWS1 (each row
  through the 1-row fused MoE kernel) gives verify-path ids EQUAL to R1's on both prompts but costs +2.04 ms: off.
- Service j11 (7383fe4e, C1, every lever + DEVACC by default; 3 x 7900-token prompts x 256 tokens): self-tests pass
  (incl. the in-kernel l64_ar at R 4, n 64 / 32: rows bitwise at row 0 with random mates, rank-equal, 1.5e-7 / 9.5e-8
  of fp64), ready 1760 s cold (each decode bucket's first warm step ~120 s compiling), 630 s warm. Synthetic: TPOT
  5.84 ms (171.3 tok/s/user; j4 7.59), /state.spec 256 steps / 768 = AL 3.000, decode iteration 17.93 ms; real: TPOT
  6.05 ms (j4 9.33), AL 2.733 (281 steps), decode iteration 17.93 ms (the same loop). Real texts vs GLM_MTP=0 (j3
  base): first difference at char 165 / 274 / 431 (plan 1's real j4: 92 / 274 / equal); prompt 2 diverges into
  "self_atn" (a near-tie token).

## C1-MTP plan 3 (task glm-8k1k-c1-mtp): MTP prompt prefill, draft length, folded launch (jobs j14-j16)
- MTP_PREFILL (GLM_MTP_PREFILL, default on): the prefill layout runs the MTP layer over every prefilled chunk
  (`engine.r_mtp_fill`): row t (token t + 1 = the chunk's next id or `PrefillChunk.nxt`, hidden h_t = `l64._hvar` of the
  chunk's final streams) -> enorm / hnorm / eh_proj (each rank its own sequence-parallel rows, the whole [4096, 8192]
  weight, 64 MiB per rank) -> input_layernorm -> `dsa.project_kv` (latent / indexer key / compress gate) -> AG(tp) of
  [T, 768] -> the MTP layer's caches at positions 0 .. L-2 + its pooled keys over [:C]. Only the cached projections:
  the MTP attention output / MoE / head over the prompt rows feed nothing the decode reads; the last prefilled row's
  full MTP step runs at decode (`l64.r_mtp_first`: the MTP step at L-2 with y = prompt[L-1] and h_{L-2}, + k-1 chained
  steps, one launch) so the first verify uses real drafts (no dummy verify). h_{L-2} sits in a per-slot buffer on
  its owner rank; `r_handoff_mtp` moves it and the caches with the request's other state (one-source sums: exact).
  Scratch slot 0 (warm-up, self-tests) resets caches + hidden to zero and runs the same launches.
- j15 (4435dabf, service, 3 x 7900-token prompts x 256 tokens): self-tests pass, ready 1980 s cold (decode buckets
  ~145 s each, under the stall limit) / 660 s warm. Real AL 3.282 (234 verifies / 768) vs 2.733 with
  GLM_MTP_PREFILL=0 in the same job (281 verifies); real TPOT 4.86 vs 6.05 ms; real texts == GLM_MTP_PREFILL=0 texts
  bitwise on all 3 prompts (both lossless); real vs GLM_MTP=0 first differ at char 165 / 274 / 431 (as j11: the
  verify path's sums vs R1's at near ties). Prefill cost: TTFT 1.3485 vs 1.3450 s (+3.6 ms, 0.27%). Synthetic: TPOT
  5.84 ms, /state.spec 256 / 768 = AL 3.000, decode iteration 17.94 ms (unchanged: the measure fixes AL).
- j16 (fd834992, scripts/c1mtp3_probe.py, 64 ranks, KSNAP 7, first drafts from `mtp_first`; j14 failed at trace:
  `r_spec_draft` indexed the KDA slots with arange(k + 2), fixed to kall's length): lossless at k 3 / 4 / 5 on 4
  prompts (B == D and folded Bf == D bitwise, ranks equal, deterministic); probe-prompt real AL k3 2.89 (dummy first
  drafts 2.86), k4 3.10, k5 3.17. Medians at ctx ~7900 (ms): R1 step 9.82; verify alone R4 15.78, R5 18.61, R6 19.66
  (R5 costs most of R6: odd rows are padded to even in the DSA front, the KDA chain runs 5 sequential rows);
  mtp_first k3 / 4 / 5 1.94 / 2.43 / 2.93 (~0.5 ms per one-row MTP step); service-loop iteration (synthetic) k3 17.95,
  k4 21.39, k5 22.96 -> ms / token at the table AL 5.98 / 6.38 / 6.38: k 3 stays (k 4 / 5 +6.6%). VFOLD saves 0.13 /
  -0.15 / 0.15 ms (k 3 / 4 / 5): below the 0.5 ms bar, left off. Real-mode iteration = synthetic within 0.1 ms.
- To reach ~3.3 ms / token (the Hopper C1 MTP number) the iteration must be ~10 ms at k 3: the 4-row verify costs
  +6.0 ms over the R1 step (~2 ms per extra row) and the draft chain ~2.1 ms. Next: an NTFF profile of the 4-row
  verify to split the per-row cost (MoE: the rows' union of routed experts is up to 4x R1's expert weight bytes;
  the KDA chain's sequential rows; the DSA iso attention per row; the mHC / in-kernel sums per row).

## C1-MTP plan 4 (task glm-8k1k-c1-mtp): where the 4-row verify's +6 ms goes, and the first two levers (jobs j17-j20)
- j18 (20f4230b, scripts/c1mtp4_attr.py, 64 ranks, ctx ~7900): R1 step 9.93 ms vs 4-row verify 15.89 ms chained
  (+6.0). NTFF of both regions (rank 0; exclusive wall per 1 us bin, kernels by their custom-call's NKI source file,
  host analysis of the in-job parquet): mHC boundary kernels 3.40 -> 5.34 ms (+1.94; 91 calls, ~37 -> ~59 us, VectorE
  busy 31.5 -> 49.7 us per call: the replicated Sinkhorn on [128, N, 5, 5] 20.6 -> 28.9 us, the N > 1 diag mask /
  projection, the post-mix), MoE kernel 1.23 -> 2.27 (+1.04) + the torch router / item glue (moe_slice.py, XLA
  matmul / ldweights / copy of the fp32-cast gate) ~+1.9, KDA 1.25 -> 1.69 (+0.45), DSA front + attention +0.26,
  idle +0.21. Isolated regions (rank-0 device ms; collective kernels are skewed by the unprofiled ranks and not used):
  MoE R1 fused 57 us, R4 torch path 129 (router + items 108, 34-item kernel 89, 10 items at R 4 53), noop 19 us.
- Lever 1, MOE_ROWS (GLM_L64_MOE_ROWS, default on in an MTP engine): `moe_slice_nki._make_route_rows` (R 2..8): the
  1-row latency kernel's router (stationary gate, the rows as moving columns, transposes to the R row partitions,
  max8 / match_replace / scan per partition), each row's 8 experts as items on programs k % 2 (row r's moving = its
  2 x^T columns), the chain batched (GB 8). Every row bitwise the 1-row fused kernel's on device (j18: 4 / 4 rows, max
  abs 0, deterministic) and in the simulator; BIRSim ~1e-9 off the 1-row kernel (isolation bitwise). Region 129 ->
  80 us (j18), i.e. ~-2.0 ms over 42 layers. perf-sim: DMA-bound after the routing (16 routed 417 KB rows per program
  at ~270 GB/s: 57.5 vs 35.6 us for the 1-row kernel); dedup of the rows' shared experts is the remaining lever.
- Lever 2, SPREAD (GLM_L64_MHC_SPREAD, default on; N > 1 boundary kernels only, N 1 keeps its NEFF): the deferred
  Sinkhorn with row n on partitions 32 n .. 32 n + 31 (one `_sinkhorn20` on [128, 1, 5, 5]) and an exact selection
  broadcast (split3 parts, one matmul per (part, row) into its own PSUM columns: BIRSim clobbers a tile's earlier
  accumulation groups when a new group starts in it; VectorE reads one PSUM operand per op). Bitwise in the
  simulator and BIRSim (N 2 / 3 / 4); perf-sim 54.6 -> 48.0 us per call (~-0.6 ms over 91). Projection block 8 at
  N 4 on top: -1.2 us more, not bitwise: dropped.
- Not built: KDA chain double-buffered state tiles (bitwise; perf-sim 46.8 -> 45.3 us: the WAR on the state store is
  not the chain's cost).
- j19 / j20 (job 3 A/B probe, 90f903a0) were refused before running: 2.55 GB of device memory left on neuron0 cores
  4 / 5 after j18 (its NTFF captures; the CLI's busy-core check), cleared only by a driver reload.

## C1-MTP plan 6 (task glm-8k1k-c1-mtp): cross-half wavefront prefill (GLM_PREFILL_XHALF, default on for C1; job j26)
- The 8k1k prefill (prompt[:L-1], two 4096-token chunks) ran both chunks on half 0 while half 1 sat idle. Now the
  scheduler (C1 "l64", `ReplicaScheduler(xhalf=...)`) plans a two-chunk prompt as ONE step: chunk 1 at scheduler group
  2 pg (half 0), chunk 2 at group 2 pg + 1 (half 1) as a `follow` item of the same slot. Each half runs its own chunk's
  shape (the sequential steps' NEFFs: 4096 x 4096 and 4096 x 8192); per layer one transfer region over the 64-rank
  launch world copies the slot's state half 0 -> half 1: `r_xfer_kda` (conv taps + fp32 state, TP rank t -> TP rank t,
  [8, ...] buffer, 4.2 MB) or `r_xfer_dsa` (lat / ik / ig rows [0, 4096) from TP rank 0, 6 MB; chunk 2 recomputes the
  pooled keys over [:C]); one more for the MTP layer's caches (after half 0's `r_mtp_fill`, before half 1's). Issue
  order: half 0 attn_L, X_L, ffn_L; half 1 X_L, attn_L, ffn_L (the same world-collective order on both halves: no
  deadlock). The handoff to the latency layout then reads half 1 (`Engine._l64_src`).
- Exact copies: every non-source rank contributes -0.0 (v + -0.0 == v for every v): the device all_reduce kept raw
  bits (j26: raw-bit digests equal, -0.0 entries included).
- Startup self-test xhalf_prefill (codes 96-98, determinism stage, strict): A = 7899 tokens sequential on half 0 vs
  B = one wavefront step: first token, every layer's KDA state / DSA caches [0, n) / pooled keys / MTP caches + hidden
  (rank t vs rank 32 + t), the latency layout after each handoff, and both halves' expert placement: j26 all equal
  on 64 ranks (6.5 s). Warm-up runs two wavefront steps on scratch slot 0 (the transfer NEFFs).
- j26 probe (30e17b97, scripts/c1mtp6_xhalf_probe.py, 64 ranks): prefill wall launch -> last id, A 1259.9 ms (median
  of 3) vs B 671.8 ms (-588 ms; per-chunk ~630 ms, so B = one chunk + ~40 ms of wavefront skew + transfers);
  transfers chained alone 0.303 ms (KDA) / 0.456 ms (DSA) each, ~16 ms for 34 + 11 + 1.
- j26 services (3 x 7900-token prompts x 256 tokens, C1, same job): real xhalf on TTFT 0.760 s median vs xhalf off
  1.343 s (-0.583 s), TPOT 4.16 ms both, real AL 3.783 both, texts bitwise equal on all 3 prompts; synthetic AL 3.000
  (256 / 768), TTFT 0.760 s, TPOT 5.15 ms. Prefill steps 3 (one per request) vs 6, 686 vs 677 ms each. Ready 650 s warm
  (1680 s cold: decode buckets compiled ~120 s each, under the stall limit). The first request after a start can be
  slower (syn 2.23 s, xhalf off 1.87 s): not specific to the wavefront (the measure's 2C warm-up requests absorb it).
- Kill line not hit (probe B 0.67 s <= 1.00 s, service 0.76 s <= 1.00 s). Next: a 3-way split is impossible (MoE EP32
  per half); the remaining TTFT is one chunk on one half (~630 ms) + ~90 ms (first decode step, handoff).

## C1-MTP plan 5 (task glm-8k1k-c1-mtp): the N > 1 mHC boundary kernels (NX) and the spread self-test
- Startup self-test `l64_mhc_spread` (selftest.l64_mhc_spread_cases; in an MTP engine with VGATHER + SPREAD, after the
  l64_mhc gather arm, a 64-rank collective): the gather boundary kernels at N = k + 1 with the spread Sinkhorn vs the
  replicated one on the same inputs (attn -> ffn, ffn -> attn): inf unless h, coef, streams2, h2, coef2, streams3 are
  bitwise equal; else mhc_norm_check of the spread outputs (<= TOL). Simulator: passes, inf with a 1e-6 fault.
- NX (GLM_L64_MHC_NX, default on; N > 1 only, N 1 kernels unchanged): `gpost_pre_norm20z` at N > 1 with plans 8 / 9's
  forms: the projection of the post-mix streams ob themselves (a [part, (k, n)] copy split over ScalarE / GpSimd; a
  matmul's stationary must have ONE free dimension), rs per row from ScalarE squares off VectorE, the diagonal in two
  stages (`_diag_masks_n`: block column [N B, 24, B], then the row: N x less VectorE than the [N B, N, 24, B] mask,
  the same partial values), z = (mix rs) scale + base, the Gram-form block norm per row (`_collapse_norm_gram_n`); the
  spread Sinkhorn's selection broadcast as one matmul (bitwise). Not bitwise NX-off (as plans 8 / 9 at N 1): streams
  bitwise; coef2 vs fp32 4e-7 (round 4 1e-3), h vs fp32 2.8e-3 (= NX off); self-test l64_mhc gather arm at N 2 / 3 / 4
  passes on synthetic / layer 3 / layer 44 (coef2_fp32 check as plan 8's), inf on 1e-4 coef / 3% h faults.
- perf-sim (1-rank gather, N 4, scripts/c1mtp5_mhc_birsim.py): gpost_pre_norm20z 48.0 -> 40.6 us (B 16) / 40.0 (B 8);
  the post-sum chain ~20 -> ~11.3 us (N 1: ~14 us total chain incl. post-mix). gpost20 28.8 -> 28.9 (one_mm only).
- MoE rows dedup (not built): an item's program is fixed by the row's own k parity (bitwise the 1-row kernel), so only
  experts shared by rows at the same parity could share a load; skipping a load needs a data-dependent trip count
  (DMA oob skip + matmuls reading a dynamic ring slot; trn2 has no compute-op indirection). perf-sim of the rows kernel:
  TensorE (549 matmuls, union 39 us) and the item DMAs (~280 GB/s) are both near-saturated after routing, so a dedup
  must cut both.

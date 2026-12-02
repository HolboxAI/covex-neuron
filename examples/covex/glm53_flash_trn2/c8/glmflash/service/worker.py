"""One engine rank of a replica: `python -m glmflash.service.worker ...` (spawned by the frontend, one process per
logical core, its Neuron environment already set by the frontend).

Every rank builds one `Engine` (all layers), runs the startup self-test of the new device paths (`selftest`: the
decode-MoE NKI kernel at M 32 / 64, the DSA decode with the pooled-key cache at B 8 / 16 and the fused decode mHC
kernels at 1 / 2 / 8 / 16 rows, on its own shard, no collectives; any failure exits the rank with a distinct code),
warms every compiled shape twice (decode at full width with distinct tokens), runs the determinism self-test (round 13,
`selftest.run_determinism`: the same prefill chunk into slots 1..16 and the same decode step at B 16 / B 8 run twice
from identical states, through the production launches, must give bitwise equal streams and ids on every rank of the
replica; a failure exits every rank with the case's code), times the bucket-16 probe steps (rank 0 picks the per-group
row cap 16 or 8 against GLM_C128_MAX_STEP_MS, 70 ms by default since plan 37, and broadcasts it), then runs the
replicated step loop:

    plan = sched.plan()                       identical on every rank (same events, same ids, same order)
    handle = engine.<kind>_launch(plan)       enqueue the step's regions
    events = exchange(leader events)          gloo broadcast from the leader while the device executes
    ids = engine.collect(handle)              greedy ids of every DP group (r_combine gives them to every rank)
    sched.apply_tokens(plan, ids); sched.apply_events(events)

Plan 4 (i15), pipelined decode (settings.DECODE_PIPELINE, on unless GLM_DECODE_PIPELINE=0): after a decode step n is
launched (or taken over as the step in flight) and before it is collected, `sched.plan_next(plan)` plans step n+1 from
host-known state and `pipeline.decode_launch_fb` launches it with its tokens gathered on device from step n's output;
then the exchange, collect(n), apply_tokens(n), apply_events. Step n+1 is the next iteration's step (no plan()). A
row ending at step n on EOS (or cancelled meanwhile) rides step n+1 as a zombie whose token is dropped; a prefill, the
first decode step of a wave and a decode-bucket change are planned synchronously after the in-flight step is collected.
Warm-up adds one pipelined step pair per decode bucket (the embed_fb region), and the determinism self-test a
pipelined-vs-synchronous case (`determinism_pipeline`).

Rank 0 is the leader: it receives add / cancel / stop from the frontend, holds adds until its replica is empty and
either they fill a whole wave or, once as many are held as the previous wave started with, the wave quiet window has
passed (capped; decode-protected waves), broadcasts at least once a second while idle, and reports tokens, warm-up
progress and step statistics back to the frontend.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import os
import pickle
import signal
import statistics
import sys
import time
import traceback

from . import selftest
from . import settings as S
from .link import LeaderLink
from .scheduler import DecodeRow, Plan, PrefillChunk, ReplicaScheduler

# Self-test failures exit with selftest.exit_code(test, kind) (20-37; round 9's kda_prefill 39-41; round 10's
# kda_vs_torch 42-44; round 11's kda_decode_vs_torch 45-47; round 13's determinism_prefill 48-50,
# determinism_decode_b16 51-53, determinism_decode_b8 54-56; round 14's dsa_front_vs_torch 57-59; round 17's
# mhc_norm_vs_torch 60-62; round 16's moe_prefill_m4096 63-65 and moe_prefill_m16384 66-68, merged in round 18; plan
# 6's dsa_prefill 69-71; plan 4 (i15)'s determinism_pipeline 72-74) or selftest.SETUP_CODE (38) instead.
EXIT_CODES = {"init": 11, "engine": 12, "serve": 13, "warmup": 14, "selftest": selftest.SETUP_CODE}


def _die_with_parent(parent: int) -> None:
    """SIGKILL this rank when the frontend dies (the evaluator signals the whole process group anyway)."""
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except OSError:
        pass
    if parent and os.getppid() != parent:
        os._exit(EXIT_CODES["init"])


def _logger(tag: str):
    t0 = time.time()

    def log(*a):
        print(f"[{time.time() - t0:8.1f}s {tag}]", *a, flush=True)

    return log


def build_engine(ecfg, rank: int, world: int, log):
    if S.stub_enabled():
        from .stub import StubEngine

        log(f"TEST STUB ENGINE ({S.STUB_FLAG}=1): no model, no Neuron device")
        return StubEngine(ecfg, rank, world, log=log)
    from glmflash.neuron.engine.engine import Engine

    # gpu-mtp plan 4 stage 3d: the request caches come after the startup self-tests (Engine.alloc_pools)
    return Engine(ecfg, rank, world, log=log, defer_pools=True)


def full_width_rows(ecfg, B: int, C: int, salt: int = 0) -> list[list[DecodeRow]]:
    """A decode batch filling bucket B in every DP group on scratch slot 0 at position C - 1, every row with a distinct
    token id (so the MoE routing spreads over the experts as it does under load). C1 plan 1 (decode_layout "l64"):
    the latency layout's row bucket (`ecfg.l64_rows`; row i in scheduler group i % pgroups (plan 1 prefill split:
    groups of both halves), scratch slot 0)."""
    if getattr(ecfg, "decode_layout", "dp") == "l64":
        R = getattr(ecfg, "l64_rows", 1)
        G = getattr(ecfg, "pgroups", ecfg.dp)
        out = [[] for _ in range(G)]
        for i in range(R):
            tok = 1000 + (7919 * salt) % 150000 if R == 1 else 1000 + (7919 * i + 104729 * salt) % 150000
            out[i % G].append(DecodeRow(0, C - 1, tok))
        return out
    return [[DecodeRow(0, C - 1, 1000 + (7919 * (g * B + i) + 104729 * salt) % 150000) for i in range(B)]
            for g in range(ecfg.dp)]


def pipeline_launcher(eng):
    """Plan 4: the pipelined decode launch fb(batches, prev_handle, src_rows) of this engine, or None when the
    pipeline is off (GLM_DECODE_PIPELINE=0)."""
    if not S.DECODE_PIPELINE:
        return None
    if S.stub_enabled():
        return eng.decode_launch_fb
    import functools

    from glmflash.neuron.engine import pipeline

    return functools.partial(pipeline.decode_launch_fb, eng)


_DEFAULT = object()  # warmup / serve: fb not given -> pipeline_launcher(eng)


def spec_full_plan(ecfg, B: int, C: int, salt: int = 0, mode: str = "real") -> Plan:
    """gpu-mtp plan 4: a fresh spec iteration plan filling B verify rows (B / n blocks of n = k + 1 rows) in every DP
    group on scratch slot 0 (KDA slots 0) at positions C - n .. C - 1, every row with a distinct token (the MoE routing
    spreads as under load); warm-up / cap probe / self-tests."""
    n = ecfg.spec_n
    P = B // n
    tok = lambda g, i, r: 1000 + (7919 * ((g * B + n * i + r) + 104729 * salt)) % 150000  # noqa: E731
    sp = {"live": [(1,) * P] * ecfg.dp, "slots": [(0,) * P] * ecfg.dp,
          "kall": [((0,) * ecfg.kda_ring,) * P] * ecfg.dp,
          "a_in": [(0,) * P] * ecfg.dp, "use": [(1 if mode == "synthetic" else 0,) * P] * ecfg.dp,
          "tail": [(0,) * P] * ecfg.dp, "planned": [0, 0],
          "fresh": [tuple((C - n,) + tuple(tok(g, i, r) for r in range(n)) + (0,) for i in range(P))
                    for g in range(ecfg.dp)]}
    return Plan("spec", [[None] * P for _ in range(ecfg.dp)], None, ("spec", B, C), spec=sp)


def _free_hbm_gib(eng, log) -> float:
    """c8-mtp plan 1 (probes, GLM_PROBE_FREE_HBM=1): this rank's free HBM after warm-up, measured by allocating 256 /
    64 / 16 MiB blocks until the runtime refuses (after `runtime.release_cached`), then freeing them -> GiB."""
    import torch

    from glmflash.neuron import runtime as rt

    rt.release_cached()
    held = []
    for step in (256 << 20, 64 << 20, 16 << 20):
        while sum(t.numel() for t in held) < (30 << 30):
            try:
                t = torch.zeros(step, dtype=torch.uint8, device=eng.dev)
                t.reshape(-1)[:1].cpu()
                held.append(t)
            except Exception:  # noqa: BLE001 - refused: the next smaller block
                break
    gib = round(sum(t.numel() for t in held) / 2**30, 3)
    del held
    rt.release_cached()
    return gib


def _release_quiet() -> None:
    """gpu-mtp plan 4 stage 3d: `runtime.release_cached` (no log line) before a step that may load a new NEFF."""
    from glmflash.neuron import runtime as rt

    rt.release_cached()


def warmup(eng, ecfg, link, log, fb=_DEFAULT):
    """Run every shape the scheduler can emit, twice (compile/load, then a steady-state timing), on scratch slot 0;
    decode shapes at full width with distinct tokens. Plan 4: with `fb`, each pass also runs one pipelined step pair
    per decode bucket (a step, then a step fed on device from it: the embed_fb region at (B, B))."""
    shapes = S.warm_shapes(ecfg)
    total, done, timing = 2 * len(shapes), 0, {}
    if fb is _DEFAULT:
        fb = pipeline_launcher(eng)
    for rep in (0, 1):
        for kind, X, C in shapes:
            if rep == 0 and not S.stub_enabled():  # stage 3d: the first pass loads each shape's NEFFs
                _release_quiet()
            t0 = time.perf_counter()
            if kind == "prefill":
                ids = [(1000 + 7919 * i) % 150000 for i in range(X)]
                h = eng.prefill_launch([PrefillChunk(0, C - X, ids) for _ in range(getattr(ecfg, "pgroups", ecfg.dp))])
            elif kind == "spec":  # gpu-mtp plan 4: one fresh iteration (verify + acceptance + MTP draft)
                h = eng.spec_launch(spec_full_plan(ecfg, X, C, salt=rep))
            else:
                h = eng.decode_launch(full_width_rows(ecfg, X, C, salt=rep))
            if tuple(h.shape) != (kind, X, C):
                raise RuntimeError(f"warm-up launched {h.shape}, expected {(kind, X, C)}")
            eng.spec_read(h) if kind == "spec" else eng.collect(h)
            dt = time.perf_counter() - t0
            done += 1
            if rep:
                timing[f"{kind}_{X}x{C}"] = round(dt * 1e3, 2)
            log(f"warm {done}/{total}: {kind} {X}x{C} pass {rep}: {dt * 1e3:.1f} ms")
            if link:
                link.send(("warm", done, total, f"{kind} {X}x{C} pass {rep}", round(dt, 3)))
        if getattr(ecfg, "mtp_k", 0):  # gpu-mtp plan 4: pipelined iteration pairs (the prep region's src shapes)
            Cw = ecfg.context_buckets[-1]
            for B0, B1 in [(B, B) for B in ecfg.spec_rows] + [(max(ecfg.spec_rows), min(ecfg.spec_rows))]:
                t0 = time.perf_counter()
                h = eng.spec_launch(spec_full_plan(ecfg, B0, Cw, salt=rep))
                h2 = eng.spec_launch(spec_full_plan(ecfg, B1, Cw, salt=rep), h)
                eng.spec_read(h)
                eng.spec_read(h2)
                dt = time.perf_counter() - t0
                if rep:
                    timing[f"spec_pipelined_{B0}_{B1}"] = round(dt * 1e3, 2)
                log(f"warm pipelined spec {B0} -> {B1} rows pass {rep}: {dt * 1e3:.1f} ms")
                if link:
                    link.send(("warm", done, total, f"pipelined spec {B0}->{B1} pass {rep}", round(dt, 3)))
        if fb is not None:  # (with MTP: at the determinism cases' plain decode context, the only plain shapes)
            Cp = ecfg.decode_shape(1, S.CHUNK)[1] if getattr(ecfg, "mtp_k", 0) else ecfg.context_buckets[-1]
            for B in ecfg.decode_buckets:
                t0 = time.perf_counter()
                rows = full_width_rows(ecfg, B, Cp, salt=rep)
                h = eng.decode_launch(rows)
                h2 = fb(rows, h, [list(range(len(r))) for r in rows])
                if tuple(h2.shape) != ("decode", B, Cp):
                    raise RuntimeError(f"warm-up pipelined launch {h2.shape}")
                eng.collect(h)
                eng.collect(h2)
                dt = time.perf_counter() - t0
                if rep:
                    timing[f"decode_pipelined_{B}x2"] = round(dt * 1e3, 2)
                log(f"warm pipelined decode {B} rows x 2 steps pass {rep}: {dt * 1e3:.1f} ms")
                if link:
                    link.send(("warm", done, total, f"pipelined decode {B} pass {rep}", round(dt, 3)))
    return set(shapes), timing


def cap_probe(eng, ecfg, rank: int, log) -> tuple[int, dict]:
    """Time S.CAP_PROBE_STEPS steady full-width decode steps of each S.CAP_PROBE_SHAPES shape (every rank runs them:
    the steps carry collectives), pick the per-group row cap from rank 0's medians (S.row_cap) and broadcast it over
    the replica's gloo world. -> (cap, basis) with rank 0's samples and medians."""
    import torch
    import torch.distributed as dist

    samples = {}
    for kind, B, C in S.CAP_PROBE_SHAPES:
        ms = []
        for i in range(S.CAP_PROBE_STEPS):
            t0 = time.perf_counter()
            if kind == "spec":  # gpu-mtp plan 4: one full-width spec iteration, launch to info read
                h = eng.spec_launch(spec_full_plan(ecfg, B, C, salt=2 + i))
            else:
                h = eng.decode_launch(full_width_rows(ecfg, B, C, salt=2 + i))
            if tuple(h.shape) != (kind, B, C):
                raise RuntimeError(f"cap probe launched {h.shape}, expected {(kind, B, C)}")
            eng.spec_read(h) if kind == "spec" else eng.collect(h)
            ms.append(round((time.perf_counter() - t0) * 1e3, 2))
        samples[f"{kind}_{B}x{C}"] = ms
    medians = {k: round(statistics.median(v), 2) for k, v in samples.items()}
    t = torch.tensor([S.row_cap(list(medians.values())) if rank == 0 else 0], dtype=torch.int64)
    dist.broadcast(t, src=0)
    cap = int(t[0])
    if cap not in S.ROW_CAPS:
        raise RuntimeError(f"row cap {cap} not in {S.ROW_CAPS}")
    log(f"cap probe: medians {medians} (max {S.C128_MAX_STEP_MS:g} ms) -> row cap {cap} per DP group "
        f"(rank 0 decides; this rank's samples {samples})")
    return cap, dict(row_cap=cap, medians_ms=medians, samples_ms=samples, max_step_ms=S.C128_MAX_STEP_MS,
                     rule=S.CAP_RULE)


def replica_failures(n_local: int) -> int:
    """Round 13 (the determinism self-test's combine): the sum of every rank's local failure count over the replica's
    gloo world (CPU tensors)."""
    import torch
    import torch.distributed as dist

    t = torch.tensor([int(n_local)], dtype=torch.int64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return int(t[0])


def _release(log, after: str) -> None:
    """gpu-mtp plan 4 stage 3d: free the caching allocator's cached segments after the self-tests / warm-up (their
    tensors are gone; the cache would otherwise keep their sizes' segments)."""
    if S.stub_enabled():
        return
    from glmflash.neuron import runtime as rt

    ran = rt.release_cached()
    log(f"released cached device memory after {after} ({'ok' if ran else 'no allocator call'})")


def replica_gather(value) -> list:
    """Round 13 (the determinism self-test's informational group check): every rank's small picklable `value` over the
    replica's gloo world, in rank order."""
    import torch.distributed as dist

    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, value)
    return out


class Exchange:
    """Per-step event batch: rank 0 broadcasts a pickled list over the replica's gloo world (CPU tensors)."""

    def __init__(self, rank: int):
        import torch
        import torch.distributed as dist

        self.torch, self.dist, self.rank = torch, dist, rank
        self.n = torch.zeros(1, dtype=torch.int64)

    def __call__(self, events: list | None) -> list:
        torch, dist = self.torch, self.dist
        payload = pickle.dumps(events, protocol=pickle.HIGHEST_PROTOCOL) if (self.rank == 0 and events) else b""
        self.n[0] = len(payload)
        dist.broadcast(self.n, src=0)
        k = int(self.n[0])
        if k == 0:
            return []
        if self.rank == 0:
            dist.broadcast(torch.frombuffer(bytearray(payload), dtype=torch.uint8), src=0)
            return events
        buf = torch.empty(k, dtype=torch.uint8)
        dist.broadcast(buf, src=0)
        return pickle.loads(buf.numpy().tobytes())


class StepTimer:
    """Leader-side O(1) per-step counters (host clocks only, no device syncs)."""

    def __init__(self):
        self.dec_n = self.gap_n = self.wait_n = self.pre_n = 0
        self.dec_sum = self.gap_sum = self.wait_sum = self.pre_sum = 0.0
        self.dec_hist: dict[int, int] = {}  # 0.1 ms bins
        self.dec_ctx: dict[int, list] = {}  # decode context bucket -> [steps, ms sum]
        self.t_ids = None
        self.prev = None

    def record(self, kind: str, t_launch: float, t_collect: float, t_ids: float, ctx: int = 0) -> None:
        ms = (t_ids - t_launch) * 1e3
        if kind in ("decode", "spec"):
            self.dec_n += 1
            self.dec_sum += ms
            b = int(ms * 10)
            self.dec_hist[b] = self.dec_hist.get(b, 0) + 1
            c = self.dec_ctx.get(ctx)
            if c is None:
                c = self.dec_ctx[ctx] = [0, 0.0]
            c[0] += 1
            c[1] += ms
            self.wait_n += 1
            self.wait_sum += (t_ids - t_collect) * 1e3
            if self.prev in ("decode", "spec"):
                self.gap_n += 1
                self.gap_sum += (t_launch - self.t_ids) * 1e3
        else:
            self.pre_n += 1
            self.pre_sum += ms
        self.t_ids, self.prev = t_ids, kind

    def idle(self) -> None:
        self.prev = None

    def snapshot(self) -> dict:
        return dict(dec_n=self.dec_n, dec_sum=self.dec_sum, dec_hist=dict(self.dec_hist), gap_n=self.gap_n,
                    gap_sum=self.gap_sum, wait_n=self.wait_n, wait_sum=self.wait_sum, pre_n=self.pre_n,
                    pre_sum=self.pre_sum, dec_ctx={c: tuple(v) for c, v in self.dec_ctx.items()})


class Leader:
    """Rank 0's frontend side: wave admission gate, cancels, token and statistics reports."""

    STATS_EVERY_S = 2.0

    def __init__(self, link: LeaderLink, sched: ReplicaScheduler, log):
        self.link, self.sched, self.log = link, sched, log
        self.held: list[tuple[float, tuple]] = []  # adds not yet released to the replica: (arrival, event)
        self.capacity = sched.wave_capacity()  # held adds that fill a whole wave: released at once
        self.expect = 0  # adds the previous wave started with: a closed loop replaces them, so wait for as many
        self.last_arrival = 0.0
        self.idle_since = time.monotonic()
        self.was_idle = True
        self.timer = StepTimer()
        self.t_stats = 0.0

    # ------------------------------------------------------------------ admission gate
    def _deadline(self) -> float | None:
        """When the held adds may start a wave: the replica must be empty; then at once if they fill a whole wave,
        else once quiet (no arrival) for WAVE_QUIET_S after both the replica emptied and the last arrival, capped at
        WAVE_CAP_S after the wave could first start. While fewer adds are held than the previous wave started with
        (a closed-loop client replaces each finished request; the last replacement arrives only after the replica
        emptied), there is no quiet window: the wave waits for them up to the cap."""
        if not self.held or not self.sched.idle():
            return None
        n = len(self.held)
        if n >= self.capacity:
            return 0.0
        first = max(self.held[0][0], self.idle_since)
        if n < self.expect:
            return first + S.WAVE_CAP_S
        return min(max(self.last_arrival, self.idle_since) + S.WAVE_QUIET_S, first + S.WAVE_CAP_S)

    def _absorb(self, msgs, out: list) -> None:
        for m in msgs:
            kind = m[0]
            if kind == "add":
                now = time.monotonic()
                self.held.append((now, m))
                self.last_arrival = now
            elif kind == "cancel":
                for i, (_, a) in enumerate(self.held):
                    if a[1] == m[1]:
                        del self.held[i]
                        self.link.send(("freed", [m[1]]))
                        break
                else:
                    out.append(m)
            elif kind == "stop":
                out.append(m)

    def events(self, idle: bool) -> list:
        """This step's event batch. Busy: drain without blocking. Idle: wait for a message, the wave deadline or the
        1 s keep-alive (non-leaders block in the broadcast meanwhile)."""
        out: list = []
        t_end = time.monotonic() + (1.0 if idle else 0.0)
        while True:
            wait = 0.0
            if idle and not out:
                dl = self._deadline()
                wait = max(0.0, min(t_end, dl if dl is not None else t_end) - time.monotonic())
            self._absorb(self.link.recv(wait), out)
            dl = self._deadline()
            now = time.monotonic()
            if dl is not None and now >= dl:
                self._release(now)
                out.extend(m for _, m in self.held)
                self.held.clear()
            if out or not idle or now >= t_end:
                return out

    def _release(self, now: float) -> None:
        """Record the wave's size (the next wave waits for as many, see `_deadline`; a smaller wave after the cap
        lowers it) and log one line per wave start (O(1) per wave): size, reason and timing of the release."""
        n = len(self.held)
        why = "full" if n >= self.capacity else (
            "cap" if now >= max(self.held[0][0], self.idle_since) + S.WAVE_CAP_S else "quiet")
        self.expect = min(n, self.capacity)
        self.log(f"wave release: {n} adds ({why}) {(now - self.idle_since) * 1e3:.0f} ms after the replica emptied, "
                 f"{(now - self.held[0][0]) * 1e3:.0f} ms after the first, {(now - self.last_arrival) * 1e3:.0f} ms "
                 "after the last arrival")

    # ------------------------------------------------------------------ reports
    def after_step(self, plan, toks, t_launch: float, t_collect: float, t_ids: float) -> None:
        self.timer.record(plan.kind, t_launch, t_collect, t_ids, plan.shape[2])
        if toks:
            self.link.send(("tok", toks))
        if any(f is not None for _, _, f in toks) or t_ids - self.t_stats >= self.STATS_EVERY_S:
            self.send_stats()

    def after_events(self, freed: list) -> None:
        if freed:
            self.link.send(("freed", freed))
        idle = self.sched.idle()
        if idle and not self.was_idle:
            self.idle_since = time.monotonic()
            self.timer.idle()
            self.send_stats()
        self.was_idle = idle

    def send_stats(self) -> None:
        st = self.sched.stats
        d = dict(st.__dict__)
        d["decode_ctx_hist"] = dict(st.decode_ctx_hist)
        d.update(self.timer.snapshot())
        d["running"] = self.sched.n_admitted()
        d["queued"] = len(self.held) + len(self.sched.waiting)
        d["row_cap"] = self.sched.max_rows
        self.link.send(("stats", d))
        self.t_stats = time.monotonic()


def serve(eng, ecfg, rank: int, link, warmed, log, cap: int, fb=_DEFAULT) -> None:
    on_admit = eng.on_admit if S.stub_enabled() else None  # test-only: the CPU stub checks fed tokens per prompt
    spec = S.spec_config() if getattr(ecfg, "mtp_k", 0) else None
    sched = ReplicaScheduler(ecfg, S.EOS_IDS, chunk=S.CHUNK, max_rows=cap, warmed=warmed, on_admit=on_admit,
                             wave_capacity=S.profile().wave_capacity(getattr(ecfg, "pgroups", ecfg.dp), cap),
                             max_active=S.profile().max_active,
                             spec=spec)
    if spec is not None:
        return serve_spec(eng, sched, rank, link, log, cap)
    if fb is _DEFAULT:
        fb = pipeline_launcher(eng)
    log(f"serving with a row cap of {cap} per DP group (wave capacity {sched.wave_capacity()}), decode steps "
        f"{'pipelined' if fb is not None else 'synchronous'}")
    lead = Leader(link, sched, log) if rank == 0 else None
    exchange = Exchange(rank)
    perf = time.perf_counter
    gc.collect()
    gc.freeze()
    gc.disable()
    busy = False
    nxt = None  # plan 4: (plan, handle) of the pipelined decode step in flight (launched, not yet collected)
    while True:
        if nxt is not None:  # the step launched during the previous iteration; its effective start = previous ids
            plan, h = nxt
            nxt = None
            t_launch = t_ids
        else:
            plan = sched.plan()
            if plan is not None:
                busy = True
                t_launch = perf()
                h = eng.prefill_launch(plan.items) if plan.kind == "prefill" else eng.decode_launch(plan.items)
                if plan.kind == "prefill" and hasattr(h, "need_ids"):  # plan 1 prefill split: skip unused id exchange
                    h.need_ids = plan.need_ids
            elif busy:  # the replica just emptied: collect cycles while nothing is in flight
                busy = False
                gc.collect()
        if fb is not None and plan is not None and plan.kind == "decode":
            np_ = sched.plan_next(plan)
            if np_ is not None:
                nxt = (np_, fb(np_.items, h, np_.src))
        events = exchange(lead.events(plan is None) if lead else None)
        if plan is not None:
            t_collect = perf()
            ids = eng.collect(h)
            t_ids = perf()
            if tuple(h.shape) != plan.shape:
                raise RuntimeError(f"engine launched {h.shape}, scheduler planned {plan.shape}")
            h = None
            toks = sched.apply_tokens(plan, ids)
            if lead:
                lead.after_step(plan, toks, t_launch, t_collect, t_ids)
        freed = sched.apply_events(events)
        if lead:
            lead.after_events(freed)
        if any(ev[0] == "stop" for ev in events):
            if nxt is not None:  # never leave a launched step uncollected
                eng.collect(nxt[1])
            log("stop event: leaving the step loop")
            return


def serve_spec(eng, sched, rank: int, link, log, cap: int) -> None:
    """gpu-mtp plan 4: the step loop with MTP k = 1 iterations (both accept modes alike). An iteration in flight
    (`cur`) is read one loop late: plan_spec_next + launch of the next iteration (fed on device from cur's outputs),
    the event exchange, then cur's info read, its tokens committed (apply_spec), the events applied. Prefill steps and
    a wave's first iteration (fresh, host rows) are launched only when nothing is in flight."""
    sched.reset_spec_accounting()
    log(f"serving with a row cap of {cap} per DP group (wave capacity {sched.wave_capacity()}), MTP k {sched.k} spec "
        f"iterations, accept {sched.spec['mode']} (AL {sched.spec['al']})")
    lead = Leader(link, sched, log) if rank == 0 else None
    exchange = Exchange(rank)
    perf = time.perf_counter
    gc.collect()
    gc.freeze()
    gc.disable()
    busy = False
    cur = None  # (plan, handle, effective launch time) of the iteration in flight
    t_ids = perf()
    while True:
        h = None
        if cur is not None:
            plan, h, t_launch = cur
            cur = None
        else:
            plan = sched.plan()
            if plan is not None:
                busy = True
                t_launch = perf()
                h = eng.prefill_launch(plan.items) if plan.kind == "prefill" else eng.spec_launch(plan)
            elif busy:
                busy = False
                gc.collect()
        nxt = None
        if plan is not None and plan.kind == "spec":
            np_ = sched.plan_spec_next(plan)
            if np_ is not None:
                nxt = (np_, eng.spec_launch(np_, h))
        events = exchange(lead.events(plan is None) if lead else None)
        if plan is not None:
            t_collect = perf()
            if plan.kind == "prefill":
                toks = sched.apply_tokens(plan, eng.collect(h))
            else:
                toks = sched.apply_spec(plan, eng.spec_read(h))
            t_ids = perf()
            if tuple(h.shape) != plan.shape:
                raise RuntimeError(f"engine launched {h.shape}, scheduler planned {plan.shape}")
            h = None
            if lead:
                lead.after_step(plan, toks, t_launch, t_collect, t_ids)
        freed = sched.apply_events(events)
        if lead:
            lead.after_events(freed)
        if any(ev[0] == "stop" for ev in events):
            if nxt is not None:  # never leave a launched iteration unread
                eng.spec_read(nxt[1])
            log("stop event: leaving the step loop")
            return
        if nxt is not None:
            cur = (nxt[0], nxt[1], t_ids)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replica", type=int, required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--world", type=int, required=True)
    ap.add_argument("--master-port", type=int, required=True)
    ap.add_argument("--link-fd", type=int, default=-1)
    ap.add_argument("--parent-pid", type=int, default=0)
    args = ap.parse_args(argv)
    _die_with_parent(args.parent_pid)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)  # the evaluator's process-group SIGTERM ends a rank at once
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    log = _logger(f"r{args.replica}.{args.rank}")
    link = LeaderLink(args.link_fd) if args.link_fd >= 0 else None
    stage = "init"
    try:
        import datetime

        import torch
        import torch.distributed as dist

        torch.set_num_threads(int(os.environ.get("GLM_RANK_THREADS", "4")))
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{args.master_port}", rank=args.rank,
                                world_size=args.world, timeout=datetime.timedelta(hours=6))
        stage = "engine"
        ecfg = S.engine_config()
        # C1 plan 1 (decode_layout "l64"): the launch's ranks hold args.world / ecfg.world engine halves of ecfg.world
        # ranks each (today's prefill layout); rank r is rank r % ecfg.world of its half
        assert args.world % ecfg.world == 0 and (args.world == ecfg.world or ecfg.decode_layout == "l64"), (
            ecfg.world, args.world, ecfg.decode_layout)
        erank = args.rank % ecfg.world
        t0 = time.time()
        log(f"core {os.environ.get('NEURON_RT_VISIBLE_CORES')} building engine (rank {erank} of {ecfg.world}, "
            f"launch rank {args.rank} of {args.world}): {ecfg.to_dict()}")
        eng = build_engine(ecfg, erank, ecfg.world, log)
        total = 2 * len(S.warm_shapes(ecfg))
        if link:
            link.send(("warm", 0, total, "engine constructed", round(time.time() - t0, 1)))
        stage = "selftest"
        t_st = time.time()

        def st_progress(rec):  # leader: one progress message per passed case (keeps the stall watchdog fed)
            if link:
                link.send(("warm", 0, total, f"selftest {rec['name']} PASS rel_err {rec['rel_err']:.2e}",
                           rec["seconds"]))

        st = selftest.run_engine(eng, erank, ecfg.world, log, st_progress, stub=S.stub_enabled(),
                                 release=None if S.stub_enabled() else _release_quiet)
        _release(log, "self-test")
        if hasattr(eng, "alloc_pools"):
            eng.alloc_pools()  # stage 3d: the request caches, after the self-tests (build_engine defers them)
        stage = "warmup"
        t1 = time.time()
        warmed, timing = warmup(eng, ecfg, link, log)

        def det_progress(rec):  # leader: one progress message per determinism case (keeps the stall watchdog fed)
            if link:
                link.send(("warm", total, total, f"selftest {rec['name']} {'PASS' if rec['ok'] else 'FAIL'} "
                           f"({int(rec['rel_err'])} rank(s) differ)", rec["seconds"]))

        t_det = time.time()
        if not S.stub_enabled():
            _release_quiet()
        det = selftest.run_determinism(eng, ecfg, erank, log, det_progress, combine=replica_failures,
                                       gather=replica_gather, admit=eng.on_admit if S.stub_enabled() else None,
                                       stub=S.stub_enabled(), fb=pipeline_launcher(eng))
        t_det = time.time() - t_det
        prof = S.profile()
        if prof.rows_per_group is None:  # R1: the row cap from the probe
            cap, basis = cap_probe(eng, ecfg, erank, log)
        else:  # plan 27: a C<N> profile's fixed row cap; no probe (its shapes may be unwarmed, and N is fixed)
            cap = prof.rows_per_group
            basis = dict(row_cap=cap, medians_ms=None, samples_ms=None, rule=f"profile {prof.name}: fixed "
                         f"{cap} row(s) per DP group (ceil({prof.concurrency} / (replicas x dp))), no probe")
            log(f"profile {prof.name}: row cap {cap} per DP group, decode buckets {ecfg.decode_buckets}, no cap probe")
        _release(log, "warm-up")
        free_hbm = None
        if os.environ.get("GLM_PROBE_FREE_HBM") == "1" and not S.stub_enabled():  # c8-mtp plan 1 probes only
            got = [None] * dist.get_world_size()
            dist.all_gather_object(got, _free_hbm_gib(eng, log))
            free_hbm = dict(min_gib=min(got), max_gib=max(got), per_rank=got)
            log(f"free HBM after warm-up (allocate until refused): {free_hbm}")
        dist.all_reduce(torch.zeros(1))  # CPU barrier: every rank warmed, probed and holds the cap
        log(f"warm-up and cap probe done in {time.time() - t1:.0f} s")
        if link:
            link.send(("ready", dict(engine_s=round(t_st - t0, 1), selftest_s=round(t1 - t_st, 1),
                                     warmup_s=round(time.time() - t1, 1), warm_ms=timing, row_cap=cap,
                                     cap_probe=basis, selftest=st + det, determinism_s=round(t_det, 1),
                                     weight_bytes=getattr(eng, "weight_bytes", None), free_hbm_gib=free_hbm,
                                     pool_bytes=getattr(eng, "pool_bytes", None))))
        stage = "serve"
        serve(eng, ecfg, args.rank, link, warmed, log, cap)
    except BaseException as exc:  # noqa: BLE001 - report, then exit with the stage's code
        log(f"FAILED in {stage}: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
        if link:
            link.send(("error", stage, f"{type(exc).__name__}: {exc}"[:2000]))
        sys.stdout.flush()
        os._exit(EXIT_CODES[stage])
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

"""TEST-ONLY CPU stand-in for `glmflash.neuron.engine.engine.Engine`, used only when GLM_SERVICE_TEST_STUB=1.

Same launch/collect API and shapes as the engine, no model: request r's output is its own prompt P repeated (output
index k is P[k % len(P)]), so outputs depend only on the request itself and an EOS id inside the prompt produces a
natural EOS stop. The worker registers each slot's full prompt at admission (`on_admit`, wired only under the test
flag), and every launch is checked against it: prefill chunks must carry P[start:start + n] in order from 0 and cover
P[:L-1] (P when L == 1); every decode row must feed the next position of its slot with the token the model would see
there: P[L-1] at position L-1 (whose output is generated token 1), then output k-1 at position L-1+k. A prefill head
output is the first token only for a one-token prompt; any other chunk returns POISON, which no correct schedule
emits or feeds. Launch returns at once and `collect` sleeps until a fixed step time has passed, like a device step
overlapping host work.

Round 13: a handle also carries `streams`, a stand-in for the rank's final residual streams of its rows (bf16 [rows, 4]
from the fed tokens and positions of its tp row slice: slot-independent, so the startup determinism self-test sees
equal outputs for equal inputs). TEST-ONLY: GLM_SELFTEST_INJECT=<determinism case>:fail makes the LAST rank flip one
bit of its streams on every second launch of that case's kind (prefill / decode bucket 16 / 8, on slots > 0), i.e. a
nondeterministic rank the test must catch on every rank (combined over the replica).
"""

from __future__ import annotations

import os
import time

POISON = 0  # prefill head output of a chunk that does not end the prompt: never emitted, never fed back
INJECT_ENV = "GLM_SELFTEST_INJECT"  # = selftest.INJECT_ENV (this module stays importable without the self-test)
_NONDET_KINDS = {"determinism_prefill": "prefill", "determinism_decode_b16": "decode16",
                 "determinism_decode_b8": "decode8"}


class _Handle:
    __slots__ = ("kind", "out", "shape", "deadline", "streams", "collected")

    def __init__(self, kind, out, shape, deadline, streams=None):
        self.kind, self.out, self.shape, self.deadline, self.streams = kind, out, shape, deadline, streams
        self.collected = False


class StubEngine:
    def __init__(self, ecfg, rank: int, world: int, log=print):
        assert world == ecfg.world
        self.ecfg, self.rank, self.world, self.dp, self.log = ecfg, rank, world, ecfg.dp, log
        self.prompts: dict[tuple[int, int], list[int]] = {}  # (group, slot) -> full prompt of its request
        self.next_pos: dict[tuple[int, int], int] = {}  # (group, slot) -> next position to fill
        self.step_s = {"prefill": float(os.environ.get("GLM_STUB_PREFILL_MS", "40")) / 1e3,
                       "decode": float(os.environ.get("GLM_STUB_DECODE_MS", "20")) / 1e3}
        # decode steps of the 16-row bucket (the cap probe times them): default = the 8-row bucket's step time
        self.step_s["decode16"] = float(os.environ.get("GLM_STUB_DECODE16_MS", "0") or 0) / 1e3 or self.step_s["decode"]
        self.weight_bytes = 0
        self.pool_bytes = 0
        self.fail_warmup = os.environ.get("GLM_STUB_FAIL") == "warmup" and rank == world - 1
        bad, _, kind = os.environ.get(INJECT_ENV, "").partition(":")
        self.nondet = _NONDET_KINDS.get(bad) if (kind == "fail" and rank == world - 1) else None
        self.launches: dict[str, int] = {}  # launch kind -> launches on slots > 0 (the nondeterminism injection)

    def on_admit(self, group: int, slot: int, prompt) -> None:
        """Test-only hook: the scheduler admitted a request with `prompt` to (group, slot)."""
        assert 0 <= group < self.dp and slot > 0 and len(prompt) >= 1
        self.prompts[(group, slot)] = list(prompt)
        self.next_pos[(group, slot)] = 0

    def prefill_launch(self, items) -> _Handle:
        assert len(items) == self.dp
        if self.fail_warmup:
            raise RuntimeError("GLM_STUB_FAIL=warmup: injected warm-up failure")
        shape = ("prefill",) + self.ecfg.prefill_shape([(it.start, len(it.ids)) for it in items if it])
        out = []
        for g, it in enumerate(items):
            if it is None:
                out.append(None)
                continue
            if it.slot == 0:  # warm-up on the scratch slot
                out.append(0)
                continue
            p, key = self.prompts[(g, it.slot)], (g, it.slot)
            n, pre = len(it.ids), len(p) - 1 if len(p) >= 2 else len(p)
            assert it.start == self.next_pos[key], ("chunk out of order", g, it.slot, self.next_pos[key], it.start)
            assert 0 < n <= shape[1] and it.start + n <= pre, ("chunk beyond prompt[:L-1]", g, it.slot, it.start, n)
            assert list(it.ids) == p[it.start:it.start + n], ("chunk ids differ from the prompt", g, it.slot)
            self.next_pos[key] = it.start + n
            out.append(p[0] if it.start + n == len(p) else POISON)
        mine = items[self.rank // self.ecfg.tp]
        rows = [] if mine is None else [(t, mine.start + i) for i, t in enumerate(mine.ids)]
        streams = self._streams(rows + [(0, 0)] * (shape[1] - len(rows)), "prefill",
                                mine is not None and mine.slot > 0)
        return _Handle("prefill", out, shape, time.monotonic() + self.step_s["prefill"], streams)

    def decode_launch_fb(self, batches, prev: _Handle, src_rows) -> _Handle:
        """Plan 4: the pipelined decode launch (`glmflash.neuron.engine.pipeline.decode_launch_fb`): each row's fed
        token is `prev`'s output at the row's `src_rows` index (the stub's stand-in for the on-device gather), checked
        like any decode row; `prev` must not have been collected, and the step runs after it (serial device)."""
        assert prev.kind == "decode" and not getattr(prev, "collected", False), "prev must be uncollected decode"
        assert len(src_rows) == self.dp
        fed = []
        for g, rows in enumerate(batches):
            assert len(src_rows[g]) == len(rows)
            fed.append([r._replace(token=prev.out[g][j]) for r, j in zip(rows, src_rows[g])])
        h = self.decode_launch(fed)
        h.deadline = max(time.monotonic(), prev.deadline) + (h.deadline - time.monotonic())
        return h

    def decode_launch(self, batches) -> _Handle:
        assert len(batches) == self.dp
        shape = ("decode",) + self.ecfg.decode_shape(max(len(b) for b in batches),
                                                     max((r.pos for b in batches for r in b), default=0))
        assert max(len(b) for b in batches) <= shape[1]
        out = []
        for g, rows in enumerate(batches):
            res = []
            for r in rows:
                if r.slot == 0:  # warm-up
                    res.append(0)
                    continue
                p, key = self.prompts[(g, r.slot)], (g, r.slot)
                L, pre = len(p), len(p) - 1 if len(p) >= 2 else len(p)
                assert self.next_pos[key] >= pre and r.pos == self.next_pos[key], \
                    ("decode position out of order", g, r, self.next_pos[key], pre)
                k = r.pos - (L - 1)  # output index produced by feeding position r.pos
                want = p[L - 1] if k == 0 else p[(k - 1) % L]  # last prompt token, then output k-1
                assert r.token == want, ("fed token/position mismatch", g, r, L, want)
                assert r.pos < self.ecfg.cmax
                self.next_pos[key] = r.pos + 1
                res.append(p[k % L])
            out.append(res)
        step = self.step_s["decode16" if shape[1] >= 16 else "decode"]
        mine = batches[self.rank // self.ecfg.tp]
        rows = [(r.token, r.pos) for r in mine]
        streams = self._streams(rows + [(0, 0)] * (shape[1] - len(rows)), f"decode{shape[1]}",
                                any(r.slot > 0 for r in mine))
        return _Handle("decode", out, shape, time.monotonic() + step, streams)

    # ------------------------------------------------------------------ gpu-mtp plan 4: MTP k = 1 spec iterations
    def _model(self, g: int, slot: int, pos: int) -> int:
        """The stub model's greedy id after feeding position pos (output index pos - (L - 1))."""
        p = self.prompts[(g, slot)]
        return p[(pos - (len(p) - 1)) % len(p)]

    def _draft(self, g: int, slot: int, pos: int) -> int:
        """The stub MTP layer's draft for position pos: the model's token, deliberately wrong at every third
        position (so both acceptance outcomes occur)."""
        t = self._model(g, slot, pos - 1)
        return t if pos % 3 else 150000 + pos % 1000

    def spec_launch(self, plan, prev=None):
        """The engine's `spec_launch` (engine/spec.py) on the stub model: per live block of n = k + 1 rows (c - 1, y,
        d1 .. dk) from the host (fresh, checked like a decode row) or from prev's device state; a = the leading run of
        d_{j+1} == g_j (real) or a_in (synthetic); info (a, toks); next state (c + a, g_a, the stub's chained drafts)."""
        sp = plan.spec
        B, C = plan.shape[1], plan.shape[2]
        n = self.ecfg.mtp_k + 1
        k = n - 1
        P = B // n
        if prev is not None:
            assert prev.kind == "spec" and not prev.collected and prev.shape[1] >= B, "prev must be an unread spec"
        info, state = [], {}
        for g in range(self.dp):
            res = []
            for i in range(P):
                slot = sp["slots"][g][i]
                if not sp["live"][g][i] or slot == 0:
                    res.append((0,) * (n + 1))
                    continue
                key = (g, slot)
                if prev is None:
                    c1, y, *ds, _kj = sp["fresh"][g][i]
                    assert len(ds) == k, ("fresh row width", len(ds), k)
                    p = self.prompts[key]
                    L = len(p)
                    if c1 < L - 1:  # stage 3c: the prompt-tail pair (prompt[L - 2], prompt[L - 1])
                        assert (c1, y, ds[0]) == (L - 2, p[L - 2], p[L - 1]) and self.next_pos[key] == L - 2, \
                            ("prompt-tail pair", g, slot, c1, y, ds[0], self.next_pos[key])
                    else:
                        want = p[L - 1] if c1 == L - 1 else self._model(g, slot, c1 - 1)
                        assert y == want, ("fresh spec row token", g, slot, c1, y, want)
                else:
                    c1, y, ds = prev.streams[key]
                assert c1 >= self.next_pos[key] - 1, ("spec position went back", g, slot, c1, self.next_pos[key])
                gs = [self._model(g, slot, c1 + r) for r in range(n)]  # (c1 = L - 2: g0 = p[L - 1])
                if sp["use"][g][i]:
                    a = int(sp["a_in"][g][i])
                else:
                    a = 0
                    while a < k and ds[a] == gs[a]:
                        a += 1
                toks = tuple(ds[r] if r < a else gs[a] for r in range(n))
                res.append((a,) + toks)
                c2 = c1 + a + 1
                self.next_pos[key] = c2
                state[key] = (c2, toks[a], [self._draft(g, slot, c2 + 1 + j) for j in range(k)])
            info.append(res)
        h = _Handle("spec", info, ("spec", B, C), time.monotonic() + self.step_s["decode16"], state)
        if prev is not None:
            h.deadline = max(time.monotonic(), prev.deadline) + self.step_s["decode16"]
        return h

    def spec_read(self, h) -> list:
        return self.collect(h)

    def _streams(self, rows, kind: str, real: bool):
        """This rank's stand-in final streams: its tp slice of the group's (token, position) rows (padded to the
        bucket) as bf16 [rows / tp, 4]. TEST-ONLY nondeterminism (`self.nondet`): every second launch of that kind on
        slots > 0 flips the lowest bit of the first element."""
        import torch

        n = len(rows) // self.ecfg.tp
        t = self.rank % self.ecfg.tp
        mine = rows[t * n:(t + 1) * n]
        v = torch.tensor([[tok, pos, tok + pos, tok - pos] for tok, pos in mine], dtype=torch.float32)
        st = v.to(torch.bfloat16).view(n, 4)
        if real:
            c = self.launches[kind] = self.launches.get(kind, 0) + 1
            if kind == self.nondet and c % 2 == 0:
                bits = st.view(torch.int16).view(-1)
                bits[0] = bits[0] ^ 1
        return st

    def collect(self, h: _Handle) -> list:
        h.collected = True
        dt = h.deadline - time.monotonic()
        if dt > 0:
            time.sleep(dt)
        return h.out

"""Plan 13 (C1 MTP, stage 1): the speculative decode loop on the 64-rank latency layout (engine/l64.py), host side.

One iteration per verify for a request whose committed length is p (tokens 0 .. p-1, y = the token at p-1) and whose
k = MTP_K drafts d1..dk are known (dummy drafts [y] x k for a fresh request: a dummy that matches is still a real,
lossless acceptance):

  1. verify: ONE 4-row step of the request's slot (`L64Decode.launch_rows` with `kslots`) at positions p-1 .. p+k-1 with
     ids [y, d1 .. dk] -> greedy ids g0 .. gk and the rows' final streams. The KDA layers start from the request's
     current KDA slot j and store row i's post-row state into the request's other KSNAP - 1 KDA slots (outs[i]).
  2. real greedy acceptance (host): a = the leading run of d_{i+1} == g_i; commit d1 .. da, g_a (a + 1 tokens: exactly
     the plain greedy ids, every committed row having been fed the plain greedy prefix). The request's KDA slot
     becomes outs[a] (the state after row a = after position p-1+a, the last committed input).
  3. draft: the MTP layer over the verify's rows (`mtp_launch`: row i at p-1+i, token = the committed token after it,
     d_{i+1} for i < a and g_a for i = a; rows > a write garbage at positions the next verify rewrites) -> d1' from
     row a, then k - 1 one-row steps (`mtp_next`) at p+a, p+a+1, ... -> d2' .. dk'.
  Next iteration: p += a + 1, y = g_a, drafts d1' .. dk'.

The host reads the verify's ids and the drafts each iteration. Stats: verifies, committed tokens, the acceptance
histogram, AL = committed / verifies.

accept "synthetic" (task glm-8k1k-c1-mtp's measure, GLM_MTP_ACCEPT=synthetic): the same drafts and verify run; only
the decision differs: n = a + 1 committed tokens (the first a real drafts + the verify's token g_a) with n from
deterministic error diffusion over the run, n = clamp(round(AL (S + 1) - C), 1, k + 1) after S steps that committed C
tokens; `debit` takes back the tokens the scheduler dropped past a request's end (max_tokens / EOS), so C counts the
tokens actually appended and C / S stays within 1 / S of AL. A request's first verify (dummy drafts, not the MTP
layer's) commits only g_0 in both modes' synthetic accounting (no dummy token is ever committed).

Plan 3 of glm-8k1k-c1-mtp (l64.MTP_PREFILL, default): the prefill layout runs the MTP layer over the prompt (its caches
hold positions 0 .. p - 2 after the handoff, with the hidden h_{p-2}), so a request's first drafts come from the MTP
layer at p - 2 with token y (`L64Decode.mtp_first`, one launch before the first verify) and its first verify is an
ordinary step (real drafts; synthetic: a from the diffusion). Dummy first drafts remain only with MTP_PREFILL off.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch

from . import l64 as L


def accept_count(drafts, targets) -> int:
    """Real greedy acceptance: the leading run of drafts[i] == targets[i]."""
    a = 0
    for d, g in zip(drafts, targets):
        if d != g:
            break
        a += 1
    return a


@dataclass
class SpecState:
    p: int  # committed length (y = the token at p - 1)
    j: int = 0  # the request's current KDA slot index (0 .. KSNAP - 1)
    drafts: list | None = None  # host ids of the next verify's drafts (None: dummy)
    ahead: dict | None = None  # synthetic: the next iteration, already launched (`SpecDriver._launch`)
    hidden: bool = False  # plan 3 (MTP_PREFILL): the first drafts come from the MTP layer at p - 2 (`mtp_first`)


@dataclass
class SpecStats:
    verifies: int = 0
    committed: int = 0
    drafts: int = 0  # MTP launches (extend + one-row steps)
    hist: list = field(default_factory=lambda: [0] * (L.MTP_K + 1))  # accepted drafts per verify

    @property
    def al(self) -> float:
        return self.committed / max(1, self.verifies)

    def to_dict(self) -> dict:
        return dict(spec_verify_steps=self.verifies, spec_committed_tokens=self.committed,
                    spec_draft_steps=self.drafts, spec_accept_hist=list(self.hist), spec_al_mean=round(self.al, 4))


class SpecDriver:
    """The speculative loop of one `L64Decode` (every rank runs the same calls with the same host values: the
    verify's ids are equal on every rank, so is the acceptance)."""

    def __init__(self, l64, k: int = L.MTP_K, accept: str = "real", al: float | None = None):
        assert l64.mtp and k + 2 <= L.KSNAP, (l64.mtp, k, L.KSNAP)
        assert accept in ("real", "synthetic") and (accept == "real" or 1.0 <= al <= k + 1), (accept, al)
        self.l64, self.k, self.accept, self.al = l64, k, accept, al
        self.syn_steps, self.syn_committed = 0, 0  # synthetic: the error diffusion's run totals
        self.state: dict[int, SpecState] = {}
        self.stats = SpecStats(hist=[0] * (k + 1))
        self._dev = {}

    def _i32(self, key, vals):
        return self.l64._staged(("spec", key), tuple(int(v) for v in vals))

    def start(self, slot: int, p: int, pend: deque, reset_mtp: bool = True, hidden: bool = False) -> None:
        """A new request on `slot` whose KDA state sits in KDA slot j 0 (the handoff's / the plain decode's) and whose
        committed length is p. reset_mtp: zero the slot's MTP caches and hidden (no state of an earlier request).
        hidden (plan 3, MTP_PREFILL): the slot's MTP caches hold positions 0 .. p - 2 and its hidden buffer h_{p-2}
        (the handoff's, or zeros after reset_mtp): the first drafts come from the MTP layer (`mtp_first`), not
        dummies."""
        old = self.state.get(slot)
        if old is not None and old.ahead is not None:  # a zombie iteration of the slot's previous request: let it run
            from .. import runtime as rt  # before its inputs are released

            rt.wait(old.ahead["info"] if "info" in old.ahead else old.ahead["nxt"])
        self.state[slot] = SpecState(p=p, hidden=bool(hidden) and p >= 2)
        if reset_mtp:
            self.l64.mtp_reset(slot, pend)

    def _first_drafts(self, st: SpecState, slot: int, p: int, y: int, Cb: int, pend: deque, keep: list):
        """Plan 3: the first verify's ids [y, d1 .. dk] (device) from the MTP layer at p - 2 (`L64Decode.mtp_first`)."""
        yd = torch.tensor([y], dtype=torch.int32).to(self.l64.dev)
        st.hidden = False
        return self.l64.mtp_first(yd, slot, p, self.k, Cb, pend, keep=keep)

    def _syn_a(self, dummy: bool, pending: int = 0, pend_n: int = 0) -> int:
        """Synthetic: the accepted drafts of the next step from the error diffusion (pending / pend_n: a launched,
        not yet counted step's 1 / its committed tokens)."""
        if dummy:  # dummy drafts: commit only the verify's own token
            return 0
        n = int(self.al * (self.syn_steps + pending + 1) - (self.syn_committed + pend_n) + 0.5)
        return min(max(n, 1), self.k + 1) - 1

    def _launch(self, st: SpecState, slot: int, p: int, vids, a: int | None, pend: deque):
        """Launch one iteration at committed length p with verify ids vids [k + 1] (device). a None (real mode): read
        the verify's ids, decide a on the host, then draft; else (synthetic) draft with the given a, no host read.
        Moves st.j to the KDA slot after row a. -> dict(p, a, g (device), g_host (real), nxt (device [k + 1]: g_a +
        the next drafts))."""
        l64, k = self.l64, self.k
        keep: list = []  # every input the launches read, held until the iteration's ids are read back
        others = [j for j in range(L.KSNAP) if j != st.j][:k + 1]
        kin = l64.slot(l64.kslot(slot, st.j))
        kout = self._i32(("kout", slot, st.j), [l64.kslot(slot, j) for j in others])
        rows = [(slot, p - 1 + i) for i in range(k + 1)]
        g_dev, _mg, _ = l64.launch_rows(vids, rows, pend, keep=keep, kslots=(kin, kout))
        streams = l64.last_streams
        g_host = None
        if a is None:
            g_host = [int(v) for v in g_dev.cpu().tolist()]
            a = accept_count(st.drafts, g_host[:k]) if st.drafts is not None else 0
        st.j = others[a]
        idx = self._i32(("ext", a), [i if i < a else k + a for i in range(k + 1)])
        sel = self._i32(("sel", a), [a])
        if L.DRAFT1 and k > 1 and hasattr(l64, "mtp_draft"):  # plan 2 (c1-mtp): the draft chain in one launch
            rows1 = [(slot, p + a + i - 1) for i in range(1, k)]
            acc = l64.mtp_draft(vids, g_dev, idx, sel, self._i32(("sel", 0), [0]), streams, rows, rows1, pend,
                                keep=keep)
            keep += [vids, g_dev, acc]
            return dict(p=p, a=a, g=g_dev, g_host=g_host, nxt=acc, keep=keep)
        d_ids, _, z, acc = l64.mtp_ext(vids, g_dev, idx, sel, streams, rows, pend, keep=keep)
        prev = (d_ids, z)
        for i in range(1, k):
            n_ids, _, nz, acc = l64.mtp_next_acc(prev[0], prev[1], sel, acc, slot, p + a + i - 1, pend, keep=keep)
            prev = (n_ids, nz)
            sel = self._i32(("sel", 0), [0])
        keep += [vids, g_dev, acc]
        return dict(p=p, a=a, g=g_dev, g_host=g_host, nxt=acc, keep=keep)

    # ------------------------------------------------------------------ plan 2 (c1-mtp): device acceptance
    def _a_input(self, dummy: bool, pending: int, pend_n: int):
        """(a_in, use_in) device int32 [1] of an iteration about to launch: synthetic -> the diffusion's target (dummy
        drafts: 0), use 1; real -> (0, 0): the device's match length decides."""
        if self.accept == "real":
            return self._i32(("ain", 0), [0]), self._i32(("use", 0), [0]), None
        a = self._syn_a(dummy, pending, pend_n)
        return self._i32(("ain", a), [a]), self._i32(("use", 1), [1]), a

    def _launch_dev(self, st: SpecState, slot: int, src: dict | None, p_lo: int, pending: int, pend_n: int, y: int,
                    pend: deque):
        """Launch one verify + `spec_draft` iteration. src None: a fresh request at committed length p_lo (host
        inputs: ids [y] + dummies, positions, KDA slot st.j); else the in-flight iteration src's device outputs (its
        committed length is unknown here, in [p_lo + 1, p_lo + k + 1]: Cb from the bound). -> dict(nxt..., info, a_syn
        (synthetic: the host's a), keep)."""
        l64, k = self.l64, self.k
        keep: list = []
        kall = self._i32(("kall", slot), [l64.kslot(slot, j) for j in range(L.KSNAP)])
        dummy = src is None
        if src is None:
            others = [j for j in range(L.KSNAP) if j != st.j][:k + 1]
            start = torch.tensor([p_lo - 1 + i for i in range(k + 1)], dtype=torch.int32).to(l64.dev)
            nv = torch.tensor([1 if p_lo - 1 + i < l64.cmax else 0 for i in range(k + 1)], dtype=torch.int32).to(l64.dev)
            kin = l64.slot(l64.kslot(slot, st.j))
            kout = self._i32(("kout", slot, st.j), [l64.kslot(slot, j) for j in others])
            hi = p_lo + 2 * k - 1  # the last MTP one-row position (a <= k)
            if st.hidden:  # plan 3: real first drafts from the MTP layer at p - 2 (its Cb: the verify's bound)
                vids = self._first_drafts(st, slot, p_lo, y, l64.bucket(min(hi, l64.cmax - 1)), pend, keep)
                dummy = False
            else:
                vids = torch.tensor([y] + [y] * k, dtype=torch.int32).to(l64.dev)
        else:
            vids, start, nv, kin, kout = src["acc"], src["start"], src["nv"], src["kin"], src["kout"]
            hi = p_lo + k + 1 + 2 * k - 1
        a_in, use_in, a_syn = self._a_input(dummy, pending, pend_n)
        Cb = l64.bucket(min(hi, l64.cmax - 1))
        if L.VFOLD and hasattr(l64, "vspec"):  # plan 3: the verify and the draft chain in one launch
            g_dev, acc, s2, nv2, kin2, kout2, info = l64.vspec(vids, slot, start, nv, Cb, kin, kout, kall, a_in, use_in,
                                                               pend, keep=keep)
        else:
            rows = [(slot, 0)] * (k + 1)  # (the slots; positions on device)
            g_dev, _mg, _ = l64.launch_rows(vids, rows, pend, keep=keep, kslots=(kin, kout), dev=(start, nv, Cb))
            acc, s2, nv2, kin2, kout2, info = l64.spec_draft(vids, g_dev, start, kout, kall, a_in, use_in,
                                                             l64.last_streams, slot, Cb, pend, keep=keep)
        keep += [vids, start, nv, kin, kout, g_dev, acc, s2, nv2, kin2, kout2, info]
        return dict(acc=acc, start=s2, nv=nv2, kin=kin2, kout=kout2, info=info, a_syn=a_syn, keep=keep)

    def _step_dev(self, slot: int, p: int, y: int, pend: deque) -> list[int]:
        """DEVACC: both modes keep one iteration in flight: launch the next iteration from the current one's device
        outputs, then read the current one's (a, tokens) (one iteration late)."""
        k = self.k
        st = self.state.get(slot)
        if st is None or st.p != p:
            raise RuntimeError(f"spec state of slot {slot}: {st} at p {p}")
        cur = st.ahead
        if cur is None:
            cur = self._launch_dev(st, slot, None, p, 0, 0, y, pend)
        pa = cur["a_syn"]  # synthetic: the in-flight iteration's a is the host's (real: unknown until read)
        st.ahead = self._launch_dev(st, slot, cur, p, 1, 0 if pa is None else pa + 1, y, pend)
        info = [int(v) for v in cur["info"].cpu().tolist()]  # (the iteration has run: its inputs may be released)
        a = info[0]
        assert 0 <= a <= k and (pa is None or a == pa), (info, pa)
        commit = info[1:a + 2]
        self.syn_steps += 1
        self.syn_committed += a + 1
        st.p = p + a + 1
        s = self.stats
        s.verifies += 1
        s.committed += a + 1
        s.drafts += k
        s.hist[a] += 1
        return commit

    def step(self, slot: int, p: int, y: int, pend: deque, keep: list | None = None) -> list[int]:
        """One verify + draft iteration of the request on `slot` at committed length p (y = token p - 1) -> the
        committed tokens (1 .. k + 1). Synthetic mode keeps one iteration in flight: before reading this iteration's
        ids it launches the next one (its verify ids gathered on device: g_a + the new drafts; its a from the
        diffusion), so the device never waits for the host; a request that ends leaves that iteration a zombie (its
        writes land in the request's own slots, which the next request's handoff / MTP reset rewrite)."""
        if L.DEVACC:
            return self._step_dev(slot, p, y, pend)
        l64, k = self.l64, self.k
        st = self.state.get(slot)
        if st is None or st.p != p:
            raise RuntimeError(f"spec state of slot {slot}: {st} at p {p}")
        cur = st.ahead if st.ahead is not None and st.ahead["p"] == p else None
        st.ahead = None
        if cur is None:
            if st.hidden and st.drafts is None:  # plan 3: the first drafts from the MTP layer at p - 2
                acc = self._first_drafts(st, slot, p, y, l64.bucket(min(p + 2 * k - 1, l64.cmax - 1)), pend, [])
                st.drafts = [int(v) for v in acc.cpu().tolist()[1:]]
            vids = torch.tensor([y] + list(st.drafts if st.drafts is not None else [y] * k),
                                dtype=torch.int32).to(l64.dev)
            a0 = None if self.accept == "real" else self._syn_a(st.drafts is None)
            cur = self._launch(st, slot, p, vids, a0, pend)
        a = cur["a"]
        if self.accept == "synthetic":  # the next iteration, launched before this one's ids are read
            st.ahead = self._launch(st, slot, p + a + 1, cur["nxt"], self._syn_a(False, 1, a + 1), pend)
        g = cur["g_host"] if cur["g_host"] is not None else [int(v) for v in cur["g"].cpu().tolist()]
        nxt = [int(v) for v in cur["nxt"].cpu().tolist()]  # (the iteration has run: its inputs may be released)
        assert nxt[0] == g[a], (nxt, g, a)
        fed = st.drafts if st.drafts is not None else [y] * k
        commit = list(fed[:a]) + [g[a]]
        self.syn_steps += 1
        self.syn_committed += a + 1
        st.p, st.drafts = p + a + 1, nxt[1:]
        s = self.stats
        s.verifies += 1
        s.committed += a + 1
        s.drafts += k
        s.hist[a] += 1
        return commit

    def reset_accounting(self) -> None:
        """Start the synthetic error diffusion afresh (the service calls it when it starts serving)."""
        self.syn_steps, self.syn_committed = 0, 0

    def debit(self, n: int) -> None:
        """Synthetic accounting: n committed tokens of the last step were dropped (past the request's end)."""
        self.syn_committed -= n

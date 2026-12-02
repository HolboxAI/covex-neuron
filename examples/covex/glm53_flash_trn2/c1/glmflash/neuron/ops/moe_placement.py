"""Round 13 (plan step 1, done deterministically): expert placement of the MoE layers, 9 experts per EP rank, no
replicas (moe.md "Expert placement (round 13)").

`moe_placement.json` is a byte copy of the shipped table `campaigns/glm8k1k/round13/tick13/placement_r13.json` (Tick 13:
fitted on round 12's seed-1 routing dump, validated on seed 0, the evaluator's prompts). It is loaded and validated
here once per process, never recomputed. Per MoE layer L (3..44, key str(L)) and EP rank r (0..31, the rank within a
replica; both replicas use the same table), `experts(L, r)` is the list of the 9 global expert ids rank r holds, in
table order: slot s of the rank's stacked experts (`moe.shard_ffn`) is expert experts(L, r)[s]. The 32 lists of a layer
are a partition of 0..287. This replaces the contiguous placement (rank r held experts 9r..9r+8, `e0` = 9r); every
kernel keeps round 11's shapes (E_L = 9).

Device tensor per (layer, rank): `slot_ids` [9] fp32, the global id of each slot (`slot_ids`; the same shape and dtype
on every rank, so all ranks share one compiled graph: the per-rank placement enters only as this tensor, as `e0` did
before). The in-graph slot mapping (`moe.local_affinities_dense` at decode, `moe.local_affinities` at prefill) is an
fp32 compare of the routing ids against `slot_ids` plus `where`: ids < 2^24 are exact in fp32, and the top-8 ids of a
row are distinct, so each (row, slot) sums at most one nonzero term (exact). No integer compare, scatter or host read.

`python_affinities` is the plain-Python reference of that mapping, built from the table's lists only (independent of
the tensor code): the CPU tests and the startup self-test (`moe_m32_router` / `moe_m64_router`) compare the device
mapping against it bit for bit.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import torch

TABLE = Path(__file__).with_name("moe_placement.json")
SOURCE = "campaigns/glm8k1k/round13/tick13/placement_r13.json"  # the shipped table (TABLE is its byte copy)
VERSION = 2
N_EXPERTS = 288
EP_RANKS = 32  # EP ranks per replica (world 32); a MoE shard at any other world raises (moe.shard_ffn)
EXPERTS_PER_RANK = 9  # E_L: round 11's kernel shapes (no replica slot)
REPLICAS_PER_RANK = 0
MOE_LAYERS = tuple(range(3, 45))


def validate(d: dict) -> dict:
    """The table's integrity (raises ValueError): the header (version 2, 288 experts, 32 EP ranks, 9 experts per rank,
    0 replicas per rank), the MoE layers 3..44 as keys, per layer 32 lists of 9 expert ids forming a partition of
    0..287. -> {layer: ((9 ids) x 32)} (tuples, table order)."""

    def check(ok, msg):
        if not ok:
            raise ValueError(f"moe placement table: {msg}")

    head = {"version": VERSION, "experts": N_EXPERTS, "ep_ranks": EP_RANKS, "experts_per_rank": EXPERTS_PER_RANK,
            "replicas_per_rank": REPLICAS_PER_RANK}
    got = {k: d.get(k) for k in head}
    check(all(type(got[k]) is int and got[k] == v for k, v in head.items()), f"header {got} != {head}")
    layers = d.get("layers")
    check(isinstance(layers, dict) and sorted(layers) == sorted(str(L) for L in MOE_LAYERS),
          f"layer keys {sorted(layers or {}, key=str)} != the MoE layers 3..44")
    out = {}
    for L in MOE_LAYERS:
        t = layers[str(L)]
        check(isinstance(t, dict) and set(t) == {"experts"}, f"layer {L}: expected exactly the key 'experts'")
        ex = t["experts"]
        check(isinstance(ex, list) and len(ex) == EP_RANKS
              and all(isinstance(r, list) and len(r) == EXPERTS_PER_RANK for r in ex),
              f"layer {L}: experts must be {EP_RANKS} lists of {EXPERTS_PER_RANK} ids")
        flat = [e for r in ex for e in r]
        check(all(type(e) is int for e in flat), f"layer {L}: expert ids must be ints")
        check(sorted(flat) == list(range(N_EXPERTS)), f"layer {L}: the 32 lists are not a partition of 0..287")
        out[L] = tuple(tuple(r) for r in ex)
    return out


@functools.lru_cache(maxsize=None)
def table(path: str | None = None) -> dict:
    """{layer: ((9 ids) x 32)} of the engine's table (default `TABLE`), loaded and validated once per process."""
    return validate(json.loads(Path(path or TABLE).read_text()))


def experts(L: int, rank: int) -> list[int]:
    """The 9 global expert ids EP rank `rank` (0..31, the rank within a replica) holds in MoE layer L, in table order
    (slot s = experts(L, rank)[s])."""
    if L not in MOE_LAYERS:
        raise KeyError(f"layer {L} is not a MoE layer (3..44)")
    if not 0 <= rank < EP_RANKS:
        raise ValueError(f"EP rank {rank} outside 0..{EP_RANKS - 1}")
    return list(table()[L][rank])


def owner(L: int) -> dict:
    """{global expert id: the EP rank that holds it} of MoE layer L."""
    return {e: r for r in range(EP_RANKS) for e in experts(L, r)}


def slot_ids(L: int, rank: int) -> torch.Tensor:
    """The device tensor of (layer L, EP rank `rank`): [9] fp32, the global id of each slot (exact in fp32)."""
    return torch.tensor(experts(L, rank), dtype=torch.float32)


def python_affinities(wts, ids, L: int, rank: int) -> torch.Tensor:
    """Plain-Python reference of the slot mapping from the table's lists (no tensor op): aff [M, 9] fp32 with aff[t, s]
    = the routing weight row t gives expert experts(L, rank)[s] (0 if unselected). wts / ids: [M, k] tensors or nested
    lists (the top-k ids of a row are distinct)."""
    slot_of = {e: s for s, e in enumerate(experts(L, rank))}
    ids_l = [[int(e) for e in row] for row in (ids.tolist() if hasattr(ids, "tolist") else ids)]
    wts_l = [[float(v) for v in row] for row in (wts.float().tolist() if hasattr(wts, "tolist") else wts)]
    out = []
    for row, wrow in zip(ids_l, wts_l):
        a = [0.0] * EXPERTS_PER_RANK
        for e, v in zip(row, wrow):
            s = slot_of.get(e)
            if s is not None:
                a[s] += v  # fp32 value -> Python float -> fp32: exact (one term per slot)
        out.append(a)
    return torch.tensor(out, dtype=torch.float32).view(len(ids_l), EXPERTS_PER_RANK)


# --------------------------------------------------------------------------------------------- prefill copy slot (plan 14)
#
# Prefill only: every EP rank holds one more expert per MoE layer, a COPY of an expert another rank holds, named by the
# static table `moe_prefill_copies.json` (32 copies per layer; the decode table above and every decode path are
# unchanged: decode keeps the 9 table slots). At prefill the rank's slots are its 9 table experts plus the copy (E_L 10,
# `prefill_experts`). An expert e held by P_e ranks (its table rank, part j = 0, and its c_e copies, parts j = 1..c_e in
# ascending EP rank) has its routed rows of every prefill FFN call split among them by the row's position in its chunk:
# gathered row t (group g's rows are [g * POS_PERIOD, (g + 1) * POS_PERIOD): the engine's prefill chunk, whose start is
# a multiple of it) goes to the holder with
#     j == (t mod POS_PERIOD) mod P_e
# Exactly one holder takes each (row, expert) pair; the rule reads only the row's own position, so the rank that computes
# a token's expert (and hence the fp32 world sum of its partials) does not depend on the other rows of the call
# (isolation: concurrent = sequential, bit for bit as in the parent) and is deterministic. With positions interleaved,
# each holder gets ~n_e / P_e of the expert's rows. The rule enters the graph as a static per-rank 0/1 mask
# `pf_keep` [POS_PERIOD, 10] (built here on the host in integers): no division or modulo on the device.

POS_PERIOD = 4096  # rows per DP group of a prefill FFN call (settings.CHUNK, the only prefill bucket)
PREFILL_TABLE = Path(__file__).with_name("moe_prefill_copies.json")
PREFILL_VERSION = 1
COPY_SLOTS_PER_RANK = 1
PREFILL_SLOTS = EXPERTS_PER_RANK + COPY_SLOTS_PER_RANK  # 10


def validate_prefill(d: dict) -> dict:
    """The copy table's integrity (raises ValueError): header (version 1, 288 experts, 32 EP ranks, 1 copy slot per
    rank), the MoE layers 3..44, per layer 32 copy expert ids (one per rank), each a valid expert id that the rank does
    not already hold in the decode table. -> {layer: (32 ids)}."""

    def check(ok, msg):
        if not ok:
            raise ValueError(f"moe prefill copy table: {msg}")

    head = {"version": PREFILL_VERSION, "experts": N_EXPERTS, "ep_ranks": EP_RANKS,
            "copy_slots_per_rank": COPY_SLOTS_PER_RANK}
    got = {k: d.get(k) for k in head}
    check(all(type(got[k]) is int and got[k] == v for k, v in head.items()), f"header {got} != {head}")
    layers = d.get("layers")
    check(isinstance(layers, dict) and sorted(layers) == sorted(str(L) for L in MOE_LAYERS),
          f"layer keys {sorted(layers or {}, key=str)} != the MoE layers 3..44")
    out = {}
    for L in MOE_LAYERS:
        t = layers[str(L)]
        check(isinstance(t, dict) and set(t) == {"copy"}, f"layer {L}: expected exactly the key 'copy'")
        cp = t["copy"]
        check(isinstance(cp, list) and len(cp) == EP_RANKS and all(type(e) is int for e in cp),
              f"layer {L}: copy must be {EP_RANKS} expert ids")
        check(all(0 <= e < N_EXPERTS for e in cp), f"layer {L}: copy ids outside 0..{N_EXPERTS - 1}")
        check(all(cp[r] not in experts(L, r) for r in range(EP_RANKS)),
              f"layer {L}: a rank's copy is an expert it already holds")
        out[L] = tuple(cp)
    return out


@functools.lru_cache(maxsize=None)
def prefill_table(path: str | None = None) -> dict:
    """{layer: (32 copy ids)} of the copy table (default `PREFILL_TABLE`), loaded and validated once per process."""
    return validate_prefill(json.loads(Path(path or PREFILL_TABLE).read_text()))


def copy_expert(L: int, rank: int) -> int:
    """The global id of the expert EP rank `rank` holds in its prefill copy slot (slot 9) of MoE layer L."""
    experts(L, rank)  # range checks
    return prefill_table()[L][rank]


def prefill_experts(L: int, rank: int) -> list[int]:
    """The 10 prefill slots of (L, rank): the 9 decode-table experts in table order, then the copy."""
    return experts(L, rank) + [copy_expert(L, rank)]


def holders(L: int) -> dict:
    """{expert: [EP ranks holding it at prefill]}: its table rank first, then the copy holders in ascending rank (the
    order defines the part index j)."""
    out = {e: [r] for r in range(EP_RANKS) for e in experts(L, r)}
    for r, e in enumerate(prefill_table()[L]):
        out[e].append(r)
    return out


def prefill_parts(L: int, rank: int) -> tuple[list[int], list[int]]:
    """(part index j, parts P) of each of the 10 prefill slots of (L, rank) (see the section comment)."""
    h = holders(L)
    js, ps = [], []
    for s, e in enumerate(prefill_experts(L, rank)):
        rs = h[e]
        js.append(0 if s < EXPERTS_PER_RANK else rs.index(rank, 1))
        ps.append(len(rs))
    return js, ps


def prefill_keep(L: int, rank: int) -> torch.Tensor:
    """[POS_PERIOD, 10] fp32 0/1: keep[p, s] = 1 iff this rank computes rows at chunk position p of its slot s's expert
    (p mod P_s == j_s; a slot of an uncopied expert keeps every row)."""
    js, ps = prefill_parts(L, rank)
    p = torch.arange(POS_PERIOD, dtype=torch.int64).view(-1, 1)
    return ((p % torch.tensor(ps).view(1, -1)) == torch.tensor(js).view(1, -1)).to(torch.float32)


def prefill_slot_tensors(L: int, rank: int) -> dict:
    """The device tensors of (L, rank)'s prefill slots (the same shapes on every rank, so all ranks share one compiled
    graph): pf_slot_ids [10] fp32 (global ids, exact) and pf_keep [POS_PERIOD, 10] fp32 (`prefill_keep`)."""
    return {"pf_slot_ids": torch.tensor(prefill_experts(L, rank), dtype=torch.float32),
            "pf_keep": prefill_keep(L, rank)}


def python_prefill_affinities(wts, ids, L: int, rank: int) -> torch.Tensor:
    """Plain-Python reference of the prefill mapping with the copy slot: aff [M, 10] fp32, aff[t, s] = the routing
    weight row t gives expert prefill_experts(L, rank)[s] if (t mod POS_PERIOD) mod P_s == j_s, else 0. Built from the
    tables' lists only."""
    pe = prefill_experts(L, rank)
    js, ps = prefill_parts(L, rank)
    ids_l = [[int(e) for e in row] for row in (ids.tolist() if hasattr(ids, "tolist") else ids)]
    wts_l = [[float(v) for v in row] for row in (wts.float().tolist() if hasattr(wts, "tolist") else wts)]
    out = []
    for t, (row, wrow) in enumerate(zip(ids_l, wts_l)):
        a = [0.0] * PREFILL_SLOTS
        p = t % POS_PERIOD
        for e, v in zip(row, wrow):
            for s, es in enumerate(pe):
                if es == e and p % ps[s] == js[s]:
                    a[s] += v  # one term per slot (top-k ids distinct): exact
        out.append(a)
    return torch.tensor(out, dtype=torch.float32).view(len(ids_l), PREFILL_SLOTS)

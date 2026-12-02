"""Engine configuration: layout, buckets, pool sizes. Pool sizes and buckets are compiled shapes: keep them fixed
across runs so the persistent compile cache is reused."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

# gpu-mtp plan 4 stage 3d: KDA slots per request slot with the MTP k = 1 verify (the current state + the rejected-draft
# snapshot; the accepted state is stored in place). engine/spec.next_state rotates over kall [P, R]. c8-mtp plan 1:
# R = k + 1 (`EngineConfig.kda_ring`); KDA_RING is the k = 1 value, kept for old callers.
KDA_RING = 2


@dataclass(frozen=True)
class EngineConfig:
    world: int = 32  # ranks of one replica (one process per LNC2 logical core)
    tp: int = 8  # attention TP group size; dp = world // tp attention-DP groups
    layers: tuple[int, ...] | None = None  # None = all 45 (a truncated list is for tests)
    slots: int = 33  # request slots per DP group (slot 0 = scratch)
    cmax: int = 10240  # per-slot DSA cache length (prompt + completion <= cmax)
    prefill_buckets: tuple[int, ...] = (512, 2048)  # chunk rows per DP group (multiples of tp and of 64)
    decode_buckets: tuple[int, ...] = (8, 16, 32)  # decode rows per DP group (multiples of tp)
    context_buckets: tuple[int, ...] = (2048, 4096, 8192, 10240)  # DSA context read [:C] (multiples of 128)
    mix_dtype: str = "bf16"  # mHC projection precision ("fp32" = reference)
    ffn_impl: str = "auto"
    impls: dict = field(default_factory=dict)  # optional per-op implementation overrides
    # C1 plan 1: "dp" (today's: decode on this layout) | "l64" (prefill on this layout; decode on the 64-rank latency
    # replica over every core of the launch, engine/l64.py; this layout is one of the two 32-rank halves)
    decode_layout: str = "dp"
    # C2 / C4 plan 1: the latency layout's decode row bucket (every "l64" step runs this many rows, padded); 1 = C1
    l64_rows: int = 1
    # C1 / C2 / C4 plan 1 (prefill split): the launch's prefill halves of `world` ranks each ("l64": 2). The scheduler's
    # groups are the `pgroups` = dp x halves (half, group) pairs, interleaved: scheduler group v is group v // halves of
    # half v % halves, so the least-loaded placement alternates halves (C2: one request per half; C4: two per half) and
    # each half prefills its own requests' chunks.
    halves: int = 1
    # gpu-mtp plan 4 stage 3: MTP draft tokens per verify (0 = no MTP; 1 = the C 128 k = 1 verify, engine/spec.py).
    # With k 1 every request slot s (1 .. slots - 1) owns KDA_RING = 2 KDA slots s, s + (slots - 1) (`kda_slots`): the
    # verify reads the current one, stores the post-row-0 snapshot (a rejected draft's state) into the other and the
    # post-row-1 state back IN PLACE into the current one (stage 3d: was a ring of 3 with the input kept, +0.30 GB per
    # rank that the j16 probe's 8192-row prefill could not afford). The MTP layer (checkpoint layers.45) is loaded
    # with its own DSA caches, and the verify runs `spec_rows` rows per DP group (2 per request).
    mtp_k: int = 0
    spec_rows: tuple[int, ...] = (16, 32)  # verify rows per DP group (2 x the pair bucket: 8 / 16 requests)
    # stage 3d: the verify iteration's DSA context buckets (() = context_buckets). Fewer compiled spec shapes: each
    # (rows, context) shape loads its own decode-block / MTP NEFFs, whose code and collective rings j18's OOM dump
    # counted at ~0.8 GiB per rank with every shape of the 9-bucket ladder loaded.
    spec_context_buckets: tuple[int, ...] = ()

    @property
    def spec_n(self) -> int:
        """Verify rows per request (k + 1): request slot s's rows of a verify bucket are spec_n (s - 1) .. + k."""
        return self.mtp_k + 1

    @property
    def kda_ring(self) -> int:
        """KDA slots per verify-capable request slot (c8-mtp plan 1: k + 1; KDA_RING = 2 at k = 1): the current state
        plus one post-row snapshot per verify row but the last, whose state is stored in place."""
        return self.mtp_k + 1 if self.mtp_k else 1

    @property
    def spec_slots(self) -> int:
        """Request slots that can sit in a verify bucket (1 .. spec_slots): max(spec_rows) / (k + 1), at most slots - 1.
        Only they own KDA ring slots (c8-mtp plan 1: k = 3 with 17 request slots would need 65 KDA slots otherwise;
        the C 128 k = 1 layout, 16 verify slots, keeps its 33)."""
        return min(self.slots - 1, max(self.spec_rows) // self.spec_n) if self.mtp_k else 0

    @property
    def kda_slots(self) -> int:
        """KDA pool slots: `slots` without MTP; with it + (kda_ring - 1) spec_slots (see `kslot`)."""
        return self.slots + (self.kda_ring - 1) * self.spec_slots

    def kslot(self, slot: int, j: int) -> int:
        """KDA slot j (0 .. kda_ring - 1) of request slot `slot` (scratch 0 -> 0): j 0 is the slot itself (the prefill
        writes it), j >= 1 the ring slots after the `slots` request slots (k = 1, 16 verify slots: slot + 16, as the
        C 128 service's stage 3d layout)."""
        if slot == 0 or j == 0:
            return slot
        assert 1 <= slot <= self.spec_slots and j < self.kda_ring, (slot, j, self.spec_slots, self.kda_ring)
        return self.slots + (j - 1) * self.spec_slots + (slot - 1)

    @property
    def spec_buckets(self) -> tuple[int, ...]:
        """The verify iteration's context buckets (spec_context_buckets, else context_buckets)."""
        return tuple(self.spec_context_buckets) or tuple(self.context_buckets)

    @property
    def dp(self) -> int:
        return self.world // self.tp

    @property
    def pgroups(self) -> int:
        """The scheduler's groups: dp per prefill half."""
        return self.dp * self.halves

    def to_dict(self) -> dict:
        d = asdict(self)
        d["dp"] = self.dp
        return d

    def bucket(self, buckets, n: int) -> int:
        for b in buckets:
            if n <= b:
                return b
        raise ValueError(f"{n} exceeds the largest bucket {buckets[-1]}")

    def prefill_shape(self, chunks) -> tuple[int, int]:
        """Compiled (T, C) of a prefill step whose active groups run `chunks` = [(start, n_tokens)] (shared by the
        engine and the service scheduler, so the scheduler knows every shape it will launch)."""
        T = self.bucket(self.prefill_buckets, max((n for _, n in chunks), default=1))
        end = max((s + T for s, _ in chunks), default=T)
        return T, self.bucket(self.context_buckets, min(end, self.cmax))

    def decode_shape(self, max_rows: int, max_pos: int) -> tuple[int, int]:
        """Compiled (B, C) of a decode step: the fullest group's row count, the largest fed position of any group."""
        B = self.bucket(self.decode_buckets, max(1, max_rows))
        return B, self.bucket(self.context_buckets, min(max_pos + 1, self.cmax))

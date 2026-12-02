"""Engine configuration: layout, buckets, pool sizes. Pool sizes and buckets are compiled shapes: keep them fixed
across runs so the persistent compile cache is reused."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

# gpu-mtp plan 4 stage 3d: KDA slots per request slot with the MTP k = 1 verify (the current state + the rejected-draft
# snapshot; the accepted state is stored in place). engine/spec.next_state rotates over kall [P, KDA_RING].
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
    def kda_slots(self) -> int:
        """KDA pool slots: `slots` without MTP, 1 + KDA_RING (slots - 1) with the k = 1 verify (see mtp_k)."""
        return self.slots if not self.mtp_k else 1 + KDA_RING * (self.slots - 1)

    def kslot(self, slot: int, j: int) -> int:
        """KDA slot j (0 .. KDA_RING - 1) of request slot `slot` (scratch 0 -> 0)."""
        return 0 if slot == 0 else slot + j * (self.slots - 1)

    @property
    def spec_buckets(self) -> tuple[int, ...]:
        """The verify iteration's context buckets (spec_context_buckets, else context_buckets)."""
        return tuple(self.spec_context_buckets) or tuple(self.context_buckets)

    @property
    def dp(self) -> int:
        return self.world // self.tp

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

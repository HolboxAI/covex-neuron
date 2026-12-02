"""Engine configuration: layout, buckets, pool sizes. Pool sizes and buckets are compiled shapes: keep them fixed
across runs so the persistent compile cache is reused."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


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

"""Per-item, per-engine table of the decode-MoE kernels from the compiled NEFFs (round 7; CPU only, no device).

`glmflash/neuron/tests/test_moe_fp8.py::test_neff_compile_and_birsim` compiles the refined kernel
(`moe_fp8_nki.moe_fp8_rows_tkg`) and round 4's (`moe_fp8_r4_nki.moe_fp8_rows_tkg_r4`) on identical inputs with
neuronx-cc's perf-sim and records, per case, the loop body's (one work item's) engines: instruction counts by opcode,
modeled busy time, per-lane elements, and the program's `instruction_stats`. This script prints those rows as the
markdown table of moe.md "Round 7" (one column per kernel and M).

    GLM_MOE_FP8_ROWS=/tmp/rows.jsonl python3 -m pytest -q glmflash/neuron/tests/test_moe_fp8.py -k neff_compile
    python3 -m glmflash.neuron.bench.moe_neff_table /tmp/rows.jsonl [--routing all9]
"""

from __future__ import annotations

import argparse
import json


def _cell(eng: dict | None, f) -> str:
    return f(eng) if eng else "0"


def table(rows: list[dict]) -> str:
    cols = []
    for r in sorted(rows, key=lambda r: r["T"]):
        cols.append((f"round 4, M {r['T']}", r["round4_loop_body"], r["round4_loop_body_span_us"]))
        cols.append((f"round 7, M {r['T']}", r["loop_body"], r["loop_body_span_us"]))
    ops = lambda e: f"{e['n']} (" + ", ".join(f"{k} {v}" for k, v in sorted(e["opcodes"].items())) + ")"  # noqa: E731
    lines = ["| engine | quantity | " + " | ".join(c[0] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]

    def row(engine, quantity, key, f):
        lines.append(f"| {engine} | {quantity} | " + " | ".join(_cell(c[1].get(key), f) for c in cols) + " |")

    row("TensorE", "matmuls (incl. transposes)", "Tensor0", lambda e: str(e["n"]))
    row("VectorE", "instructions", "Vector0", ops)
    row("", "per-lane elements", "Vector0", lambda e: f"{e.get('lane_elems', 0):,}")
    row("", "modeled busy (us)", "Vector0", lambda e: f"{e['busy_us']:.1f}")
    row("GpSimd", "instructions / per-lane elements", "GPSIMD0", lambda e: f"{e['n']} / {e.get('lane_elems', 0):,}")
    row("", "modeled busy (us)", "GPSIMD0", lambda e: f"{e['busy_us']:.1f}")
    row("ScalarE", "compute instructions", "Scalar0", lambda e: str(e["n"]))
    row("DMA", "runtime-offset triggers", "SyncDMA0", lambda e: str(e["n"]))
    row("", "modeled DMA span (us)", "SyncDMA0", lambda e: f"{e['union_us']:.1f}")
    lines.append("| per item | modeled span (us) | " + " | ".join(f"{c[2]:.1f}" for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", help="JSON rows written by test_moe_fp8.py (GLM_MOE_FP8_ROWS)")
    ap.add_argument("--routing", default="all9")
    a = ap.parse_args()
    rows = [json.loads(ln) for ln in open(a.rows) if ln.strip()]
    rows = [r for r in rows if r.get("kind") == "neff_birsim" and r.get("routing") == a.routing and "loop_body" in r]
    latest = {}
    for r in rows:  # the latest row per M
        latest[r["T"]] = r
    print(table(list(latest.values())))


if __name__ == "__main__":
    main()

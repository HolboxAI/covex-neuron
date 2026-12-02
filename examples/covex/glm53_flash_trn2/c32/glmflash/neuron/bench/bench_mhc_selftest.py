"""Round 19 (plan 1): the startup self-test's mhc_norm_vs_torch cases ON DEVICE on one core, as a command job, plus its
fault injections. It runs `selftest`'s own regions and check (`_mhc_norm_region` = the production decode mHC kernels,
`_mhc_norm_torch_region` = the round-4 kernels on the production's intermediate inputs, `mhc_norm_check` against the
fp32 reference) at N 1 / 2 / 8 / 16, attention and FFN weight orders of layer 3, then re-runs the N 2 case with each
fault of `test_selftest_cpu.test_broken_fused_mhc_norm_is_caught` injected into the production kernels' outputs and
requires every fault to score inf or > TOL. Exit 0 only if every clean case passes and every fault is caught.

    python -m glmflash.neuron.bench.bench_mhc_selftest [--out $VIBESYS_ARTIFACTS_DIR/selftest.jsonl]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

from glmflash.neuron import runtime as rt
from glmflash.neuron.ops import mhc
from glmflash.neuron.ops.common import to_device
from glmflash.reference.config import TextConfig
from glmflash.reference.weights import Checkpoint
from glmflash.service import selftest as S

FAULTS = ("no_norm_weight", "post_mix_skipped", "coef_perturbed", "permuted_norm_weight", "post_cf_skipped",
          "coef_partition")


def faulty(fault):
    real_pre, real_pp, real_post = mhc.decode_kernels(mhc.DECODE_IMPL)

    def pre(streams, w, norm_w, eps=1e-5):
        if fault == "no_norm_weight":
            return real_pre(streams, w, torch.ones_like(norm_w), eps)
        if fault == "permuted_norm_weight":
            return real_pre(streams, w, norm_w.view(128, 32).t().reshape(-1).contiguous(), eps)
        h, cf = real_pre(streams, w, norm_w, eps)
        if fault == "coef_perturbed":
            cf = torch.cat([cf[:, :, :5], cf[:, :, 5:6] * (1 + 1e-4), cf[:, :, 6:]], dim=2)
        if fault == "coef_partition":
            rows = torch.arange(cf.shape[0], device=cf.device).view(-1, 1, 1) == 77
            cols = torch.arange(cf.shape[2], device=cf.device).view(1, 1, -1) == 9
            cf = torch.where(rows & cols, cf * (1 + 1e-6), cf)
        return h, cf

    def post_pre(y, streams, coef, w, norm_w, eps=1e-5):
        s2, h2, cf2 = real_pp(y, streams, coef, w, norm_w, eps)
        return (streams.clone() if fault == "post_mix_skipped" else s2), h2, cf2

    def post(y, streams, coef):
        return streams.clone() if fault == "post_cf_skipped" else real_post(y, streams, coef)

    return pre, post_pre, post


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.environ.get("VIBESYS_ARTIFACTS_DIR", "logs/selftest"),
                                                  "mhc_selftest.jsonl"))
    a = ap.parse_args(argv)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cfg = TextConfig.from_model_dir()
    ck = Checkpoint(cfg.model_dir)
    dev = rt.device()
    w_hc = mhc.shard_hc(ck, S.LAYER)
    hcd = to_device(w_hc, dev)
    fns = {}

    def case(N, which, tag):
        a_, b_ = ("attn", "ffn") if which == "attn" else ("ffn", "attn")
        na, nb = ("in_norm", "post_norm") if which == "attn" else ("post_norm", "in_norm")
        streams, y = S.mhc_case_inputs(N, seed=17000 + 31 * N + (which == "ffn"))
        _, y3 = S.mhc_case_inputs(N, seed=19000 + 31 * N + (which == "ffn"))
        for region in (S._mhc_norm_region, S._mhc_norm_torch_region):
            if (region, N, tag) not in fns:
                torch._dynamo.reset()  # a fault swaps the kernels the region traces: never reuse a cached graph
                fns[(region, N, tag)] = rt.compile(region)
        sd, yd, y3d = streams.to(dev), y.to(dev), y3.to(dev)
        o = fns[(S._mhc_norm_region, N, tag)](sd, yd, y3d, hcd[a_], hcd[na], hcd[b_], hcd[nb])
        o_t = fns[(S._mhc_norm_torch_region, N, tag)](sd, yd, y3d, o[1], o[2], o[4], hcd[a_], hcd[na], hcd[b_],
                                                       hcd[nb])
        val, d = S.mhc_norm_check(streams, y, y3, w_hc[a_], w_hc[na], w_hc[b_], w_hc[nb], [t.cpu() for t in o],
                                  [t.cpu() for t in o_t])
        return val, d

    rows, ok = [], True
    for N in S.MHC_NORM_ROWS:
        for which in ("attn", "ffn"):
            val, d = case(N, which, "clean")
            good = val <= S.TOL
            ok &= good
            rows.append(dict(kind="clean", impl=mhc.DECODE_IMPL, N=N, which=which, value=val, ok=good, **d))
            print(json.dumps(rows[-1], default=str), flush=True)
    real = mhc.DECODE_IMPLS[mhc.DECODE_IMPL]
    for fault in FAULTS:
        mhc.DECODE_IMPLS[mhc.DECODE_IMPL] = faulty(fault)
        try:
            val, d = case(2, "attn", fault)
        finally:
            mhc.DECODE_IMPLS[mhc.DECODE_IMPL] = real
        caught = not (val <= S.TOL)
        ok &= caught
        rows.append(dict(kind="fault", fault=fault, N=2, which="attn", value=val, caught=caught, **d))
        print(json.dumps(rows[-1], default=str), flush=True)
    with open(a.out, "a") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    print(f"MHC SELFTEST {'PASS' if ok else 'FAIL'}: {sum(r['kind'] == 'clean' and r['ok'] for r in rows)} clean "
          f"cases pass, {sum(r['kind'] == 'fault' and r['caught'] for r in rows)} / {len(FAULTS)} faults caught",
          flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

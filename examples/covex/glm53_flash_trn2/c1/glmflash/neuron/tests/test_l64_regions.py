"""C1 plan 4 (CPU, NKI simulator, no device): the 1-row decode step as fewer compiled regions (`l64.regroup`,
GLM_L64_REGIONS / GLM_L64_FUSE_EH).

    python3 -m pytest -q glmflash/neuron/tests/test_l64_regions.py

(a) `regroup` of the model's 45 layers: block / pair / half / step region patterns, layers in order, nothing dropped;
(b) r_block over the concatenated pattern of consecutive blocks == the chained per-block r_block calls bit for bit
    (the mHC kernels on the simulator: fused20 + fold, and MHC_GATHER with a 1-rank gather; stand-in attention / FFN
    partials as test_mhc_l64_nki.py (b) / (e)): every old seam's hc_post + next entry hc_pre_norm becomes one boundary
    kernel (2 mHC launches per layer + 1 per region);
(c) `L64Decode.launch_rows` at 1 row for every region set with and without FUSE_EH (regions run eagerly, embed / head
    stand-ins): ids, margin and the final streams bitwise the block set's; launch names / counts; R > 1 keeps the
    blocks and the separate embed / head.
"""

from __future__ import annotations

import os
from collections import deque

os.environ.setdefault("NKI_SIMULATOR", "1")
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")

import pytest  # noqa: E402
import torch  # noqa: E402

from glmflash.neuron.engine import l64 as L  # noqa: E402
from glmflash.neuron.engine.decode_blocks import segments  # noqa: E402
from glmflash.neuron.tests.test_mhc_l64_nki import (_fake_attn_ffn_gather, _weight_sets, bits,  # noqa: E402
                                                    streams_like)

IS_DSA = lambda L_: L_ >= 3 and (L_ - 3) % 4 == 0  # noqa: E731  (GLM-5.3-Flash: DSA layers 3, 7, ..., 43)


def test_regroup_model_layers():
    segs = segments(range(45), IS_DSA)
    assert [p for p, _ in segs] == ["KKK"] + ["DKKK"] * 10 + ["DK"]
    want = {"block": ["KKK"] + ["DKKK"] * 10 + ["DK"],
            "pair": ["KKK"] + ["DKKKDKKK"] * 5 + ["DK"],
            "half": ["KKK" + "DKKK" * 5, "DKKK" * 5 + "DK"],
            "step": ["KKK" + "DKKK" * 10 + "DK"]}
    for mode, pats in want.items():
        r = L.regroup(segs, mode)
        assert [p for p, _ in r] == pats, mode
        assert [L_ for _, Ls in r for L_ in Ls] == list(range(45)), mode
        assert all(len(p) == len(Ls) and all((c == "D") == IS_DSA(x) for c, x in zip(p, Ls)) for p, Ls in r), mode
    assert L.regroup(segs, "half")[1][1][0] == 23
    assert L.regroup([("DK", (0, 1))], "step") == [("DK", (0, 1))]
    with pytest.raises(ValueError):
        L.regroup(segs, "bogus")


def _layers(n):
    name, wa, nwa, wb, nwb = _weight_sets()[-1]
    return [{"hc": {"attn": wa if i % 2 == 0 else wb, "ffn": wb if i % 2 == 0 else wa, "in_norm": nwa,
                    "post_norm": nwb}, "ffn": {"k": 0.1 + 0.03 * i}} for i in range(n)]


def _cfg(monkeypatch, gather: bool):
    """C1 plan 8: RSF "0" here. With the rs-folded boundary kernels (RSF "1", the default) a region seam's block-entry
    hc_pre_norm (`pre_norm_z`, unfolded) and an in-region boundary kernel (folded) round differently, so regroupings
    are bitwise equal only with RSF "0"; the production R 1 grouping ("step") has one seam (the step entry)."""
    from glmflash.neuron.ops import mhc_l64_nki as ML

    monkeypatch.setattr(ML, "GATHER_WORLD", 1)
    monkeypatch.setattr(ML, "RSF", "0")
    for k, v in dict(MHC="fused20", MHC_FOLD=True, MHC_SPLIT=False, MHC_GATHER=gather).items():
        monkeypatch.setattr(L, k, v)


BLOCKS = [("KKK", (0, 1, 2)), ("DKKK", (3, 4, 5, 6)), ("DK", (7, 8))]


@pytest.mark.parametrize("gather", [False, True])
def test_r_block_across_seams_bitwise_chained(monkeypatch, gather):
    _cfg(monkeypatch, gather)
    ws = _layers(9)
    pools = [(None,) * 4 if IS_DSA(i) else (None, None) for i in range(9)]
    s0 = streams_like(1, seed=4242)
    with monkeypatch.context() as m:
        calls = _fake_attn_ffn_gather(m, L)
        s = s0
        for pat, Ls in BLOCKS:
            s = L.r_block(pat, s, [ws[i] for i in Ls], [pools[i] for i in Ls], None, None, None, 0, "bf16", 1e-5)
        chained, n_chain = s, [c for c in calls if c != "_gsum"]
    for mode in ("pair", "half", "step"):
        with monkeypatch.context() as m:
            calls = _fake_attn_ffn_gather(m, L)
            s = s0
            regs = L.regroup(BLOCKS, mode)
            for pat, Ls in regs:
                s = L.r_block(pat, s, [ws[i] for i in Ls], [pools[i] for i in Ls], None, None, None, 0, "bf16",
                              1e-5)
            n_reg = [c for c in calls if c != "_gsum"]
        assert bits(s, chained), (mode, gather)
        assert len(n_chain) == 2 * 9 + len(BLOCKS) and len(n_reg) == 2 * 9 + len(regs), (mode, n_chain, n_reg)
        assert n_reg.count("_hc_pre") == len(regs) and n_reg.count("_hc_post") == len(regs)


def _decoder(segs_blocks, mode):
    d = object.__new__(L.L64Decode)
    d.dev, d.S, d.buckets, d._stage, d._slots = torch.device("cpu"), 9, (2048, 4096, 8704, 9216), {}, {}
    d.nv = torch.tensor([1], dtype=torch.int32)
    d.tpm = torch.tensor([1.0])
    d.segs = segs_blocks
    d.segs1 = L.regroup(segs_blocks, mode)
    d.compile_s = {}
    n = sum(len(Ls) for _, Ls in segs_blocks)
    d.w = dict(enumerate(_layers(n)))
    d.pools = {i: (None,) * 4 if IS_DSA(i) else (None, None) for i in range(n)}
    d.w_head = None

    class Cfg:
        rms_norm_eps, hc_mult = 1e-5, 4

    d.cfg = Cfg()
    names = []

    def f(name, fn):
        def call(*a):
            names.append(name)
            return fn(*a)
        return call

    d._f = f
    return d, names


def _stub_embed_head(m):
    def embed(ids, w_head, hc):
        return streams_like(1, seed=int(ids[0]))

    def head(s, w_head):
        x = s.float()
        return (x.sum(dim=(1, 2)) * 7).to(torch.int32), x.abs().sum(dim=(1, 2))

    m.setattr(L, "r_embed", embed)
    m.setattr(L, "r_head", head)


@pytest.mark.parametrize("gather", [False, True])
def test_launch_rows_regions_bitwise_blocks(monkeypatch, gather):
    _cfg(monkeypatch, gather)
    monkeypatch.setattr(L.rt, "wait", lambda t: None, raising=False)
    ids = torch.tensor([77], dtype=torch.int32)
    res = {}
    for mode in ("block", "pair", "half", "step"):
        for fuse in (False, True):
            monkeypatch.setattr(L, "FUSE_EH", fuse)
            with monkeypatch.context() as m:
                _fake_attn_ffn_gather(m, L)
                _stub_embed_head(m)
                d, names = _decoder(BLOCKS, mode)
                o, mg, fed = d.launch_rows(ids, [(1, 8000)], deque())
            res[(mode, fuse)] = (o, mg, d.last_streams)
            assert fed is ids
            assert names == d.launch_names(1), (mode, fuse, names)
            nreg = len(d.segs1)
            assert len(names) == (nreg + 2 if not fuse else max(nreg, 1)), (mode, fuse, names)
            assert set(k[1] for k in d.compile_s) == {8704}
    base = res[("block", False)]
    for k, (o, mg, s) in res.items():
        assert torch.equal(o, base[0]) and bits(mg, base[1]) and bits(s, base[2]), k


def test_launch_names_and_rows_keep_blocks(monkeypatch):
    monkeypatch.setattr(L, "FUSE_EH", True)
    segs = segments(range(45), IS_DSA)
    d = object.__new__(L.L64Decode)
    d.segs = segs
    d.segs1 = L.regroup(segs, "step")
    assert d.launch_names(1) == ["step_" + "KKK" + "DKKK" * 10 + "DK"]
    assert d.launch_names(4) == ["embed"] + [f"blk_{p}" for p, _ in segs] + ["head"]
    d.segs1 = L.regroup(segs, "pair")
    assert d.launch_names(1) == ["first_KKK"] + ["blk_DKKKDKKK"] * 5 + ["last_DK"]
    monkeypatch.setattr(L, "FUSE_EH", False)
    assert d.launch_names(1) == ["embed", "blk_KKK"] + ["blk_DKKKDKKK"] * 5 + ["blk_DK", "head"]


def test_multi_row_launch_keeps_blocks(monkeypatch):
    """R > 1 (C2 / C4): the block regions and the separate embed / head whatever GLM_L64_REGIONS / FUSE_EH say."""
    monkeypatch.setattr(L, "FUSE_EH", True)
    monkeypatch.setattr(L.rt, "wait", lambda t: None, raising=False)
    d, _ = _decoder(BLOCKS, "step")
    seen = []

    def fake_f(name, fn):
        def call(*a):
            seen.append(name)
            if name == "head":
                return torch.zeros(2, dtype=torch.int32), torch.zeros(2)
            return torch.zeros(1)
        return call

    d._f = fake_f
    d.launch_rows(torch.tensor([1, 2], dtype=torch.int32), [(1, 8000), (2, 8000)], deque())
    assert seen == ["embed", "blk_KKK", "blk_DKKK", "blk_DK", "head"]


def test_defaults():
    """j29: the whole 1-row step in one launch by default."""
    if os.environ.get("GLM_L64_REGIONS") is None:
        assert L.REGIONS == "step"
    if os.environ.get("GLM_L64_FUSE_EH") is None:
        assert L.FUSE_EH

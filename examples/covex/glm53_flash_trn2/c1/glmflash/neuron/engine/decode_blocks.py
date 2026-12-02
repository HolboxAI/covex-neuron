"""Plan 7: decode multi-layer regions (one compiled region per layer-pattern period).

At decode every layer used to be its own region (`engine.r_layer_kda_decode` / `engine.r_layer_dsa`): 45 layer
launches per step whose NEFF changes at every KDA <-> DSA boundary. A device profile of the head (plan 3, j6) put the
in-step idle at ~65 us per NEFF switch against ~8 us between two launches of the same NEFF: 25 switches per step.

A block region runs several consecutive layers' bodies, unchanged and in the same order, inside one traced function:
the step becomes embed, one block of the leading KDA(dense) layers, one block per DSA layer and the KDA layers after it
(D K K K for GLM-5.3-Flash: layers 3-6, 7-10, ..., 39-42), the trailing D K block (43-44), head, combine. Every block
of one pattern and shape is one NEFF, relaunched with the next block's weights and pools.

Only region boundaries move: each layer's body is the engine's own (`engine._attn_kda_decode`, `engine._attn_dsa`,
`engine._ffn`, looked up on the module at trace time), its weights / pools / slots are region inputs as before (the KDA
pools written in place by the fused decode kernel: nothing later in a block reads a layer's own pools; the DSA caches as
index_put input mutations). The decode greedy ids must stay bitwise those of the per-layer regions (the device probe
and the startup determinism self-test compare them).
"""

from __future__ import annotations


def segments(layers, is_dsa) -> list[tuple[str, tuple[int, ...]]]:
    """Split the engine's layer list into blocks: a new block starts at every DSA layer; the KDA layers before the
    first DSA layer form a leading block. -> [(pattern, layers)], pattern a string of 'D' / 'K' per layer."""
    out: list[list[int]] = []
    for L in layers:
        if not out or is_dsa(L):
            out.append([L])
        else:
            out[-1].append(L)
    return [("".join("D" if is_dsa(L) else "K" for L in seg), tuple(seg)) for seg in out]


def r_block_decode(pattern, streams, ws, pools, slots, start, n_valid, B, T, Cb, mix, eps, impl, keeps=None):
    """One decode block: for each layer of `pattern` (a static string of 'D' / 'K'), its one-region decode body
    (`engine.r_layer_dsa` / `engine.r_layer_kda_decode`: attention, the FFN block, the new streams) on the previous
    layer's streams. ws: the layers' weight dicts; pools: per layer (lat, ik, ig, pk) for 'D', (conv, ssm) for 'K'.
    keeps (i15 plan 2, engine.PAD_ROWS_MASKED): per layer the decode validity column keep_all [dp * B, 1] fp32 its FFN
    gets (`engine._keep`: None for a dense FFN layer), as the per-layer regions pass it; None: no layer gets one."""
    from . import engine as E

    keeps = keeps if keeps is not None else [None] * len(pattern)
    for kind, w, p, k in zip(pattern, ws, pools, keeps):
        if kind == "D":
            y, cf = E._attn_dsa(streams, w, *p, slots, start, n_valid, B, T, Cb, mix, eps)
        else:
            y, cf = E._attn_kda_decode(streams, w, *p, slots, mix, eps)
        streams = E._ffn(streams, y, cf, w, mix, eps, impl, keep_all=k)
    return streams

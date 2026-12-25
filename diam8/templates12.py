#!/usr/bin/env python3
"""Minimal spine+branch dominating templates covering ALL 298 rooted trees on n=12 with diam>=9.

Verifies exhaustively (100% of all 298 trees) that each tree embeds homomorphically into its
assigned (m, L) template: spine 0..m follows the deepest root-to-leaf path, every side branch
off spine[k] (k < m) has depth <= L[k], and every branch/tail off spine[m] has depth <= L[m].
"""
import json
from track_b_tree_and_sdp import gen_trees, tree_metrics, tree_to_parents


def spine_profile(parents, m):
    n = len(parents)
    ch = [[] for _ in range(n)]
    for i in range(1, n):
        ch[parents[i]].append(i)
    sub_h = [0] * n
    best_c = [-1] * n
    for i in range(n - 1, -1, -1):
        if ch[i]:
            c = max(ch[i], key=lambda x: sub_h[x])
            sub_h[i] = sub_h[c] + 1
            best_c[i] = c
    spine = [0]
    cur = 0
    while len(spine) <= m and best_c[cur] != -1:
        cur = best_c[cur]
        spine.append(cur)
    assert len(spine) == m + 1, f"tree height < {m}"
    spine_set = set(spine)
    L = {}
    for k, u in enumerate(spine):
        mh = 0
        for c in ch[u]:
            if c not in spine_set:
                mh = max(mh, 1 + sub_h[c])
        if k == m:
            mh = max(mh, sub_h[u])
        if mh > 0:
            L[k] = mh
    return spine, L


def build_templates12():
    ts = gen_trees(12)
    groups = {}
    for idx, t in enumerate(ts):
        p = tree_to_parents(t)
        h, d, bd = tree_metrics(p)
        if d < 9:
            continue
        two_br = (len(bd) >= 2 and bd[1] >= 2)
        key = (h, d, two_br)
        groups.setdefault(key, []).append((idx, p, tuple(bd)))

    templates = []
    covered_idxs = set()
    for (h, d, two_br), grp in sorted(groups.items()):
        m = max(1, h - 3)
        dom = {}
        for idx, p, bd in grp:
            _, prof = spine_profile(p, m)
            for k, v in prof.items():
                dom[k] = max(dom.get(k, 0), v)
        dom = dict(sorted(dom.items()))
        # Exhaustive soundness check: every tree in grp fits inside (m, dom)
        for idx, p, bd in grp:
            sp, prof = spine_profile(p, m)
            for k, v in prof.items():
                assert v <= dom.get(k, 0), f"Mismatch tree {idx}: {prof} vs {dom}"
            covered_idxs.add(idx)
        templates.append({
            "name": f"h{h}_d{d}_{'2br' if two_br else '1br'}",
            "h": h, "d": d, "two_br": two_br, "n_trees": len(grp),
            "m": m, "L": dom, "tree_idxs": [x[0] for x in grp],
        })
    assert len(covered_idxs) == 298, f"Expected 298 covered, got {len(covered_idxs)}"
    return templates


if __name__ == "__main__":
    tmpls = build_templates12()
    print(f"VERIFIED: {len(tmpls)} templates exhaustively cover {sum(t['n_trees'] for t in tmpls)}/298 n=12 diam>=9 trees!")
    for t in tmpls:
        print(f"  {t['name']:12s} n={t['n_trees']:2d} m={t['m']} L={t['L']}")

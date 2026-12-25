#!/usr/bin/env python3
"""Exact rational/interval coverage checker for cover_h*.json files."""
import json
import sys


def covers_box(target, rects):
    """Exact recursive split check that union of axis-aligned rects covers target box."""
    # target and rects are tuples of (lo, hi) for each dimension in same order
    def rec(cur, cands):
        # Quick win: any single rect covers cur
        for r in cands:
            if all(r[d][0] <= cur[d][0] + 1e-9 and r[d][1] >= cur[d][1] - 1e-9 for d in range(len(cur))):
                return True, None
        # Filter overlapping (positive measure) rects
        ov = [r for r in cands if all(min(r[d][1], cur[d][1]) > max(r[d][0], cur[d][0]) + 1e-9 for d in range(len(cur)))]
        if not ov:
            return False, cur
        # Pick a cut coordinate inside cur from some rect boundary
        for d in range(len(cur)):
            lo, hi = cur[d]
            for r in ov:
                for p in (r[d][0], r[d][1]):
                    if lo + 1e-9 < p < hi - 1e-9:
                        c1 = list(cur); c1[d] = (lo, p)
                        c2 = list(cur); c2[d] = (p, hi)
                        ok1, g1 = rec(tuple(c1), ov)
                        if not ok1:
                            return False, g1
                        return rec(tuple(c2), ov)
        return False, cur

    return rec(target, rects)


def main():
    path = sys.argv[1]
    data = json.load(open(path))
    cert = data["certified"]
    if not cert:
        print("EMPTY")
        return
    keys = [b[0] for b in cert[0]["boxes"]]
    target = tuple((min(c["boxes"][i][1] for c in cert), max(c["boxes"][i][2] for c in cert)) for i in range(len(keys)))
    rects = [tuple((b[1], b[2]) for b in c["boxes"]) for c in cert]
    ok, gap = covers_box(target, rects)
    print(f"{path}: n_cert={len(cert)} n_gaps={len(data.get('gaps', []))} target={list(zip(keys, target))} covered={ok} gap={gap}")


if __name__ == "__main__":
    main()

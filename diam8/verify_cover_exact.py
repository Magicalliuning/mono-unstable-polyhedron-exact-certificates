#!/usr/bin/env python3
"""Zero-float exact rational (fractions.Fraction) union-coverage verifier for box covers.

Parses JSON floats as exact decimal Fractions (via str(x) so JSON decimal literals round-trip
identically) and proves via exact recursive axis-aligned hyperplane splitting that the union
of certified boxes covers the target domain with ZERO gaps and ZERO floating-point tolerance.
"""
import fractions
import json
import sys


def to_frac(x):
    return fractions.Fraction(str(x))


def covers_box_exact(target, rects):
    def rec(cur, cands):
        for r in cands:
            if all(r[d][0] <= cur[d][0] and r[d][1] >= cur[d][1] for d in range(len(cur))):
                return True, None
        ov = [r for r in cands if all(min(r[d][1], cur[d][1]) > max(r[d][0], cur[d][0]) for d in range(len(cur)))]
        if not ov:
            return False, cur
        for d in range(len(cur)):
            lo, hi = cur[d]
            for r in ov:
                for p in (r[d][0], r[d][1]):
                    if lo < p < hi:
                        c1 = list(cur); c1[d] = (lo, p)
                        c2 = list(cur); c2[d] = (p, hi)
                        ok1, g1 = rec(tuple(c1), ov)
                        if not ok1:
                            return False, g1
                        return rec(tuple(c2), ov)
        return False, cur

    return rec(target, rects)


def check_group(name, files, domain_strs):
    rects = []
    tot = 0
    for fn in files:
        d = json.load(open(fn))
        assert len(d.get("gaps", [])) == 0 and len(d.get("pending", [])) == 0, f"{fn} incomplete!"
        for c in d["certified"]:
            tot += 1
            rects.append(tuple((to_frac(b[1]), to_frac(b[2])) for b in c["boxes"]))
    target = tuple((to_frac(lo), to_frac(hi)) for _, lo, hi in domain_strs)
    ok, gap = covers_box_exact(target, rects)
    print(f"{name:18s}: boxes={tot:3d} exact_covered={ok} gap={gap}")
    return ok, tot


def main():
    groups = [
        ("h5 [0,0.95]", ["cover_h5_0_09375.json", "cover_h5_09375_095.json"], [(1, "0", "0.95"), (2, "-0.1251", "1")]),
        ("h6 [0,0.95]", ["cover_h6_0_0875.json", "cover_h6_0875_095.json"], [(1, "0", "0.95"), (2, "-0.1251", "1"), (3, "-0.2501", "1")]),
        ("h6_v1 [0,0.95]", ["cover_h6_v1frame_0_095.json"], [(1, "0", "0.95"), (2, "-0.1251", "1")]),
        ("h7 [0,0.875]", ["cover_h7_0_0875.json"], [(1, "0", "0.875"), (2, "-0.1251", "1"), (3, "-0.2501", "1"), (4, "-0.3467", "1")]),
        ("h7_v1_875 [0,0.95]", ["cover_h7_v1_875.json"], [(1, "0", "0.95"), (2, "-0.1251", "1"), (3, "-0.2501", "1")]),
        ("h7_v2_875 [0,0.95]", ["cover_h7_v2_875.json"], [(1, "0", "0.95"), (2, "-0.1251", "1")]),
        ("h8 [0,7/8]", ["cover_h8_0_0875_final.json"], [(1, "0", "0.875"), (2, "-0.1251", "1"), (3, "-0.2501", "1"), (4, "-0.3467", "1"), (5, "-0.422", "1")]),
        ("h8_v1_875 [0,7/8]", ["cover_h8_v1_875.json"], [(1, "0", "0.875"), (2, "-0.1251", "1"), (3, "-0.2501", "1"), (4, "-0.3467", "1")]),
        ("h8_v2_875 [0,0.95]", ["cover_h8_v2_875.json"], [(1, "0", "0.95"), (2, "-0.1251", "1"), (3, "-0.2501", "1")]),
        ("h8_v3_875 [0,0.95]", ["cover_h8_v3_875.json"], [(1, "0", "0.95"), (2, "-0.1251", "1")]),
    ]
    all_ok = True
    tot = 0
    for name, files, dom in groups:
        ok, n = check_group(name, files, dom)
        all_ok = all_ok and ok
        tot += n
    print(f"ALL_EXACT_OK={all_ok} total_boxes={tot}")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

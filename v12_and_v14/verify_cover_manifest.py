#!/usr/bin/env python3
"""Exact rational union-coverage + zero-float Bareiss certificate verifier
for tree_2d_cover.py (*_manifest.json) proofs.
"""
import json
import os
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_tree_cert import verify_cert


def covers_exact(target, rects):
    """Exact Fraction recursive partition proving union(rects) covers target."""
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


def verify_manifest(mpath):
    t0 = time.time()
    m = json.load(open(mpath))
    if m.get("gaps") or m.get("pending"):
        print(f"INCOMPLETE {mpath}: gaps={len(m.get('gaps',[]))} pending={len(m.get('pending',[]))}")
        return False
    root = tuple((Fraction(lo), Fraction(hi)) for _, lo, hi in m["root"])
    parents = tuple(m["parents"])
    rects = []
    tot_bytes = 0
    for i, c in enumerate(m["certified"]):
        rects.append(tuple((Fraction(lo), Fraction(hi)) for _, lo, hi in c["boxes"]))
        if c.get("empty"):
            continue
        cf = c["cert_file"]
        tot_bytes += os.path.getsize(cf)
        ok, msg, dt = verify_cert(cf, expected_parents=parents, verbose=False)
        if not ok:
            print(f"FAIL CERT {cf}: {msg}")
            return False
    ok_cov, gap = covers_exact(root, rects)
    if not ok_cov:
        print(f"FAIL COVERAGE {mpath}: gap={gap}")
        return False
    print(f"PASS MANIFEST {m['tag']}: boxes={len(rects)} total_gz={tot_bytes/1024:.1f}KB exact_coverage=True bareiss=100% dt={time.time()-t0:.2f}s")
    return True


if __name__ == "__main__":
    all_ok = True
    for p in sys.argv[1:]:
        if not verify_manifest(p):
            all_ok = False
    sys.exit(0 if all_ok else 1)

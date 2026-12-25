#!/usr/bin/env python3
"""Independent pure-stdlib ZERO-FLOAT manifest verifier for prove_v12_tree_cover.py!

Checks:
  1. Manifest has gaps == 0 and pending == 0 (complete partition).
  2. Exact Fraction recursive slab-splitting proves union(leaves) COVERS the
     entire root domain {v1: [x1_lo, x1_hi]} x prod_{u != v1} [-1, 1] (or [lb_u, 1] if inside domain).
  3. Every EMPTY leaf is re-proved from scratch using exact integer/Fraction arithmetic
     from 2*v_i.(v_p - v_i) >= 0 and ||v_0|| = 1 (zero floats!).
  4. Every OK leaf's .cert.json.gz passes verify_tree_cert.py exact Bareiss Sylvester PD check!
"""
import argparse
from fractions import Fraction
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_tree_cert import verify_cert


def _cdiv(a, b):
    return -((-a) // b)


def _atan_inv_iv(q, scale):
    """Outward interval [lo, hi] for arctan(1/q) * scale, integer q >= 5."""
    s_lo = s_hi = 0
    q2 = q * q
    p = q
    k = 0
    while True:
        denom = (2 * k + 1) * p
        tl = scale // denom
        th = _cdiv(scale, denom)
        if k % 2 == 0:
            s_lo += tl; s_hi += th
            if th <= 1 and k >= 6:
                return s_lo - th, s_hi
        else:
            s_lo -= th; s_hi -= tl
            if th <= 1 and k >= 6:
                return s_lo, s_hi + th
        p *= q2
        k += 1


def _cos_upper_T(x_lo, scale):
    """Guaranteed upper bound on cos(x) * scale for 0 <= x_lo/scale <= x <= pi/2 (cos decreasing)."""
    # Alternating Taylor series: sum_{k=0}^{2m} (-1)^k x^{2k}/(2k)! >= cos(x) when x^{2m+2}/(2m+2)! <= x^{2m}/(2m)!
    x2_lo = (x_lo * x_lo) // scale
    x2_hi = _cdiv(x_lo * x_lo, scale)
    s_hi = scale
    tl = scale
    th = scale
    for k in range(1, 24):
        d = (2 * k - 1) * (2 * k)
        nl = (tl * x2_lo) // (scale * d)
        nh = _cdiv(th * x2_hi, scale * d)
        if k % 2 == 1:
            s_hi -= nl
        else:
            s_hi += nh
            if k >= 4 and nh <= 1:
                return min(scale, s_hi + 2 * nh)
        tl, th = nl, nh
    raise RuntimeError("cos series did not converge")


def exact_tree_x_lbs_frac(parents):
    """100% pure-integer outward lower bound on x_i >= -cos^{d+1}(pi/(d+1)), floored to 1/1000.
    Zero floating-point operations enter any bound!
    """
    T = 10 ** 28
    a5_l, a5_h = _atan_inv_iv(5, T)
    a239_l, a239_h = _atan_inv_iv(239, T)
    pi_lo = 16 * a5_l - 4 * a239_h
    n = len(parents)
    d = [0] * n
    for i in range(1, n):
        d[i] = d[parents[i]] + 1
    out = [Fraction(1, 1)]
    for i in range(1, n):
        m = d[i] + 1
        # x_lo <= pi / m => cos(x_lo) >= cos(pi/m)
        x_lo = pi_lo // m
        c_hi = _cos_upper_T(x_lo, T)
        # c_hi / T >= cos(pi / m) >= 0 => p_hi / T >= cos^m(pi / m)
        p_hi = T
        for _ in range(m):
            p_hi = _cdiv(p_hi * c_hi, T)
        # -cos^m(pi/m) >= -p_hi / T; floor to multiple of 1/1000
        num = -_cdiv(p_hi * 1000, T)
        out.append(Fraction(num, 1000))
    return out


def subtree_of(parents, root_v):
    n = len(parents)
    s = {root_v}
    changed = True
    while changed:
        changed = False
        for i in range(1, n):
            if parents[i] in s and i not in s:
                s.add(i); changed = True
    return s


def is_box_empty_exact(parents, box_dict, v1, sub1):
    """Independent exact zero-float proof that box_dict is empty under tree + ||v_0||=1."""
    if v1 not in box_dict:
        return False, ""
    lo1, hi1 = box_dict[v1]
    if lo1 > hi1:
        return True, "inverted_v1"
    if hi1 < 0:
        return True, "hi1_lt_0"
    for u, (lo, hi) in box_dict.items():
        if lo > hi:
            return True, f"inverted_v{u}"
        if u in sub1:
            if lo > 0 and lo * lo > hi1:
                return True, f"x{u}_gt_sqrt_hi{v1}"
            if hi < 0 and hi * hi > hi1:
                return True, f"x{u}_lt_-sqrt_hi{v1}"
            p = parents[u]
            if p in sub1 and p in box_dict:
                lop, hip = box_dict[p]
                if 2 * lo > hip and (2 * lo - hip) * (2 * lo - hip) > hi1:
                    return True, f"2x{u}-x{p}_gt_sqrt_hi{v1}"
                if 2 * hi < lop and (lop - 2 * hi) * (lop - 2 * hi) > hi1:
                    return True, f"x{p}-2x{u}_gt_sqrt_hi{v1}"
    return False, ""


def covers_exact_dict(root_box, leaf_boxes):
    """Exact Fraction recursive partition proving union(leaf_boxes) covers root_box.
    root_box: tuple of (lo, hi) for dims 1..n-1.
    leaf_boxes: list of dicts {dim_idx: (lo, hi)} (missing dims mean [-1, 1]).
    """
    n_dims = len(root_box)
    rects = []
    for bd in leaf_boxes:
        r = []
        for d in range(n_dims):
            k = d + 1
            if k in bd:
                r.append(bd[k])
            else:
                r.append((Fraction(-1, 1), Fraction(1, 1)))
        rects.append(tuple(r))

    # Optimize: only split on dimensions actually mentioned in leaf_boxes!
    active_dims = sorted({k - 1 for bd in leaf_boxes for k in bd.keys()})

    def rec(cur, cands):
        for r in cands:
            if all(r[d][0] <= cur[d][0] and r[d][1] >= cur[d][1] for d in active_dims):
                return True, None
        ov = [r for r in cands if all(min(r[d][1], cur[d][1]) > max(r[d][0], cur[d][0]) for d in active_dims)]
        if not ov:
            return False, cur
        for d in active_dims:
            lo, hi = cur[d]
            pts = set()
            for r in ov:
                if lo < r[d][0] < hi: pts.add(r[d][0])
                if lo < r[d][1] < hi: pts.add(r[d][1])
            if pts:
                # Split on median breakpoint for balanced recursion!
                spts = sorted(pts)
                p = spts[len(spts) // 2]
                c1 = list(cur); c1[d] = (lo, p)
                c2 = list(cur); c2[d] = (p, hi)
                ok1, g1 = rec(tuple(c1), ov)
                if not ok1:
                    return False, g1
                return rec(tuple(c2), ov)
        return False, cur

    return rec(root_box, rects)


def verify_manifest(mpath, allow_partial=False):
    t0 = time.time()
    m = json.load(open(mpath))
    parents = tuple(m["parents"])
    n = len(parents)
    # Find spine root child v1 from x1_lo/x1_hi and first leaf
    children = [[] for _ in range(n)]
    for i in range(1, n):
        children[parents[i]].append(i)
    def height(u):
        return 0 if not children[u] else 1 + max(height(c) for c in children[u])
    v1 = max(children[0], key=height)
    sub1 = subtree_of(parents, v1)
    lbs = exact_tree_x_lbs_frac(parents)

    if not allow_partial and (m["gaps"] > 0 or m["pending"] > 0):
        print(f"INCOMPLETE {mpath}: ok={m['ok']} empty={m['empty']} gaps={m['gaps']} pending={m['pending']}")
        return False

    x1_lo, x1_hi = Fraction(m["x1_lo"]), Fraction(m["x1_hi"])
    root = []
    for k in range(1, n):
        if k == v1:
            root.append((x1_lo, x1_hi))
        else:
            root.append((lbs[k], Fraction(1, 1)))
    root = tuple(root)

    leaf_boxes = []
    tot_bytes = 0
    n_ok = n_emp = 0
    for lf in m["leaves"]:
        bd = {int(k): (Fraction(v[0]), Fraction(v[1])) for k, v in lf["box"].items()}
        leaf_boxes.append(bd)
        if lf["status"] == "EMPTY":
            ok_e, reason = is_box_empty_exact(parents, bd, v1, sub1)
            if not ok_e:
                print(f"FAIL EMPTY PROOF {mpath}: box={bd}")
                return False
            n_emp += 1
        elif lf["status"] == "OK":
            cpath = lf["cert"]
            tot_bytes += os.path.getsize(cpath)
            ok_c, msg, dt = verify_cert(cpath, expected_parents=parents, verbose=False)
            if not ok_c:
                print(f"FAIL CERT {cpath}: {msg}")
                return False
            n_ok += 1
        elif not allow_partial:
            print(f"FAIL NON-CLOSED LEAF {lf['status']}: {bd}")
            return False

    if not allow_partial:
        ok_cov, gap = covers_exact_dict(root, leaf_boxes)
        if not ok_cov:
            print(f"FAIL COVERAGE {mpath}: gap={gap}")
            return False
        cov_str = "exact_coverage=True"
    else:
        # Check union(leaves + pending_boxes) covers root!
        for pb in m.get("pending_boxes", []):
            leaf_boxes.append({int(k): (Fraction(v[0]), Fraction(v[1])) for k, v in pb.items()})
        ok_cov, gap = covers_exact_dict(root, leaf_boxes)
        if not ok_cov:
            print(f"FAIL PARTIAL+PENDING COVERAGE {mpath}: gap={gap}")
            return False
        cov_str = f"partial_plus_pending_coverage=True (pending={m['pending']}, gaps={m['gaps']})"

    print(f"PASS {m['name']}: ok={n_ok} empty={n_emp} total_gz={tot_bytes/1024:.1f}KB {cov_str} bareiss=100% dt={time.time()-t0:.2f}s")
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("manifests", nargs="+")
    args = ap.parse_args()
    all_ok = all(verify_manifest(p, allow_partial=args.allow_partial) for p in args.manifests)
    sys.exit(0 if all_ok else 1)

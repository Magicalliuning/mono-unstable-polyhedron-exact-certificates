#!/usr/bin/env python3
"""Production unlimited-size V=12 tree certifier v2 with:
  1. Dynamic non-degenerate 2-apex selection (0, b):
       Ranks candidate spine vertices b by proximity of x_b midpoint to 0.42
       (avoiding x_b >= 0.75 where (0, b) degenerates toward 1-apex (0), and
       avoiding x_b <= -0.05 behind the equator).
       Tries fast 1r across ranked apices FIRST before falling back to 3r!
  2. Spine-prefix adaptive branching with exact Fraction bounds and
     pure-integer outward tree depth lower bounds (zero float in domain bounds).
  3. Exact zero-float empty-box pruning from 2*v_i.(v_p - v_i) >= 0.
  4. Inline zero-float Bareiss verification of every saved .cert.json.gz.
  5. Atomic manifest checkpointing after EVERY box + --resume-from + --init-boxes
     so zero work is ever lost across interruptions or restarts.
"""
import argparse
from collections import deque
from fractions import Fraction
import gzip
import json
import math
import os
import sys
import time
import numpy as np
import clarabel
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mb_sweep_298 as mb
import verify_tree_cert as vtc


def _cdiv(a, b):
    return -((-a) // b)


def _atan_inv_iv(q, scale):
    s_lo = s_hi = 0
    q2 = q * q
    p = q
    k = 0
    while True:
        denom = (2 * k + 1) * p
        tl = scale // denom
        th = _cdiv(scale, denom)
        if k % 2 == 0:
            s_lo += tl
            s_hi += th
            if th <= 1 and k >= 6:
                return s_lo - th, s_hi
        else:
            s_lo -= th
            s_hi -= tl
            if th <= 1 and k >= 6:
                return s_lo, s_hi + th
        p *= q2
        k += 1


def _cos_upper_T(x_lo, scale):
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
        x_lo = pi_lo // m
        c_hi = _cos_upper_T(x_lo, T)
        p_hi = T
        for _ in range(m):
            p_hi = _cdiv(p_hi * c_hi, T)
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
                s.add(i)
                changed = True
    return s


def is_box_empty_exact(parents, box_dict, v1, sub1):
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


def select_dynamic_apices(spine, bx, lbs, max_1r=3, max_3r=2, fallback_apices=(2, 1)):
    """Rank candidate second apex b along spine (and unboxed fallback) for box bx.

    Empirical rule (confirmed by degenerate-apex sweep):
      Optimal x_b is near 0.42 (~65 deg from v_0).
      When x_1 >= 0.75 and x_2 >= 0.72, b=1 and b=2 degenerate toward 1-apex (0).
      Behind the equator (x_b < -0.05) also loses effectiveness sharply.
    """
    scored = []
    # Check all spine vertices except leaf end (depth <= len(spine) - 1)
    for idx, u in enumerate(spine[:min(7, len(spine))]):
        if u in bx:
            lo, hi = float(bx[u][0]), float(bx[u][1])
            mid = 0.5 * (lo + hi)
            w = hi - lo
            pen = abs(mid - 0.42) + 0.15 * w
            if lo >= 0.72:
                pen += 2.0 + 3.0 * (lo - 0.72)
            elif mid >= 0.72:
                pen += 0.6 + 2.0 * (mid - 0.72)
            if hi <= -0.05:
                pen += 2.0 + 2.0 * (-0.05 - hi)
            elif mid < 0.0:
                pen += 0.5 + 1.5 * (-mid)
            scored.append((pen, 0, idx, u))
        else:
            # Prefer spine vertex right after the deepest boxed vertex if it's still near the middle
            # Fallback rank for unboxed: prefer b=2, b=3, b=1, b=4
            lo_def = float(lbs[u])
            if lo_def >= -0.6:
                base_ord = {2: 0.35, 3: 0.45, 1: 0.55, 4: 0.65}.get(idx + 1, 0.9 + 0.1 * idx)
                scored.append((base_ord + 0.4, 1, idx, u))
    scored.sort()
    cand_1r = []
    for _, _, _, u in scored:
        if u not in cand_1r:
            cand_1r.append(u)
        if len(cand_1r) >= max_1r:
            break
    for fb in fallback_apices:
        if fb not in cand_1r and fb in spine:
            cand_1r.append(fb)
    # Trim to max_1r while keeping at least 1 unboxed/near-mid fallback if needed
    cand_1r = cand_1r[:max_1r]
    cand_3r = cand_1r[:max_3r]
    return cand_1r, cand_3r


def solve_and_pack_cert(parents, a, b, rhos, box_dict, eps_cap=0.05, max_iter=70, Q=10**8):
    n = len(parents)
    boxes = [(i, box_dict[i][0], box_dict[i][1]) for i in sorted(box_dict.keys())]
    n_parts, atoms = mb.build_two_apex_mr_atoms_exact(n, a, b, rhos)
    dim0, dim1 = n, n - 1
    idx0, sdim0 = mb.sym_pack_idx(dim0)
    idx1, sdim1 = mb.sym_pack_idx(dim1)
    sq2 = math.sqrt(2.0)
    last = n_parts - 1
    off = 0
    H0_off = [off + r * sdim0 for r in range(last)]; off += last * sdim0
    t0_off = off; off += last
    d0_off = [off + r * dim0 for r in range(n_parts)]; off += n_parts * dim0
    H1_off = [off + r * sdim1 for r in range(last)]; off += last * sdim1
    t1_off = off; off += last
    d1_off = [off + r * dim1 for r in range(n_parts)]; off += n_parts * dim1
    n_pv = off
    n_arrows = n - 1
    ng = 2 * n_arrows
    n_box = len(boxes)
    n_atoms = len(atoms)
    gamma_off = off; off += n_atoms * ng
    beta_off = off; off += n_atoms * n_box
    eps_var = off; off += 1
    n_vars = off

    def add_sym(rbase, idx_map, md, vcol, coeff):
        for (i, j), v in md.items():
            if i < j:
                continue
            rows.append(rbase + idx_map[(i, j)])
            cols.append(vcol)
            vals.append(-coeff * v * (1.0 if i == j else sq2))

    def tet_Q(tet, shift=0):
        vs = [v - shift for v in tet if v >= shift]
        d = {}
        for i in vs:
            d[(i, i)] = d.get((i, i), 0.0) + 2.0
        for ii in range(len(vs)):
            for jj in range(ii + 1, len(vs)):
                u, v = max(vs[ii], vs[jj]), min(vs[ii], vs[jj])
                d[(u, v)] = d.get((u, v), 0.0) + 1.0
        return d

    C0 = [{(i, i): 2.0, (max(i, p), min(i, p)): -(2.0 if i == p else 1.0)} for i, p in enumerate(parents[1:], 1)]
    C1 = []
    for i, p in enumerate(parents[1:], 1):
        d = {(i - 1, i - 1): 2.0}
        if p >= 1:
            u, v = max(i - 1, p - 1), min(i - 1, p - 1)
            d[(u, v)] = d.get((u, v), 0.0) - (2.0 if u == v else 1.0)
        C1.append(d)
    K0 = [{(0, 0): -1.0, (i, i): 1.0} for i in range(1, n)]
    K1 = [{(i - 1, i - 1): 1.0} for i in range(1, n)]
    J0 = [{(bi, bi): 2.0, (bi, 0): -(float(lv) + float(rv)), (0, 0): 2.0 * float(lv) * float(rv)} for (bi, lv, rv) in boxes]

    rows, cols, vals, b_list, cones = [], [], [], [], []
    r_cur = 0
    nn = n_atoms * (ng + n_box)
    for k in range(nn):
        rows.append(r_cur + k); cols.append(gamma_off + k); vals.append(-1.0); b_list.append(0.0)
    cones.append(clarabel.NonnegativeConeT(nn)); r_cur += nn
    for k in range(n_pv):
        rows.append(r_cur); cols.append(k); vals.append(1.0); b_list.append(1.0); r_cur += 1
        rows.append(r_cur); cols.append(k); vals.append(-1.0); b_list.append(1.0); r_cur += 1
    rows.append(r_cur); cols.append(eps_var); vals.append(1.0); b_list.append(eps_cap); r_cur += 1
    cones.append(clarabel.NonnegativeConeT(2 * n_pv + 1))

    for ai, atom in enumerate(atoms):
        ps, pQ0, pQ1, ps0, ps1 = {}, {}, {}, {}, {}
        for r, tet, c_int in atom:
            cf = float(c_int)
            ps[r] = ps.get(r, 0.0) + cf
            q0 = pQ0.setdefault(r, {})
            q1 = pQ1.setdefault(r, {})
            for kk, v in tet_Q(tet, 0).items():
                q0[kk] = q0.get(kk, 0.0) + cf * v
            for kk, v in tet_Q(tet, 1).items():
                q1[kk] = q1.get(kk, 0.0) + cf * v
            s0 = ps0.setdefault(r, {})
            s1 = ps1.setdefault(r, {})
            for v in tet:
                s0[v] = s0.get(v, 0.0) + cf
                if v >= 1:
                    s1[v - 1] = s1.get(v - 1, 0.0) + cf
        rb0 = r_cur
        for r, cs in ps.items():
            if r < last:
                for kk in range(sdim0):
                    rows.append(rb0 + kk); cols.append(H0_off[r] + kk); vals.append(-cs)
                add_sym(rb0, idx0, pQ0[r], t0_off + r, 1.0)
            else:
                for rr in range(last):
                    for kk in range(sdim0):
                        rows.append(rb0 + kk); cols.append(H0_off[rr] + kk); vals.append(cs)
                    add_sym(rb0, idx0, pQ0[r], t0_off + rr, -1.0)
            for di in range(dim0):
                for ji, sj in ps0[r].items():
                    if di == ji:
                        rows.append(rb0 + idx0[(di, di)]); cols.append(d0_off[r] + di); vals.append(-2.0 * sj)
                    else:
                        u, v = max(di, ji), min(di, ji)
                        rows.append(rb0 + idx0[(u, v)]); cols.append(d0_off[r] + di); vals.append(-sq2 * sj)
        gb = gamma_off + ai * ng
        for i in range(n_arrows):
            add_sym(rb0, idx0, C0[i], gb + i, 1.0)
        for i in range(n_arrows):
            add_sym(rb0, idx0, K0[i], gb + n_arrows + i, 1.0)
        bb = beta_off + ai * n_box
        for bi in range(n_box):
            add_sym(rb0, idx0, J0[bi], bb + bi, 1.0)
        for di in range(dim0):
            rows.append(rb0 + idx0[(di, di)]); cols.append(eps_var); vals.append(1.0)
        b_list.extend([0.0] * sdim0); cones.append(clarabel.PSDTriangleConeT(dim0)); r_cur += sdim0

        rb1 = r_cur
        for r, cs in ps.items():
            if r < last:
                for kk in range(sdim1):
                    rows.append(rb1 + kk); cols.append(H1_off[r] + kk); vals.append(-cs)
                add_sym(rb1, idx1, pQ1[r], t1_off + r, 1.0)
            else:
                for rr in range(last):
                    for kk in range(sdim1):
                        rows.append(rb1 + kk); cols.append(H1_off[rr] + kk); vals.append(cs)
                    add_sym(rb1, idx1, pQ1[r], t1_off + rr, -1.0)
            for di in range(dim1):
                for ji, sj in ps1[r].items():
                    if di == ji:
                        rows.append(rb1 + idx1[(di, di)]); cols.append(d1_off[r] + di); vals.append(-2.0 * sj)
                    else:
                        u, v = max(di, ji), min(di, ji)
                        rows.append(rb1 + idx1[(u, v)]); cols.append(d1_off[r] + di); vals.append(-sq2 * sj)
        for i in range(n_arrows):
            add_sym(rb1, idx1, C1[i], gb + i, 1.0)
        for i in range(n_arrows):
            add_sym(rb1, idx1, K1[i], gb + n_arrows + i, 1.0)
        for di in range(dim1):
            rows.append(rb1 + idx1[(di, di)]); cols.append(eps_var); vals.append(1.0)
        b_list.extend([0.0] * sdim1); cones.append(clarabel.PSDTriangleConeT(dim1)); r_cur += sdim1

    t0 = time.time()
    st = clarabel.DefaultSettings()
    st.verbose = False
    st.max_iter = max_iter
    st.tol_gap_abs = 1e-6
    st.tol_gap_rel = 1e-6
    st.tol_feas = 1e-7
    sol = clarabel.DefaultSolver(
        sparse.csc_matrix((n_vars, n_vars)),
        np.r_[np.zeros(eps_var), [-1.0]],
        sparse.csc_matrix((vals, (rows, cols)), shape=(r_cur, n_vars)),
        np.array(b_list, dtype=np.float64), cones, st
    ).solve()
    dt = time.time() - t0
    eps = float(sol.x[eps_var]) if sol.x is not None else -1.0
    if sol.x is None or eps <= 0:
        return str(sol.status), eps, dt, None

    x = list(sol.x)
    params_int = []
    for r in range(last):
        for i in range(dim0):
            for j in range(i + 1):
                val = x[H0_off[r] + idx0[(i, j)]]
                if i != j:
                    val /= sq2
                params_int.append(int(round(val * Q)))
    for r in range(last):
        params_int.append(int(round(x[t0_off + r] * Q)))
    for r in range(n_parts):
        for i in range(dim0):
            params_int.append(int(round(x[d0_off[r] + i] * Q)))
    for r in range(last):
        for i in range(dim1):
            for j in range(i + 1):
                val = x[H1_off[r] + idx1[(i, j)]]
                if i != j:
                    val /= sq2
                params_int.append(int(round(val * Q)))
    for r in range(last):
        params_int.append(int(round(x[t1_off + r] * Q)))
    for r in range(n_parts):
        for i in range(dim1):
            params_int.append(int(round(x[d1_off[r] + i] * Q)))

    gamma_int = [max(0, int(round(x[gamma_off + k] * Q))) for k in range(n_atoms * ng)]
    beta_int = [max(0, int(round(x[beta_off + k] * Q))) for k in range(n_atoms * n_box)]

    cert = {
        "n": n,
        "parents": list(parents),
        "a": a,
        "b": b,
        "rhos": [[int(p), int(q)] for (p, q) in rhos],
        "boxes": [[int(bi), str(lv), str(rv)] for (bi, lv, rv) in boxes],
        "use_norm_bound": True,
        "Q": int(Q),
        "n_parts": n_parts,
        "n_atoms": n_atoms,
        "ng": ng,
        "n_box": n_box,
        "eps": eps,
        "params_int": params_int,
        "gamma_int": gamma_int,
        "beta_int": beta_int,
    }
    return str(sol.status), eps, dt, cert


def save_manifest_atomic(mpath, manifest):
    tmp = mpath + ".tmp"
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp, mpath)


def mem_available_gib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        return 999.0
    return 999.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--apex-mode", choices=["dynamic", "fixed"], default="dynamic")
    ap.add_argument("--apices", default="2,1", help="Comma-separated fixed apices when --apex-mode fixed")
    ap.add_argument("--max-1r", type=int, default=3)
    ap.add_argument("--max-3r", type=int, default=2)
    ap.add_argument("--x1-lo", default="0/1")
    ap.add_argument("--x1-hi", default="1/1")
    ap.add_argument("--init-boxes-json", default="", help="Optional JSON list of initial box dicts")
    ap.add_argument("--resume-from", default="", help="Optional existing manifest.json to resume")
    ap.add_argument("--seed-leaves-from", default="", help="Optional manifest.json whose first N leaves are preserved")
    ap.add_argument("--seed-leaf-count", type=int, default=0)
    ap.add_argument("--max-boxes", type=int, default=60)
    ap.add_argument("--eps-thresh", type=float, default=1e-4)
    ap.add_argument("--min-width", type=float, default=0.0625)
    ap.add_argument("--max-active-dims", type=int, default=6)
    ap.add_argument("--use-3r", action="store_true")
    ap.add_argument("--use-dfs", action="store_true")
    ap.add_argument("--out-dir", default="certs")
    ap.add_argument("--min-mem-gib", type=float, default=12.0)
    args = ap.parse_args()

    parents = tuple(int(x) for x in args.tree.split(","))
    n = len(parents)
    lbs = exact_tree_x_lbs_frac(parents)
    children = [[] for _ in range(n)]
    for i in range(1, n):
        children[parents[i]].append(i)

    def height(u):
        return 0 if not children[u] else 1 + max(height(c) for c in children[u])

    spine = []
    cur = 0
    while children[cur]:
        nxt = max(children[cur], key=height)
        spine.append(nxt)
        cur = nxt
    v1 = spine[0]
    sub1 = subtree_of(parents, v1)
    r3 = [(1, 2), (1, 1), (2, 1)]

    tdir = os.path.join(args.out_dir, args.name)
    os.makedirs(tdir, exist_ok=True)
    mpath = os.path.join(tdir, "manifest.json")
    x1_lo, x1_hi = Fraction(args.x1_lo), Fraction(args.x1_hi)

    leaves = []
    ok = empty = gaps = 0
    next_cert_idx = 0
    elapsed_prev = 0.0
    if args.resume_from:
        rm = json.load(open(args.resume_from))
        assert tuple(rm["parents"]) == parents, "parent mismatch on resume"
        x1_lo, x1_hi = Fraction(rm["x1_lo"]), Fraction(rm["x1_hi"])
        leaves = list(rm["leaves"])
        ok = sum(1 for lf in leaves if lf["status"] == "OK")
        empty = sum(1 for lf in leaves if lf["status"] == "EMPTY")
        gaps = sum(1 for lf in leaves if lf["status"] == "GAP")
        next_cert_idx = ok
        elapsed_prev = float(rm.get("elapsed_s", 0.0))
        q = deque([({int(k): (Fraction(v[0]), Fraction(v[1])) for k, v in pb.items()}, len(pb)) for pb in rm["pending_boxes"]])
    else:
        if args.seed_leaves_from and args.seed_leaf_count > 0:
            sm = json.load(open(args.seed_leaves_from))
            assert tuple(sm["parents"]) == parents, "parent mismatch on seed"
            for lf in sm["leaves"][:args.seed_leaf_count]:
                leaves.append(lf)
                if lf["status"] == "OK":
                    ok += 1
                elif lf["status"] == "EMPTY":
                    empty += 1
                elif lf["status"] == "GAP":
                    gaps += 1
            next_cert_idx = ok
        if args.init_boxes_json:
            raw_bxs = json.loads(args.init_boxes_json)
            q = deque([({int(k): (Fraction(v[0]), Fraction(v[1])) for k, v in rb.items()}, len(rb)) for rb in raw_bxs])
        else:
            q = deque([({v1: (x1_lo, x1_hi)}, 0)])

    fixed_apices = [int(x) for x in args.apices.split(",") if x.strip()]
    t_all = time.time()
    print(f"=== CERTIFYING v2 {args.name} spine={spine} apex_mode={args.apex_mode} x1=[{x1_lo},{x1_hi}] use_3r={args.use_3r} init_q={len(q)} seed_ok={ok} ===", flush=True)

    def checkpoint():
        manifest = {
            "name": args.name,
            "parents": list(parents),
            "apex_mode": args.apex_mode,
            "x1_lo": str(x1_lo),
            "x1_hi": str(x1_hi),
            "ok": ok,
            "empty": empty,
            "gaps": gaps,
            "pending": len(q),
            "elapsed_s": elapsed_prev + (time.time() - t_all),
            "leaves": leaves,
            "pending_boxes": [{str(k): [str(v[0]), str(v[1])] for k, v in sorted(b.items())} for b, _ in q],
        }
        save_manifest_atomic(mpath, manifest)

    while q and (ok + gaps) < args.max_boxes:
        mem_gib = mem_available_gib()
        if mem_gib < args.min_mem_gib:
            print(f"  [MEM GUARD] MemAvailable={mem_gib:.2f} GiB < {args.min_mem_gib:.2f} GiB; checkpointing and stopping!", flush=True)
            checkpoint()
            sys.exit(2)

        bx, dep = q.pop() if args.use_dfs else q.popleft()
        is_emp, reason = is_box_empty_exact(parents, bx, v1, sub1)
        bstr = ",".join(f"x{k}[{float(v[0]):.3f},{float(v[1]):.3f}]" for k, v in sorted(bx.items()))
        if is_emp:
            empty += 1
            leaves.append({"status": "EMPTY", "reason": reason,
                           "box": {str(k): [str(v[0]), str(v[1])] for k, v in sorted(bx.items())}})
            print(f"  EMP #{empty:2d} d={dep} ({reason}) | {bstr}", flush=True)
            checkpoint()
            continue

        if args.apex_mode == "dynamic":
            ap_1r, ap_3r = select_dynamic_apices(spine, bx, lbs, max_1r=args.max_1r, max_3r=args.max_3r)
        else:
            ap_1r, ap_3r = fixed_apices, fixed_apices

        st = "None"; eps = -1.0; dt = 0.0; cert = None; tier = "none"
        tried = []
        for ap_b in ap_1r:
            st, eps, dt, cert = solve_and_pack_cert(parents, 0, ap_b, [(1, 1)], bx)
            tier = f"1r_a{ap_b}"
            tried.append(f"{tier}:{eps:+.2e}({dt:.0f}s)")
            if eps >= args.eps_thresh and st in ("Solved", "AlmostSolved") and cert is not None:
                break
        if (eps < args.eps_thresh or st not in ("Solved", "AlmostSolved")) and args.use_3r and (len(bx) >= 2 or float(bx[v1][1] - bx[v1][0]) <= 0.25):
            for ap_b in ap_3r:
                st, eps, dt, cert = solve_and_pack_cert(parents, 0, ap_b, r3, bx)
                tier = f"3r_a{ap_b}"
                tried.append(f"{tier}:{eps:+.2e}({dt:.0f}s)")
                if eps >= args.eps_thresh and st in ("Solved", "AlmostSolved") and cert is not None:
                    break

        if eps >= args.eps_thresh and st in ("Solved", "AlmostSolved") and cert is not None:
            cpath = os.path.join(tdir, f"box_{next_cert_idx:04d}.cert.json.gz")
            with gzip.open(cpath, "wt", encoding="utf-8") as gf:
                json.dump(cert, gf, separators=(",", ":"))
            v_ok, v_msg, v_dt = vtc.verify_cert(cpath, expected_parents=parents, verbose=False)
            if v_ok:
                ok += 1
                next_cert_idx += 1
                sz_kb = os.path.getsize(cpath) / 1024.0
                leaves.append({
                    "status": "OK", "tier": tier, "cert": cpath,
                    "eps_float": eps, "size_kb": sz_kb,
                    "box": {str(k): [str(v[0]), str(v[1])] for k, v in sorted(bx.items())},
                })
                print(f"  OK #{ok:2d} d={dep} {tier} eps={eps:+.3e} BAREISS=PASS({v_dt:.2f}s,{sz_kb:.1f}KB) [{'; '.join(tried)}] | {bstr}", flush=True)
                checkpoint()
                continue
            else:
                os.remove(cpath)
                print(f"  [WARN] Bareiss rejected rounded cert at eps={eps:+.3e}, splitting!", flush=True)

        # Smart spine-prefix branching: narrow x_1 <= 0.25 first, then expand up to max_active_dims
        n_active = sum(1 for v in spine if v in bx)
        bx2 = dict(bx)
        if n_active == 1 and float(bx2[spine[0]][1] - bx2[spine[0]][0]) > 0.25:
            dim = spine[0]
        else:
            if n_active == 1 and len(spine) > 1:
                bx2[spine[1]] = (lbs[spine[1]], Fraction(1, 1))
            elif n_active == 2 and len(spine) > 2 and float(bx2[spine[0]][1] - bx2[spine[0]][0]) <= 0.25:
                bx2[spine[2]] = (lbs[spine[2]], Fraction(1, 1))
            elif (n_active >= 2
                  and all(float(bx2[spine[j]][1] - bx2[spine[j]][0]) <= 0.35 for j in range(n_active))
                  and n_active < min(args.max_active_dims, len(spine))):
                nv = spine[n_active]
                bx2[nv] = (lbs[nv], Fraction(1, 1))
            cands = [(float(v[1] - v[0]), k) for k, v in bx2.items() if float(v[1] - v[0]) >= args.min_width]
            if not cands:
                gaps += 1
                leaves.append({"status": "GAP", "eps_float": eps,
                               "box": {str(k): [str(v[0]), str(v[1])] for k, v in sorted(bx.items())}})
                print(f"  GAP #{gaps:2d} d={dep} [{'; '.join(tried)}] | {bstr}", flush=True)
                checkpoint()
                continue
            _, dim = max(cands)
        lo, hi = bx2[dim]
        mid = (lo + hi) / 2
        print(f"  SP d={dep} -> x{dim}@{float(mid):.4f} [{'; '.join(tried)}] | {bstr}", flush=True)
        for nlo, nhi in ((lo, mid), (mid, hi)):
            nb = dict(bx2)
            nb[dim] = (nlo, nhi)
            q.append((nb, dep + 1))
        checkpoint()

    checkpoint()
    print(f"DONE {args.name}: ok={ok} empty={empty} gaps={gaps} pending={len(q)} dt={elapsed_prev + time.time()-t_all:.1f}s -> {mpath}", flush=True)


if __name__ == "__main__":
    main()

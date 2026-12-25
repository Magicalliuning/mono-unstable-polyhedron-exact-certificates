#!/usr/bin/env python3
"""Track B: Canonical rooted tree enumeration (n=10,11,12), height>=5 & diameter>=8
pruning, and independent coupled multi-apex mixed-fan Clarabel SDP prober.
"""
import argparse
import itertools
import math
import time
from collections import Counter


def gen_trees(n):
    """Canonical rooted trees on n vertices (0 is root), verified against A000081."""
    # Represent a rooted tree as a nested sorted tuple of child subtrees.
    memo = {1: [()]}

    def trees_of_size(k):
        if k in memo:
            return memo[k]
        # partitions of k-1 into child subtree sizes
        res = []

        def build(rem, max_sz, min_idx, chosen):
            if rem == 0:
                res.append(tuple(chosen))
                return
            hi = min(rem, max_sz)
            for sz in range(hi, 0, -1):
                sub = trees_of_size(sz)
                start = min_idx if sz == max_sz else 0
                for idx in range(start, len(sub)):
                    chosen.append(sub[idx])
                    build(rem - sz, sz, idx, chosen)
                    chosen.pop()

        build(k - 1, k - 1, 0, [])
        memo[k] = res
        return res

    return trees_of_size(n)


def tree_to_parents(t):
    """Convert canonical tuple tree to preorder parent tuple (parents[0] = -1)."""
    parents = []

    def dfs(node, p):
        idx = len(parents)
        parents.append(p)
        for ch in node:
            dfs(ch, idx)

    dfs(t, -1)
    return tuple(parents)


def tree_metrics(parents):
    """Return (height, diameter, branch_depths_from_root)."""
    n = len(parents)
    depth = [0] * n
    children = [[] for _ in range(n)]
    for i in range(1, n):
        depth[i] = depth[parents[i]] + 1
        children[parents[i]].append(i)
    height = max(depth)

    # Diameter = max over all nodes u of sum of top 2 subtree depths (or top 1 if 1 child)
    sub_h = [0] * n
    diam = 0
    for i in range(n - 1, -1, -1):
        hs = sorted((sub_h[c] + 1 for c in children[i]), reverse=True)
        if not hs:
            sub_h[i] = 0
        else:
            sub_h[i] = hs[0]
            if len(hs) >= 2:
                diam = max(diam, hs[0] + hs[1])
            else:
                diam = max(diam, hs[0])
    # Root branch depths
    bdepths = sorted((sub_h[c] + 1 for c in children[0]), reverse=True)
    return height, diam, bdepths


def stats_cmd():
    for n in (10, 11, 12):
        t0 = time.time()
        ts = gen_trees(n)
        cnt_hd = Counter()
        surv = []
        for idx, t in enumerate(ts):
            p = tree_to_parents(t)
            h, d, bd = tree_metrics(p)
            cnt_hd[(h, d)] += 1
            if h >= 5 and d >= 8:
                surv.append((idx, p, h, d, bd))
        print(f"n={n}: total={len(ts)} (gen {time.time()-t0:.2f}s), height>=5 & diam>=8: {len(surv)}")
        if n <= 12:
            print("  (h>=5, d>=8) breakdown:", sorted(Counter((x[2], x[3]) for x in surv).items()))
            # Also count height>=5 & diam>=7, and diam>=8 alone
            c_h5 = sum(v for (h, d), v in cnt_hd.items() if h >= 5)
            c_d8 = sum(v for (h, d), v in cnt_hd.items() if d >= 8)
            c_d7 = sum(v for (h, d), v in cnt_hd.items() if d >= 7)
            print(f"  height>=5: {c_h5}, diam>=7: {c_d7}, diam>=8: {c_d8}")
            if n == 12:
                # Show some of the hardest trees (min max-branch-length = 2-chain balanced)
                two_chains = [x for x in surv if len(x[4]) == 2]
                print(f"  2-branch trees among survivors: {len(two_chains)}")
                for x in two_chains[:10]:
                    print(f"    idx={x[0]} h={x[2]} d={x[3]} bd={x[4]} p={x[1]}")
                # Find (6,5) specifically
                for x in surv:
                    if x[4] == [6, 5]:
                        print(f"    [6,5] tree: idx={x[0]} p={x[1]}")
                    if x[4] == [7, 4]:
                        print(f"    [7,4] tree: idx={x[0]} p={x[1]}")
                    if x[4] == [5, 5, 1]:
                        print(f"    [5,5,1] tree: idx={x[0]} p={x[1]}")


def build_mixed_atoms(n, apices, heights, pairs):
    """Build exact coupled multi-apex mixed-fan atoms.

    apices: tuple of distinct vertex indices in 0..n-1
    heights: tuple of positive floats (same length as apices)
    pairs: list of tuples (a, b) with a, b in apices (a < b)

    Partitions:
      - ordinary fan ('F', a) for a in apices
      - mixed partition ('M', (a, b)) for (a, b) in pairs

    Each atom is a list of (part_id, tet_tuple, coeff).
    """
    m = len(apices)
    h_map = {a: float(h) for a, h in zip(apices, heights)}
    part_ids = {}
    pid = 0
    for a in apices:
        part_ids[("F", a)] = pid
        pid += 1
    for pair in pairs:
        a, b = (pair[0], pair[1]) if pair[0] < pair[1] else (pair[1], pair[0])
        part_ids[("M", (a, b))] = pid
        pid += 1
    n_parts = pid

    atoms = []
    apex_set = set(apices)
    # 1. Single-apex atoms derived from boundary triangles F (size 3)
    for F in itertools.combinations(range(n), 3):
        Fset = set(F)
        eligible = [a for a in apices if a not in Fset]
        if not eligible:
            continue
        # Ordered non-empty subsets (prefixes) J of eligible
        for r in range(1, len(eligible) + 1):
            for perm in itertools.permutations(eligible, r):
                pos = {a: k for k, a in enumerate(perm)}
                atom = []
                for a in perm:
                    tet = tuple(sorted((a,) + F))
                    atom.append((part_ids[("F", a)], tet, h_map[a]))
                for pair in pairs:
                    a, b = (pair[0], pair[1]) if pair[0] < pair[1] else (pair[1], pair[0])
                    if a in pos and b in pos:
                        later = a if pos[a] > pos[b] else b
                        tet = tuple(sorted((later,) + F))
                        atom.append((part_ids[("M", (a, b))], tet, h_map[later]))
                atoms.append(atom)

    # 2. Mixed cells containing both apices of a pair (a, b)
    for pair in pairs:
        a, b = (pair[0], pair[1]) if pair[0] < pair[1] else (pair[1], pair[0])
        rest = [i for i in range(n) if i != a and i != b]
        pid_m = part_ids[("M", (a, b))]
        for i, j in itertools.combinations(rest, 2):
            tet = tuple(sorted((a, b, i, j)))
            atoms.append([(pid_m, tet, 1.0)])

    return n_parts, part_ids, atoms


def sym_pack_idx(k):
    """Return index map (i, j) -> idx in Clarabel PSDTriangleConeT svec (upper col-major = lower row-major)."""
    idx = {}
    c = 0
    for i in range(k):
        for j in range(i + 1):
            idx[(i, j)] = c
            idx[(j, i)] = c
            c += 1
    return idx, c


def solve_split_sdp(parents, apices, heights, pairs, boxes=None, use_norm_bound=False, delta=0.0, verbose=True):
    """Solve the dual LMI feasibility/margin problem in Clarabel.

    Variables:
      For each block b in (0, 1) (dim n and dim n-1):
        For each partition r in 0..n_parts-1:
          H_{b,r}: symmetric k_b x k_b, sum_r H_{b,r} = 0
          t_{b,r}: scalar, sum_r t_{b,r} = 0
          d_{b,r}: vector of length k_b
      For each atom alpha:
        gamma_{alpha, i} >= 0 for i=1..n-1 (SHARED across b=0,1!)
        beta_{alpha, box_idx} >= 0 for box constraints (ONLY b=0!)
      margin eps (maximize eps subject to M_{b,alpha} >= eps * I, and L_inf bound on H,t,d <= 1).

    Returns (status, eps_opt, solve_time).
    """
    import clarabel
    import numpy as np
    from scipy import sparse

    n = len(parents)
    n_parts, part_ids, atoms = build_mixed_atoms(n, apices, heights, pairs)
    n_atoms = len(atoms)
    boxes = boxes or []  # list of (label_i, l_val, r_val) where l_val <= x_i <= r_val

    if verbose:
        print(f"  SDP n={n} apices={apices} h={heights} pairs={pairs} n_parts={n_parts} n_atoms={n_atoms} boxes={boxes}", flush=True)

    # Precompute symmetric packed indices for block 0 (size n) and block 1 (size n-1)
    dim0 = n
    dim1 = n - 1
    idx0, sdim0 = sym_pack_idx(dim0)
    idx1, sdim1 = sym_pack_idx(dim1)

    # Variable layout:
    # Block 0: for r in 0..n_parts-2: H0[r] (sdim0), t0[r] (1); for r in 0..n_parts-1: d0[r] (dim0)
    # (last H0 and t0 are eliminated as -sum of others!)
    # Block 1: for r in 0..n_parts-2: H1[r] (sdim1), t1[r] (1); for r in 0..n_parts-1: d1[r] (dim1)
    # gamma: n_atoms * (n - 1)
    # beta: n_atoms * len(boxes)
    # eps: 1
    off = 0
    H0_off = []
    for _ in range(n_parts - 1):
        H0_off.append(off); off += sdim0
    t0_off = off; off += (n_parts - 1)
    d0_off = []
    for _ in range(n_parts):
        d0_off.append(off); off += dim0

    H1_off = []
    for _ in range(n_parts - 1):
        H1_off.append(off); off += sdim1
    t1_off = off; off += (n_parts - 1)
    d1_off = []
    for _ in range(n_parts):
        d1_off.append(off); off += dim1

    n_arrows = n - 1
    n_extra_k = (n - 1) if use_norm_bound else 0
    n_gamma_per_atom = n_arrows + n_extra_k
    gamma_off = off; off += n_atoms * n_gamma_per_atom
    n_box = len(boxes)
    beta_off = off; off += n_atoms * n_box
    eps_var = off; off += 1
    n_vars = off
    n_param_vars = gamma_off  # H, t, d bounded in [-1, 1]

    # Helpers to add symmetric matrix entry to sparse triplet list for row_base + svec_index
    sq2 = math.sqrt(2.0)

    def add_sym_entries(rows, cols, vals, rbase, idx_map, mat_dict, var_col, coeff):
        for (i, j), v in mat_dict.items():
            if i < j:
                continue
            r = rbase + idx_map[(i, j)]
            scale = 1.0 if i == j else sq2
            # Wait: in Clarabel PSDTriangleConeT, svec stacks column by column lower triangle with sqrt(2) off-diagonal!
            rows.append(r)
            cols.append(var_col)
            vals.append(-coeff * v * scale)  # A x + s = b, s in PSD => s = b - A x >= 0

    def tet_Q_dict(tet, shift=0):
        # tet vertices in 0..n-1; shift=1 drops 0 and shifts by -1
        vs = [v - shift for v in tet if v >= shift]
        d = {}
        for i in vs:
            d[(i, i)] = d.get((i, i), 0.0) + 2.0
        for a in range(len(vs)):
            for b in range(a + 1, len(vs)):
                u, v = vs[a], vs[b]
                if u < v:
                    u, v = v, u
                d[(u, v)] = d.get((u, v), 0.0) + 1.0
        return d

    def arrow_C_dict(i, p, shift=0):
        # L(e_i, e_i - e_p) = 2 e_i e_i^T - e_i e_p^T - e_p e_i^T
        d = {}
        ii = i - shift
        pp = p - shift
        if ii >= 0:
            d[(ii, ii)] = d.get((ii, ii), 0.0) + 2.0
        if ii >= 0 and pp >= 0:
            u, v = (ii, pp) if ii >= pp else (pp, ii)
            d[(u, v)] = d.get((u, v), 0.0) - (2.0 if u == v else 1.0)
        return d

    def norm_K_dict(i, shift=0):
        # e_i e_i^T - e_0 e_0^T (for ||vi||^2 - ||v0||^2 <= 0)
        d = {}
        if shift == 0:
            d[(0, 0)] = -1.0
        ii = i - shift
        if ii >= 0:
            d[(ii, ii)] = d.get((ii, ii), 0.0) + 1.0
        return d

    def box_J_dict(i, lv, rv):
        # -L(e_i - l e_0, e_i - r e_0) >= 0 so (x_i - l)(x_i - r) <= 0 => -(x_i-l)(x_i-r) >= 0
        # Wait: in our primal proof, [J]_A <= 0, so we ADD +beta * J to M_0, where J = +L(e_i - l e_0, e_i - r e_0)
        # Check: L(a, b) = a b^T + b a^T. On z z^T: 2 (z.a)(z.b) = 2 z_0^2 (x_i - l)(x_i - r) <= 0.
        # Adding +beta * J to M_0 makes M_0 >= 0 => [M_0 - beta J]_A >= [M_0]_A > 0! YES!
        d = {}
        d[(i, i)] = 2.0
        d[(i, 0)] = -(lv + rv)
        d[(0, 0)] = 2.0 * lv * rv
        return d

    # Precompute C_i and K_i and J dicts
    C0 = [arrow_C_dict(i, parents[i], 0) for i in range(1, n)]
    C1 = [arrow_C_dict(i, parents[i], 1) for i in range(1, n)]
    if delta > 0:
        for i in range(n - 1):
            C0[i][(0, 0)] = C0[i].get((0, 0), 0.0) - 2.0 * delta
    K0 = [norm_K_dict(i, 0) for i in range(1, n)] if use_norm_bound else []
    K1 = [norm_K_dict(i, 1) for i in range(1, n)] if use_norm_bound else []
    J0 = [box_J_dict(bi, lv, rv) for (bi, lv, rv) in boxes]

    # Build sparse A and b for: A x + s = b, s in K
    rows, cols, vals = [], [], []
    b_list = []
    cones = []
    r_cur = 0

    # 1. Nonnegative cone: gamma >= 0, beta >= 0
    nn_count = n_atoms * (n_gamma_per_atom + n_box)
    for k in range(nn_count):
        rows.append(r_cur + k)
        cols.append(gamma_off + k)
        vals.append(-1.0)
        b_list.append(0.0)
    cones.append(clarabel.NonnegativeConeT(nn_count))
    r_cur += nn_count

    # 2. Bound -1 <= H, t, d <= 1 (i.e. 1 - v >= 0 and 1 + v >= 0)
    for k in range(n_param_vars):
        rows.append(r_cur); cols.append(k); vals.append(1.0); b_list.append(1.0); r_cur += 1
        rows.append(r_cur); cols.append(k); vals.append(-1.0); b_list.append(1.0); r_cur += 1
    cones.append(clarabel.NonnegativeConeT(2 * n_param_vars))

    # 3. PSD blocks for each atom (block 0 and block 1): M_{b, alpha} - eps * I >= 0
    for ai, atom in enumerate(atoms):
        # Aggregate per-partition coefficients inside this atom:
        # coeff_r = sum c_{a,r,tet}
        # Q_r = sum c * Q_tet
        # s_r = sum c * s_tet
        # Note: block 0 and block 1
        part_sum = {}
        part_Q0 = {}
        part_Q1 = {}
        part_s0 = {}
        part_s1 = {}
        for r, tet, c in atom:
            part_sum[r] = part_sum.get(r, 0.0) + c
            q0 = part_Q0.setdefault(r, {})
            for key, val in tet_Q_dict(tet, 0).items():
                q0[key] = q0.get(key, 0.0) + c * val
            q1 = part_Q1.setdefault(r, {})
            for key, val in tet_Q_dict(tet, 1).items():
                q1[key] = q1.get(key, 0.0) + c * val
            s0 = part_s0.setdefault(r, {})
            s1 = part_s1.setdefault(r, {})
            for v in tet:
                s0[v] = s0.get(v, 0.0) + c
                if v >= 1:
                    s1[v - 1] = s1.get(v - 1, 0.0) + c

        # Block 0 PSD constraint (dim0)
        rb0 = r_cur
        last = n_parts - 1
        for r, csum in part_sum.items():
            if r < last:
                for k in range(sdim0):
                    rows.append(rb0 + k); cols.append(H0_off[r] + k); vals.append(-csum)
            else:
                for rr in range(last):
                    for k in range(sdim0):
                        rows.append(rb0 + k); cols.append(H0_off[rr] + k); vals.append(csum)
            q0 = part_Q0[r]
            if r < last:
                add_sym_entries(rows, cols, vals, rb0, idx0, q0, t0_off + r, 1.0)
            else:
                for rr in range(last):
                    add_sym_entries(rows, cols, vals, rb0, idx0, q0, t0_off + rr, -1.0)
            # L(d_{0,r}, s_r): entry (i,j) for i>=j is d_i s_j + d_j s_i
            sr = part_s0[r]
            for d_idx in range(dim0):
                dcol = d0_off[r] + d_idx
                for j_idx, sj in sr.items():
                    if d_idx == j_idx:
                        rows.append(rb0 + idx0[(d_idx, d_idx)]); cols.append(dcol); vals.append(-2.0 * sj)
                    else:
                        u, v = (d_idx, j_idx) if d_idx > j_idx else (j_idx, d_idx)
                        rows.append(rb0 + idx0[(u, v)]); cols.append(dcol); vals.append(-sq2 * sj)

        gb = gamma_off + ai * n_gamma_per_atom
        for i in range(n_arrows):
            add_sym_entries(rows, cols, vals, rb0, idx0, C0[i], gb + i, 1.0)
        for i in range(n_extra_k):
            add_sym_entries(rows, cols, vals, rb0, idx0, K0[i], gb + n_arrows + i, 1.0)
        bb = beta_off + ai * n_box
        for bi in range(n_box):
            add_sym_entries(rows, cols, vals, rb0, idx0, J0[bi], bb + bi, 1.0)
        # -eps * I => A has +1 on diagonal positions for eps_var
        for d_idx in range(dim0):
            rows.append(rb0 + idx0[(d_idx, d_idx)]); cols.append(eps_var); vals.append(1.0)
        b_list.extend([0.0] * sdim0)
        cones.append(clarabel.PSDTriangleConeT(dim0))
        r_cur += sdim0

        # Block 1 PSD constraint (dim1)
        rb1 = r_cur
        for r, csum in part_sum.items():
            if r < last:
                for k in range(sdim1):
                    rows.append(rb1 + k); cols.append(H1_off[r] + k); vals.append(-csum)
            else:
                for rr in range(last):
                    for k in range(sdim1):
                        rows.append(rb1 + k); cols.append(H1_off[rr] + k); vals.append(csum)
            q1 = part_Q1[r]
            if r < last:
                add_sym_entries(rows, cols, vals, rb1, idx1, q1, t1_off + r, 1.0)
            else:
                for rr in range(last):
                    add_sym_entries(rows, cols, vals, rb1, idx1, q1, t1_off + rr, -1.0)
            sr = part_s1[r]
            for d_idx in range(dim1):
                dcol = d1_off[r] + d_idx
                for j_idx, sj in sr.items():
                    if d_idx == j_idx:
                        rows.append(rb1 + idx1[(d_idx, d_idx)]); cols.append(dcol); vals.append(-2.0 * sj)
                    else:
                        u, v = (d_idx, j_idx) if d_idx > j_idx else (j_idx, d_idx)
                        rows.append(rb1 + idx1[(u, v)]); cols.append(dcol); vals.append(-sq2 * sj)

        for i in range(n_arrows):
            add_sym_entries(rows, cols, vals, rb1, idx1, C1[i], gb + i, 1.0)
        for i in range(n_extra_k):
            add_sym_entries(rows, cols, vals, rb1, idx1, K1[i], gb + n_arrows + i, 1.0)
        for d_idx in range(dim1):
            rows.append(rb1 + idx1[(d_idx, d_idx)]); cols.append(eps_var); vals.append(1.0)
        b_list.extend([0.0] * sdim1)
        cones.append(clarabel.PSDTriangleConeT(dim1))
        r_cur += sdim1

    t_build = time.time()
    A = sparse.csc_matrix((vals, (rows, cols)), shape=(r_cur, n_vars))
    P = sparse.csc_matrix((n_vars, n_vars))
    q = np.zeros(n_vars)
    q[eps_var] = -1.0  # maximize eps
    b = np.array(b_list, dtype=np.float64)

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 100
    settings.tol_gap_abs = 1e-8
    settings.tol_gap_rel = 1e-8
    settings.tol_feas = 1e-8
    solver = clarabel.DefaultSolver(P, q, A, b, cones, settings)
    sol = solver.solve()
    dt = time.time() - t_build
    eps_opt = float(sol.x[eps_var]) if sol.x is not None else float("nan")
    if verbose:
        print(f"    -> status={sol.status} eps={eps_opt:+.6e} dt={dt:.2f}s (vars={n_vars}, rows={r_cur})", flush=True)
    return str(sol.status), eps_opt, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stats", "test11", "probe12"], default="stats")
    args = ap.parse_args()

    if args.mode == "stats":
        stats_cmd()
    elif args.mode == "test11":
        # Self-test on 0thomas #3025548: 11-vertex parent word 0113056789 (prepend -1 for root 0)
        p = (-1, 0, 1, 1, 3, 0, 5, 6, 7, 8, 9)
        print("Self-test 11-vertex 0113056789 with apices=(0,5) h=(1,1) pairs=[(0,5)] (expect eps > 0!):")
        solve_split_sdp(p, (0, 5), (1.0, 1.0), [(0, 5)])
    elif args.mode == "probe12":
        # Test hardest 12-vertex trees!
        # [6,5]: root 0, chain1: 1-2-3-4-5-6 (len 6), chain2: 7-8-9-10-11 (len 5)
        p65 = (-1, 0, 1, 2, 3, 4, 5, 0, 7, 8, 9, 10)
        p74 = (-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10)
        p551 = (-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 9, 0)
        print("=== PROBE 12-VERTEX [6,5] ===")
        for apx, hts, prs in [
            ((0, 7), (1.0, 1.0), [(0, 7)]),
            ((0, 1), (1.0, 1.0), [(0, 1)]),
            ((0, 1, 7), (1.0, 1.0, 1.0), [(0, 1), (0, 7), (1, 7)]),
            ((0, 2, 7), (1.0, 1.0, 1.0), [(0, 2), (0, 7), (2, 7)]),
            ((0, 1, 7), (100.0, 75.0, 75.0), [(0, 1), (0, 7), (1, 7)]),
        ]:
            solve_split_sdp(p65, apx, hts, prs, use_norm_bound=False)
        print("=== PROBE 12-VERTEX [7,4] ===")
        for apx, hts, prs in [
            ((0, 1, 8), (1.0, 1.0, 1.0), [(0, 1), (0, 8), (1, 8)]),
            ((0, 2, 8), (1.0, 1.0, 1.0), [(0, 2), (0, 8), (2, 8)]),
        ]:
            solve_split_sdp(p74, apx, hts, prs)
        print("=== PROBE 12-VERTEX [5,5,1] ===")
        solve_split_sdp(p551, (0, 1, 6), (1.0, 1.0, 1.0), [(0, 1), (0, 6), (1, 6)])


if __name__ == "__main__":
    main()

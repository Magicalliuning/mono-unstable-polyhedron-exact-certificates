#!/usr/bin/env python3
"""Arbitrary-V diameter-template coupled multi-ratio 2-apex (and 3-apex) Clarabel SDP.

Combines:
  - track_b_diam.py's exact spine + bounded-branch-length template (covers ANY V!)
  - track_b_mr_sdp.py's multi-ratio 2-apex coupled mixed-fan atoms (no area denominator!)
Supports exact rational ratios rhos = [(num, den), ...] so certificate replay uses
small exact integers.
"""
import argparse
import fractions
import itertools
import math
import time
from concurrent.futures import ProcessPoolExecutor


def gen_slot_multisets(choices, k, spine_set):
    res = []

    def bt(start, cur):
        if len(cur) == k:
            res.append(tuple(cur))
            return
        for i in range(start, len(choices)):
            c = choices[i]
            if c in spine_set and cur and cur[-1] == c:
                continue
            cur.append(c)
            nxt = i + 1 if c in spine_set else i
            bt(nxt, cur)
            cur.pop()

    bt(0, [])
    return res


def normalize_rhos(rhos):
    """Accept floats or (num, den) tuples or Fractions; return sorted unique list of Fractions."""
    fracs = []
    for r in rhos:
        if isinstance(r, tuple):
            fracs.append(fractions.Fraction(r[0], r[1]))
        elif isinstance(r, fractions.Fraction):
            fracs.append(r)
        else:
            fracs.append(fractions.Fraction(r).limit_denominator(100))
    return sorted(set(fracs))


def build_template_mr_atoms(m, branch_lens, a, b, rhos):
    """Exact sound atoms for arbitrary-V spine 0..m + branch_lens, 2 apices (a, b) with multi-ratios.

    Partition ids:
      0: ordinary fan F_a
      1: ordinary fan F_b
      2 + ri: mixed lift M_{ab}^{(rho_ri)} where aF wins iff t_a / t_b < rho_ri
    Vertex identifiers inside an atom:
      ('S', k) for spine vertex k in 0..m
      ('P', j) for a branch-type terminal hanging off spine vertex j of length branch_lens[j]
    """
    rfracs = normalize_rhos(rhos)
    n_parts = 2 + len(rfracs)
    # Cuts in s = t_a / (t_a + t_b) in [0, 1]
    cuts = [fractions.Fraction(0, 1)] + [r / (1 + r) for r in rfracs] + [fractions.Fraction(1, 1)]
    cuts = sorted(set(cuts))

    chs = []
    for k in range(len(cuts) - 1):
        mid = (cuts[k] + cuts[k + 1]) / 2
        ratio_mid = mid / (1 - mid)
        ma = {ri: (a if ratio_mid < r else b) for ri, r in enumerate(rfracs)}
        for ep in (cuts[k], cuts[k + 1]):
            chs.append((ep, 1 - ep, ma))

    spine_ids = [("S", k) for k in range(m + 1)]
    ptype_ids = [("P", j) for j in sorted(branch_lens.keys()) if branch_lens[j] > 0]
    spine_set = set(spine_ids)
    all_choices = spine_ids + ptype_ids
    sa, sb = ("S", a), ("S", b)

    atoms = []
    # 1. Single-apex / coupled atoms from base triangles F (3 slots)
    for F in gen_slot_multisets(all_choices, 3, spine_set):
        Fset = set(F)
        ha = sa not in Fset
        hb = sb not in Fset
        if ha and not hb:
            atoms.append(("tri", F, [(0, (sa, 0, 1, 2), fractions.Fraction(1, 1))]))
        elif hb and not ha:
            atoms.append(("tri", F, [(1, (sb, 0, 1, 2), fractions.Fraction(1, 1))]))
        elif ha and hb:
            seen = set()
            for wa, wb, ma in chs:
                items = []
                if wa > 0:
                    items.append((0, (sa, 0, 1, 2), wa))
                if wb > 0:
                    items.append((1, (sb, 0, 1, 2), wb))
                for ri, win in ma.items():
                    wt = wa if win == a else wb
                    if wt > 0:
                        sw = sa if win == a else sb
                        items.append((2 + ri, (sw, 0, 1, 2), wt))
                key = tuple(items)
                if items and key not in seen:
                    seen.add(key)
                    atoms.append(("tri", F, items))

    # 2. Mixed cells M(sa, sb, slot0, slot1)
    allowed = [c for c in all_choices if c != sa and c != sb]
    for F2 in gen_slot_multisets(allowed, 2, spine_set):
        for ri in range(len(rfracs)):
            atoms.append(("mix", (sa, sb) + F2, [(2 + ri, (sa, sb, 0, 1), fractions.Fraction(1, 1))]))

    return n_parts, atoms


def sym_pack_idx(k):
    idx = {}
    c = 0
    for i in range(k):
        for j in range(i + 1):
            idx[(i, j)] = c
            idx[(j, i)] = c
            c += 1
    return idx, c


def solve_template_mr_sdp(
    m,
    branch_lens,
    a,
    b,
    rhos,
    boxes=None,
    use_norm_bound=True,
    delta=0.0,
    eps_cap=0.5,
    max_iter=120,
    verbose=False,
    return_solution=False,
):
    import clarabel
    import numpy as np
    from scipy import sparse

    n_parts, atoms = build_template_mr_atoms(m, branch_lens, a, b, rhos)
    n_spine = m + 1
    n_atoms = len(atoms)
    boxes = boxes or []

    sdim0_sp = n_spine * (n_spine + 1) // 2
    sdim1_sp = (n_spine - 1) * n_spine // 2
    idx0_sp, _ = sym_pack_idx(n_spine)
    idx1_sp, _ = sym_pack_idx(n_spine - 1)

    off = 0
    H0_off = []
    for _ in range(n_parts - 1):
        H0_off.append(off); off += sdim0_sp
    t0_off = off; off += (n_parts - 1)
    d0_off = []
    for _ in range(n_parts):
        d0_off.append(off); off += n_spine
    H1_off = []
    for _ in range(n_parts - 1):
        H1_off.append(off); off += sdim1_sp
    t1_off = off; off += (n_parts - 1)
    d1_off = []
    for _ in range(n_parts):
        d1_off.append(off); off += (n_spine - 1)
    n_param_vars = off

    atom_specs = []
    for kind, slots, items in atoms:
        n_loc = n_spine
        arrows = [(k, k - 1) for k in range(1, n_spine)]
        slot_loc = []
        for s in slots:
            if s[0] == "S":
                slot_loc.append(s[1])
            else:
                j = s[1]
                length = branch_lens[j]
                prev = j
                for _ in range(length):
                    v = n_loc
                    n_loc += 1
                    arrows.append((v, prev))
                    prev = v
                slot_loc.append(prev)
        loc_items = []
        if kind == "tri":
            for pid, (apex_sym, i0, i1, i2), c in items:
                tet = (apex_sym[1], slot_loc[i0], slot_loc[i1], slot_loc[i2])
                loc_items.append((pid, tet, float(c)))
        else:
            for pid, (pa, pb, i0, i1), c in items:
                tet = (pa[1], pb[1], slot_loc[2], slot_loc[3])
                loc_items.append((pid, tet, float(c)))
        atom_specs.append((n_loc, arrows, loc_items))

    gamma_offs, norm_offs, beta_offs = [], [], []
    n_box = len(boxes)
    for n_loc, arrows, _ in atom_specs:
        gamma_offs.append(off); off += len(arrows)
        if use_norm_bound:
            norm_offs.append(off); off += (n_loc - 1)
        else:
            norm_offs.append(-1)
        beta_offs.append(off); off += n_box
    eps_var = off; off += 1
    n_vars = off
    nn_count = eps_var - n_param_vars

    sq2 = math.sqrt(2.0)

    def add_sym(rows, cols, vals, rbase, idx_map, mat_dict, vcol, coeff):
        for (i, j), v in mat_dict.items():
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
                u, v = vs[ii], vs[jj]
                if u < v:
                    u, v = v, u
                d[(u, v)] = d.get((u, v), 0.0) + 1.0
        return d

    def arrow_C(i, p, shift=0, dlt=0.0):
        d = {}
        ii, pp = i - shift, p - shift
        if ii >= 0:
            d[(ii, ii)] = d.get((ii, ii), 0.0) + 2.0
        if ii >= 0 and pp >= 0:
            u, v = (ii, pp) if ii >= pp else (pp, ii)
            d[(u, v)] = d.get((u, v), 0.0) - (2.0 if u == v else 1.0)
        if shift == 0 and dlt > 0:
            d[(0, 0)] = d.get((0, 0), 0.0) - 2.0 * dlt
        return d

    J0 = [{(k, k): 2.0, (k, 0): -(lv + rv), (0, 0): 2.0 * lv * rv} for (k, lv, rv) in boxes]

    rows, cols, vals, b_list, cones = [], [], [], [], []
    r_cur = 0
    for k in range(nn_count):
        rows.append(r_cur + k); cols.append(n_param_vars + k); vals.append(-1.0); b_list.append(0.0)
    cones.append(clarabel.NonnegativeConeT(nn_count))
    r_cur += nn_count

    for k in range(n_param_vars):
        rows.append(r_cur); cols.append(k); vals.append(1.0); b_list.append(1.0); r_cur += 1
        rows.append(r_cur); cols.append(k); vals.append(-1.0); b_list.append(1.0); r_cur += 1
    rows.append(r_cur); cols.append(eps_var); vals.append(1.0); b_list.append(eps_cap); r_cur += 1
    cones.append(clarabel.NonnegativeConeT(2 * n_param_vars + 1))

    last = n_parts - 1
    for ai, (n_loc, arrows, loc_items) in enumerate(atom_specs):
        dim0, dim1 = n_loc, n_loc - 1
        idx0, sdim0 = sym_pack_idx(dim0)
        idx1, sdim1 = sym_pack_idx(dim1)

        part_sum, part_Q0, part_Q1, part_s0, part_s1 = {}, {}, {}, {}, {}
        for r, tet, c in loc_items:
            part_sum[r] = part_sum.get(r, 0.0) + c
            q0 = part_Q0.setdefault(r, {})
            for k, v in tet_Q(tet, 0).items():
                q0[k] = q0.get(k, 0.0) + c * v
            q1 = part_Q1.setdefault(r, {})
            for k, v in tet_Q(tet, 1).items():
                q1[k] = q1.get(k, 0.0) + c * v
            s0 = part_s0.setdefault(r, {})
            s1 = part_s1.setdefault(r, {})
            for v in tet:
                s0[v] = s0.get(v, 0.0) + c
                if v >= 1:
                    s1[v - 1] = s1.get(v - 1, 0.0) + c

        rb0 = r_cur
        for r, csum in part_sum.items():
            for si in range(n_spine):
                for sj in range(si + 1):
                    pk_loc = idx0[(si, sj)]
                    pk_sp = idx0_sp[(si, sj)]
                    if r < last:
                        rows.append(rb0 + pk_loc); cols.append(H0_off[r] + pk_sp); vals.append(-csum)
                    else:
                        for rr in range(last):
                            rows.append(rb0 + pk_loc); cols.append(H0_off[rr] + pk_sp); vals.append(csum)
            if r < last:
                add_sym(rows, cols, vals, rb0, idx0, part_Q0[r], t0_off + r, 1.0)
            else:
                for rr in range(last):
                    add_sym(rows, cols, vals, rb0, idx0, part_Q0[r], t0_off + rr, -1.0)
            sr = part_s0[r]
            for di in range(n_spine):
                dcol = d0_off[r] + di
                for ji, sj in sr.items():
                    if di == ji:
                        rows.append(rb0 + idx0[(di, di)]); cols.append(dcol); vals.append(-2.0 * sj)
                    else:
                        u, v = (di, ji) if di > ji else (ji, di)
                        rows.append(rb0 + idx0[(u, v)]); cols.append(dcol); vals.append(-sq2 * sj)
        gb = gamma_offs[ai]
        for ki, (vi, vp) in enumerate(arrows):
            add_sym(rows, cols, vals, rb0, idx0, arrow_C(vi, vp, 0, delta), gb + ki, 1.0)
        if use_norm_bound:
            nb = norm_offs[ai]
            for v in range(1, n_loc):
                add_sym(rows, cols, vals, rb0, idx0, {(0, 0): -1.0, (v, v): 1.0}, nb + (v - 1), 1.0)
        bb = beta_offs[ai]
        for bi in range(n_box):
            add_sym(rows, cols, vals, rb0, idx0, J0[bi], bb + bi, 1.0)
        for di in range(dim0):
            rows.append(rb0 + idx0[(di, di)]); cols.append(eps_var); vals.append(1.0)
        b_list.extend([0.0] * sdim0); cones.append(clarabel.PSDTriangleConeT(dim0)); r_cur += sdim0

        rb1 = r_cur
        for r, csum in part_sum.items():
            for si in range(n_spine - 1):
                for sj in range(si + 1):
                    pk_loc = idx1[(si, sj)]
                    pk_sp = idx1_sp[(si, sj)]
                    if r < last:
                        rows.append(rb1 + pk_loc); cols.append(H1_off[r] + pk_sp); vals.append(-csum)
                    else:
                        for rr in range(last):
                            rows.append(rb1 + pk_loc); cols.append(H1_off[rr] + pk_sp); vals.append(csum)
            if r < last:
                add_sym(rows, cols, vals, rb1, idx1, part_Q1[r], t1_off + r, 1.0)
            else:
                for rr in range(last):
                    add_sym(rows, cols, vals, rb1, idx1, part_Q1[r], t1_off + rr, -1.0)
            sr = part_s1[r]
            for di in range(n_spine - 1):
                dcol = d1_off[r] + di
                for ji, sj in sr.items():
                    if di == ji:
                        rows.append(rb1 + idx1[(di, di)]); cols.append(dcol); vals.append(-2.0 * sj)
                    else:
                        u, v = (di, ji) if di > ji else (ji, di)
                        rows.append(rb1 + idx1[(u, v)]); cols.append(dcol); vals.append(-sq2 * sj)
        for ki, (vi, vp) in enumerate(arrows):
            add_sym(rows, cols, vals, rb1, idx1, arrow_C(vi, vp, 1, 0.0), gb + ki, 1.0)
        if use_norm_bound:
            nb = norm_offs[ai]
            for v in range(1, n_loc):
                add_sym(rows, cols, vals, rb1, idx1, {(v - 1, v - 1): 1.0}, nb + (v - 1), 1.0)
        for di in range(dim1):
            rows.append(rb1 + idx1[(di, di)]); cols.append(eps_var); vals.append(1.0)
        b_list.extend([0.0] * sdim1); cones.append(clarabel.PSDTriangleConeT(dim1)); r_cur += sdim1

    t0 = time.time()
    A = sparse.csc_matrix((vals, (rows, cols)), shape=(r_cur, n_vars))
    P = sparse.csc_matrix((n_vars, n_vars))
    q = np.zeros(n_vars); q[eps_var] = -1.0
    b_vec = np.array(b_list, dtype=np.float64)
    st = clarabel.DefaultSettings()
    st.verbose = False
    st.max_iter = max_iter
    st.tol_gap_abs = 1e-8
    st.tol_gap_rel = 1e-8
    st.tol_feas = 1e-8
    sol = clarabel.DefaultSolver(P, q, A, b_vec, cones, st).solve()
    dt = time.time() - t0
    eps = float(sol.x[eps_var]) if sol.x is not None else float("nan")
    if verbose:
        print(f"    -> m={m} L={branch_lens} ({a},{b}) rhos={rhos} boxes={boxes} | {sol.status} eps={eps:+.4e} dt={dt:.1f}s (atoms={n_atoms})", flush=True)
    if return_solution:
        params = None
        if sol.x is not None:
            params = {
                "x": sol.x[:n_param_vars].copy(),
                "n_parts": n_parts,
                "n_spine": n_spine,
                "H0_off": H0_off,
                "t0_off": t0_off,
                "d0_off": d0_off,
                "H1_off": H1_off,
                "t1_off": t1_off,
                "d1_off": d1_off,
            }
        return str(sol.status), eps, dt, n_atoms, params
    return str(sol.status), eps, dt, n_atoms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["probe", "h5", "h6", "h7", "h8"], default="probe")
    args = ap.parse_args()
    if args.mode == "probe":
        print("=== PROBE arbitrary-V templates with 2-apex multi-ratio ===")
        # h=5, diam<=8: m=2, L={0:3,1:4,2:3}
        solve_template_mr_sdp(2, {0: 3, 1: 4, 2: 3}, 0, 1, [(1, 2), (1, 1), (2, 1)], boxes=[(1, 0.90, 1.0), (2, 0.70, 1.0)], verbose=True)
        solve_template_mr_sdp(2, {0: 3, 1: 4, 2: 3}, 0, 1, [(1, 2), (1, 1), (2, 1)], boxes=[(1, 0.95, 1.0), (2, 0.85, 1.0)], verbose=True)
        solve_template_mr_sdp(2, {0: 3, 1: 4, 2: 3}, 0, 2, [(1, 2), (1, 1), (2, 1)], boxes=[(1, 0.95, 1.0), (2, 0.85, 1.0)], verbose=True)
        # h=6, diam<=8: m=3, L={0:2,1:3,2:4,3:3}
        solve_template_mr_sdp(3, {0: 2, 1: 3, 2: 4, 3: 3}, 0, 2, [(1, 2), (1, 1), (2, 1)], boxes=[], verbose=True)
        # h=7, diam<=8: m=4, L={0:1,1:2,2:3,3:4,4:3}
        solve_template_mr_sdp(4, {0: 1, 1: 2, 2: 3, 3: 4, 4: 3}, 0, 2, [(1, 2), (1, 1), (2, 1)], boxes=[], verbose=True)
        # h=8, diam<=8: m=5, L={1:1,2:2,3:3,4:4,5:3}
        solve_template_mr_sdp(5, {1: 1, 2: 2, 3: 3, 4: 4, 5: 3}, 0, 2, [(1, 2), (1, 1), (2, 1)], boxes=[], verbose=True)
        solve_template_mr_sdp(5, {1: 1, 2: 2, 3: 3, 4: 4, 5: 3}, 0, 3, [(1, 2), (1, 1), (2, 1)], boxes=[], verbose=True)


if __name__ == "__main__":
    main()

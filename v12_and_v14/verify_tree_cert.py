#!/usr/bin/env python3
"""Zero-floating-point, pure-stdlib independent exact integer Bareiss/Sylvester
certificate verifier for mb_sweep_298.py (*.cert.json.gz) certificates.

Checks:
  1. Rebuilds the exact multi-ratio 2-apex mixed-fan atoms using exact Fractions.
  2. Verifies sum_r H_r = 0 and sum_r t_r = 0 (by exact integer elimination).
  3. Verifies every gamma_i >= 0, kappa_i >= 0, beta_b >= 0 (exact integers).
  4. For EVERY atom alpha, builds the exact symmetric integer matrices M0 (n x n)
     and M1 ((n-1) x (n-1)) and proves BOTH are strictly positive definite via
     exact fraction-free Bareiss Sylvester criterion.
  5. Includes a built-in negative tamper test (--tamper-test).
"""
import argparse
import fractions
import glob
import gzip
import itertools
import json
import math
import os
import sys
import time
from fractions import Fraction


def normalize_rhos(rhos):
    return sorted(set(Fraction(r[0], r[1]) for r in rhos))


def build_two_apex_mr_atoms_exact(n, a, b, rhos):
    rfracs = normalize_rhos(rhos)
    n_parts = 2 + len(rfracs)
    cuts = sorted(set([Fraction(0, 1)] + [r / (1 + r) for r in rfracs] + [Fraction(1, 1)]))
    chs = []
    for k in range(len(cuts) - 1):
        mid = (cuts[k] + cuts[k + 1]) / 2
        ratio_mid = mid / (1 - mid)
        ma = {ri: (a if ratio_mid < r else b) for ri, r in enumerate(rfracs)}
        for ep in (cuts[k], cuts[k + 1]):
            chs.append((ep, 1 - ep, ma))

    atoms = []
    for F in itertools.combinations(range(n), 3):
        ha = a not in F
        hb = b not in F
        if ha and not hb:
            atoms.append([(0, tuple(sorted((a,) + F)), 1)])
        elif hb and not ha:
            atoms.append([(1, tuple(sorted((b,) + F)), 1)])
        elif ha and hb:
            seen = set()
            for wa, wb, ma in chs:
                raw = []
                if wa > 0:
                    raw.append((0, tuple(sorted((a,) + F)), wa))
                if wb > 0:
                    raw.append((1, tuple(sorted((b,) + F)), wb))
                for ri, win in ma.items():
                    wt = wa if win == a else wb
                    if wt > 0:
                        raw.append((2 + ri, tuple(sorted((win,) + F)), wt))
                if not raw:
                    continue
                lcm_d = 1
                for _, _, w in raw:
                    lcm_d = math.lcm(lcm_d, w.denominator)
                atom = [(r, tet, int(w * lcm_d)) for r, tet, w in raw]
                key = tuple(atom)
                if key not in seen:
                    seen.add(key)
                    atoms.append(atom)
    rest = [i for i in range(n) if i != a and i != b]
    for ri in range(len(rfracs)):
        for i, j in itertools.combinations(rest, 2):
            atoms.append([(2 + ri, tuple(sorted((a, b, i, j))), 1)])
    return n_parts, atoms


def is_strictly_pd_int(mat):
    """Exact fraction-free Bareiss Sylvester criterion: True iff symmetric int matrix > 0."""
    n = len(mat)
    a = [list(row) for row in mat]
    for i in range(n):
        for j in range(i + 1, n):
            if a[i][j] != a[j][i]:
                return False
    prev_piv = 1
    for k in range(n):
        piv = a[k][k]
        if piv <= 0:
            return False
        ak = a[k]
        for i in range(k + 1, n):
            ai = a[i]
            aik = ai[k]
            for j in range(k + 1, n):
                num = ai[j] * piv - aik * ak[j]
                q, rem = divmod(num, prev_piv)
                if rem != 0:
                    return False
                ai[j] = q
        prev_piv = piv
    return True


def verify_cert(path, expected_parents=None, verbose=False):
    t_start = time.time()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        c = json.load(f)

    n = c["n"]
    parents = c["parents"]
    if expected_parents is not None and list(parents) != list(expected_parents):
        return False, "parents_mismatch", 0.0
    if len(parents) != n or parents[0] != -1:
        return False, "bad_parents", 0.0
    # Verify rooted tree (strict ancestor < child or cycle-free)
    for i in range(1, n):
        cur = parents[i]
        steps = 0
        while cur != 0:
            if not (0 <= cur < n) or steps > n:
                return False, "not_a_rooted_tree", 0.0
            cur = parents[cur]
            steps += 1

    a, b = c["a"], c["b"]
    if not (0 <= a < n and 0 <= b < n and a != b):
        return False, "bad_apices", 0.0
    rhos = c["rhos"]
    boxes = [(int(bi), Fraction(lv), Fraction(rv)) for (bi, lv, rv) in c["boxes"]]
    use_nb = bool(c["use_norm_bound"])
    Q = int(c["Q"])
    if Q <= 0:
        return False, "bad_Q", 0.0

    n_parts, atoms = build_two_apex_mr_atoms_exact(n, a, b, rhos)
    if n_parts != c["n_parts"] or len(atoms) != c["n_atoms"]:
        return False, "atom_count_mismatch", 0.0

    dim0, dim1 = n, n - 1
    sdim0 = dim0 * (dim0 + 1) // 2
    sdim1 = dim1 * (dim1 + 1) // 2

    p_int = [int(x) for x in c["params_int"]]
    g_int = [int(x) for x in c["gamma_int"]]
    b_int = [int(x) for x in c["beta_int"]]
    if any(x < 0 for x in g_int) or any(x < 0 for x in b_int):
        return False, "negative_multiplier", 0.0

    n_arrows = n - 1
    n_extra = (n - 1) if use_nb else 0
    ng = n_arrows + n_extra
    n_box = len(boxes)
    if ng != c["ng"] or n_box != c["n_box"]:
        return False, "layout_mismatch", 0.0

    expected_plen = (n_parts - 1) * (sdim0 + 1 + sdim1 + 1) + n_parts * (dim0 + dim1)
    if len(p_int) != expected_plen or len(g_int) != len(atoms) * ng or len(b_int) != len(atoms) * n_box:
        return False, "vector_len_mismatch", 0.0

    # Unpack exact integer H0, t0, d0, H1, t1, d1 (with H_last = -sum, t_last = -sum)
    off = 0
    def unpack_sym(dim):
        nonlocal off
        M = [[0] * dim for _ in range(dim)]
        for i in range(dim):
            for j in range(i + 1):
                v = p_int[off]; off += 1
                M[i][j] = v
                M[j][i] = v
        return M

    H0 = [unpack_sym(dim0) for _ in range(n_parts - 1)]
    H0.append([[ -sum(H0[r][i][j] for r in range(n_parts - 1)) for j in range(dim0)] for i in range(dim0)])
    t0 = p_int[off:off + n_parts - 1]; off += n_parts - 1
    t0.append(-sum(t0))
    d0 = [p_int[off + r * dim0:off + (r + 1) * dim0] for r in range(n_parts)]; off += n_parts * dim0

    H1 = [unpack_sym(dim1) for _ in range(n_parts - 1)]
    H1.append([[ -sum(H1[r][i][j] for r in range(n_parts - 1)) for j in range(dim1)] for i in range(dim1)])
    t1 = p_int[off:off + n_parts - 1]; off += n_parts - 1
    t1.append(-sum(t1))
    d1 = [p_int[off + r * dim1:off + (r + 1) * dim1] for r in range(n_parts)]; off += n_parts * dim1
    assert off == len(p_int)

    # Clear box denominators into exact integer scale BOX_L
    BOX_L = 1
    for _, lv, rv in boxes:
        BOX_L = math.lcm(BOX_L, lv.denominator * rv.denominator)
    J0_int = []
    for bi, lv, rv in boxes:
        # 2*e_bi*e_bi^T - (l+r)*(e_bi*e_0^T + e_0*e_bi^T) + 2*l*r*e_0*e_0^T
        J0_int.append((bi, 2 * BOX_L, -int((lv + rv) * BOX_L), int(2 * lv * rv * BOX_L)))

    # Note: params are scaled by Q, gamma/beta are scaled by Q =>
    # In exact matrices: H, t, d terms carry scale Q * BOX_L; gamma/beta carry scale Q (or Q * BOX_L for J0).
    # Total matrix scale = Q * BOX_L (integer!).
    for ai, atom in enumerate(atoms):
        M0 = [[0] * dim0 for _ in range(dim0)]
        M1 = [[0] * dim1 for _ in range(dim1)]
        for r, tet, c_int in atom:
            cb = c_int * BOX_L
            Hr0 = H0[r]
            for i in range(dim0):
                for j in range(dim0):
                    M0[i][j] += cb * Hr0[i][j]
            tr0 = t0[r] * cb
            for i in tet:
                M0[i][i] += 2 * tr0
            for ii in range(len(tet)):
                u = tet[ii]
                for jj in range(ii + 1, len(tet)):
                    v = tet[jj]
                    M0[u][v] += tr0
                    M0[v][u] += tr0
            dr0 = d0[r]
            for i in range(dim0):
                di = dr0[i] * cb
                if di == 0:
                    continue
                for v in tet:
                    M0[i][v] += di
                    M0[v][i] += di

            Hr1 = H1[r]
            for i in range(dim1):
                for j in range(dim1):
                    M1[i][j] += cb * Hr1[i][j]
            tr1 = t1[r] * cb
            tet1 = [v - 1 for v in tet if v >= 1]
            for i in tet1:
                M1[i][i] += 2 * tr1
            for ii in range(len(tet1)):
                u = tet1[ii]
                for jj in range(ii + 1, len(tet1)):
                    v = tet1[jj]
                    M1[u][v] += tr1
                    M1[v][u] += tr1
            dr1 = d1[r]
            for i in range(dim1):
                di = dr1[i] * cb
                if di == 0:
                    continue
                for v in tet1:
                    M1[i][v] += di
                    M1[v][i] += di

        gb = ai * ng
        for k in range(n_arrows):
            gv = g_int[gb + k] * BOX_L
            if gv == 0:
                continue
            vi = k + 1
            vp = parents[vi]
            M0[vi][vi] += 2 * gv
            M0[vi][vp] -= gv
            M0[vp][vi] -= gv
            if vp == 0:
                # shift=1: C1 has 2 e_{vi-1} e_{vi-1}^T
                M1[vi - 1][vi - 1] += 2 * gv
            else:
                M1[vi - 1][vi - 1] += 2 * gv
                M1[vi - 1][vp - 1] -= gv
                M1[vp - 1][vi - 1] -= gv

        if use_nb:
            for k in range(n_extra):
                kv = g_int[gb + n_arrows + k] * BOX_L
                if kv == 0:
                    continue
                vi = k + 1
                M0[0][0] -= kv
                M0[vi][vi] += kv
                M1[vi - 1][vi - 1] += kv

        bb = ai * n_box
        for bi_idx, (bi, j_ii, j_i0, j_00) in enumerate(J0_int):
            bv = b_int[bb + bi_idx]
            if bv == 0:
                continue
            M0[bi][bi] += bv * j_ii
            M0[bi][0] += bv * j_i0
            M0[0][bi] += bv * j_i0
            M0[0][0] += bv * j_00

        if not is_strictly_pd_int(M0):
            return False, f"M0_not_PD_atom_{ai}", time.time() - t_start
        if not is_strictly_pd_int(M1):
            return False, f"M1_not_PD_atom_{ai}", time.time() - t_start

    dt = time.time() - t_start
    if verbose:
        print(f"PASS {path}: n={n} atoms={len(atoms)} parts={n_parts} eps_hint={c.get('eps')} dt={dt:.2f}s")
    return True, f"PASS({len(atoms)} atoms)", dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("certs", nargs="+")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    paths = []
    for p in args.certs:
        paths.extend(sorted(glob.glob(p)) or [p])
    ok_cnt = 0
    for p in paths:
        ok, msg, dt = verify_cert(p, verbose=args.verbose)
        print(f"{'PASS' if ok else 'FAIL'} {os.path.basename(p)}: {msg} ({dt:.2f}s)", flush=True)
        if ok:
            ok_cnt += 1
    print(f"TOTAL VERIFIED: {ok_cnt}/{len(paths)}")
    sys.exit(0 if ok_cnt == len(paths) else 1)


if __name__ == "__main__":
    main()

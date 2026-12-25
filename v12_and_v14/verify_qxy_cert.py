#!/usr/bin/env python3
"""Zero-floating-point, pure-stdlib independent exact integer Bareiss/Sylvester
certificate verifier for mb_qxy_cert.py (kind == 'qxy_2apex_mr') certificates.
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_tree_cert import build_two_apex_mr_atoms_exact, is_strictly_pd_int


def verify_qxy_cert(path, expected_parents=None, verbose=False):
    t_start = time.time()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        c = json.load(f)
    if c.get("kind") != "qxy_2apex_mr":
        return False, "bad_kind", 0.0
    n = c["n"]
    parents = c["parents"]
    if expected_parents is not None and list(parents) != list(expected_parents):
        return False, "parents_mismatch", 0.0
    if len(parents) != n or parents[0] != -1:
        return False, "bad_parents", 0.0
    for i in range(1, n):
        cur = parents[i]; steps = 0
        while cur != 0:
            if not (0 <= cur < n) or steps > n:
                return False, "not_a_rooted_tree", 0.0
            cur = parents[cur]; steps += 1

    a, b, zwa = c["a"], c["b"], c["zero_w_apex"]
    if not (0 <= a < n and 0 <= b < n and a != b and 1 <= zwa < n):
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

    z_map = {i: i for i in range(n)}
    y_map = {i: n + i - 1 for i in range(1, n)}
    w_labels = [i for i in range(1, n) if i != zwa]
    w_map = {i: idx for idx, i in enumerate(w_labels)}
    dim_zy = 2 * n - 1
    dim_w = len(w_labels)
    sdim_zy = dim_zy * (dim_zy + 1) // 2
    sdim_w = dim_w * (dim_w + 1) // 2

    p_int = [int(x) for x in c["params_int"]]
    g_int = [int(x) for x in c["gamma_int"]]
    b_int = [int(x) for x in c["beta_int"]]
    if any(x < 0 for x in g_int) or any(x < 0 for x in b_int):
        return False, "negative_multiplier", 0.0

    n_arrows = n - 1
    n_extra = (n - 1) if use_nb else 0
    ng = n_arrows + n_extra
    n_box = len(boxes)
    exp_plen = (n_parts - 1) * (sdim_zy + 3 + sdim_w + 1) + n_parts * (2 * dim_zy + dim_w)
    if len(p_int) != exp_plen or len(g_int) != len(atoms) * ng or len(b_int) != len(atoms) * n_box:
        return False, "len_mismatch", 0.0

    off = 0
    def unpack_sym(dim):
        nonlocal off
        M = [[0] * dim for _ in range(dim)]
        for i in range(dim):
            for j in range(i + 1):
                v = p_int[off]; off += 1
                M[i][j] = M[j][i] = v
        return M

    Hzy = [unpack_sym(dim_zy) for _ in range(n_parts - 1)]
    Hzy.append([[-sum(Hzy[r][i][j] for r in range(n_parts - 1)) for j in range(dim_zy)] for i in range(dim_zy)])
    t00 = p_int[off:off + n_parts - 1]; off += n_parts - 1; t00.append(-sum(t00))
    t11 = p_int[off:off + n_parts - 1]; off += n_parts - 1; t11.append(-sum(t11))
    t01 = p_int[off:off + n_parts - 1]; off += n_parts - 1; t01.append(-sum(t01))
    dz = [p_int[off + r * dim_zy:off + (r + 1) * dim_zy] for r in range(n_parts)]; off += n_parts * dim_zy
    dy = [p_int[off + r * dim_zy:off + (r + 1) * dim_zy] for r in range(n_parts)]; off += n_parts * dim_zy

    Hw = [unpack_sym(dim_w) for _ in range(n_parts - 1)]
    Hw.append([[-sum(Hw[r][i][j] for r in range(n_parts - 1)) for j in range(dim_w)] for i in range(dim_w)])
    tw = p_int[off:off + n_parts - 1]; off += n_parts - 1; tw.append(-sum(tw))
    dw = [p_int[off + r * dim_w:off + (r + 1) * dim_w] for r in range(n_parts)]; off += n_parts * dim_w
    assert off == len(p_int)

    BOX_L = 1
    for _, lv, rv in boxes:
        BOX_L = math.lcm(BOX_L, lv.denominator * rv.denominator)
    J0_int = [(bi, 2 * BOX_L, -int((lv + rv) * BOX_L), int(2 * lv * rv * BOX_L)) for bi, lv, rv in boxes]

    for ai, atom in enumerate(atoms):
        Mzy = [[0] * dim_zy for _ in range(dim_zy)]
        Mw = [[0] * dim_w for _ in range(dim_w)]
        for r, tet, c_int in atom:
            cb = c_int * BOX_L
            Hr = Hzy[r]
            for i in range(dim_zy):
                row_m = Mzy[i]; row_h = Hr[i]
                for j in range(dim_zy):
                    row_m[j] += cb * row_h[j]
            v00 = t00[r] * cb; v11 = t11[r] * cb; v01 = t01[r] * cb
            # Q_zz
            vz = [z_map[v] for v in tet]
            for i in vz: Mzy[i][i] += 2 * v00
            for ii in range(len(vz)):
                u = vz[ii]
                for jj in range(ii + 1, len(vz)):
                    v = vz[jj]; Mzy[u][v] += v00; Mzy[v][u] += v00
            # Q_yy
            vy = [y_map[v] for v in tet if v in y_map]
            for i in vy: Mzy[i][i] += 2 * v11
            for ii in range(len(vy)):
                u = vy[ii]
                for jj in range(ii + 1, len(vy)):
                    v = vy[jj]; Mzy[u][v] += v11; Mzy[v][u] += v11
            # Q_zy
            for i in tet:
                zi = z_map[i]
                for j in tet:
                    if j not in y_map: continue
                    yj = y_map[j]
                    val = (2 * v01) if i == j else v01
                    Mzy[zi][yj] += val; Mzy[yj][zi] += val
            # L(dz, [s_z; 0]) and L(dy, [0; s_y])
            dzr = dz[r]; dyr = dy[r]
            for i in range(dim_zy):
                di = dzr[i] * cb
                if di:
                    for v in vz:
                        Mzy[i][v] += di; Mzy[v][i] += di
                ei = dyr[i] * cb
                if ei:
                    for v in vy:
                        Mzy[i][v] += ei; Mzy[v][i] += ei

            # B_w block
            Hrw = Hw[r]
            for i in range(dim_w):
                row_m = Mw[i]; row_h = Hrw[i]
                for j in range(dim_w):
                    row_m[j] += cb * row_h[j]
            vw_val = tw[r] * cb
            vw = [w_map[v] for v in tet if v in w_map]
            for i in vw: Mw[i][i] += 2 * vw_val
            for ii in range(len(vw)):
                u = vw[ii]
                for jj in range(ii + 1, len(vw)):
                    v = vw[jj]; Mw[u][v] += vw_val; Mw[v][u] += vw_val
            dwr = dw[r]
            for i in range(dim_w):
                di = dwr[i] * cb
                if di:
                    for v in vw:
                        Mw[i][v] += di; Mw[v][i] += di

        gb = ai * ng
        for k in range(n_arrows):
            gv = g_int[gb + k] * BOX_L
            if gv == 0: continue
            vi = k + 1; vp = parents[vi]
            for mp in (z_map, y_map):
                if vi in mp:
                    Mzy[mp[vi]][mp[vi]] += 2 * gv
                if vi in mp and vp in mp:
                    u, v = mp[vi], mp[vp]
                    Mzy[u][v] -= gv; Mzy[v][u] -= gv
            if vi in w_map:
                Mw[w_map[vi]][w_map[vi]] += 2 * gv
            if vi in w_map and vp in w_map:
                u, v = w_map[vi], w_map[vp]
                Mw[u][v] -= gv; Mw[v][u] -= gv

        if use_nb:
            for k in range(n_extra):
                kv = g_int[gb + n_arrows + k] * BOX_L
                if kv == 0: continue
                vi = k + 1
                Mzy[0][0] -= kv
                Mzy[z_map[vi]][z_map[vi]] += kv
                Mzy[y_map[vi]][y_map[vi]] += kv
                if vi in w_map:
                    Mw[w_map[vi]][w_map[vi]] += kv

        bb = ai * n_box
        for bi_idx, (bi, j_ii, j_i0, j_00) in enumerate(J0_int):
            bv = b_int[bb + bi_idx]
            if bv == 0: continue
            Mzy[bi][bi] += bv * j_ii
            Mzy[bi][0] += bv * j_i0
            Mzy[0][bi] += bv * j_i0
            Mzy[0][0] += bv * j_00

        if not is_strictly_pd_int(Mzy):
            return False, f"Mzy_not_PD_atom_{ai}", time.time() - t_start
        if not is_strictly_pd_int(Mw):
            return False, f"Mw_not_PD_atom_{ai}", time.time() - t_start

    dt = time.time() - t_start
    if verbose:
        print(f"PASS QXY {path}: n={n} atoms={len(atoms)} eps_hint={c.get('eps')} dt={dt:.2f}s")
    return True, f"PASS({len(atoms)} atoms)", dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("certs", nargs="+")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    ok_cnt = 0
    for p in args.certs:
        ok, msg, dt = verify_qxy_cert(p, verbose=args.verbose)
        print(f"{'PASS' if ok else 'FAIL'} {os.path.basename(p)}: {msg} ({dt:.2f}s)", flush=True)
        if ok: ok_cnt += 1
    print(f"TOTAL QXY VERIFIED: {ok_cnt}/{len(args.certs)}")
    sys.exit(0 if ok_cnt == len(args.certs) else 1)


if __name__ == "__main__":
    main()

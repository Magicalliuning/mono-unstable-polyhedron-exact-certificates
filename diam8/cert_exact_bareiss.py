#!/usr/bin/env python3
"""Zero-float exact Bareiss/Sylvester PSD certificate exporter & pure-Python replay verifier.

Supports BOTH:
  - Standard arbitrary-V diam <= 8 templates: h5, h6, h7, h8 (diam_mr_sdp)
  - Peeled v_k-frame templates: h6_v1, h7_v1, h7_v2, h8_v1, h8_v2, h8_v3 (v1frame_mr_sdp / vframe_diam8_ext)

Guarantees:
  - Box bounds parsed from JSON decimal strings as exact Fractions and rounded OUTWARD
    (floor for lower bounds, ceil for upper bounds) at rational scale Q_X.
  - Derived x2-from-x1 bounds and v_k-frame back-vertex x' bounds are computed independently
    using ZERO floating-point arithmetic (exact Fractions + math.isqrt).
  - Clarabel solves directly against the exact outward-rounded rational intervals verified by Bareiss.
  - Strict positive definiteness is checked via exact fraction-free Bareiss Sylvester criterion
    (ZERO floating-point operations inside the verifier kernel!).
  - Empty boxes ("empty": true) are independently re-proved using exact outward rational bounds.

Usage:
  Local self-test:
    python3 cert_exact_bareiss.py --selftest
  remote Linux compute node export + zero-float exact replay benchmark:
    ./venv/bin/python cert_exact_bareiss.py --bench-diam h5 cover_h5_0_09375.json cover_h5_09375_095.json
    ./venv/bin/python cert_exact_bareiss.py --bench-vframe h6_v1 cover_h6_v1frame_0_095.json
    ./venv/bin/python cert_exact_bareiss.py --verify-all
"""
import argparse
import base64
from fractions import Fraction
import json
import math
import os
import struct
import time
import zlib


# Exact v_k-frame rational specs for R0 = 19/20 (= 0.95)
R0_FRAC = Fraction(19, 20)
INV1_FRAC = Fraction(20, 19)
INV2_FRAC = INV1_FRAC ** 2
INV3_FRAC = INV1_FRAC ** 3
INV4_FRAC = INV1_FRAC ** 4
INV6_FRAC = INV1_FRAC ** 6
COS2_FRAC = Fraction(9, 10)  # Exact: 2*(19/20) - 1 = 9/10

# Exact asymmetric peeling constants for R = 7/8 (= 0.875)
I875_1_FRAC = Fraction(8, 7)
I875_2_FRAC = I875_1_FRAC ** 2
I875_4_FRAC = I875_1_FRAC ** 4
COS_2_875_FRAC = Fraction(3, 4)  # Exact: 2*(7/8) - 1 = 3/4

# Each entry: (m, branch_lens, spine_arrows, slot_csq_frac, slot_x_kind)
# slot_x_kind values: (lo_kind, hi_frac) where lo_kind is exact Fraction or string tag.
VFRAME_SPECS = {
    "h6_v1": (
        3, {0: 3, 1: 4, 2: 3, 3: 2},
        [(1, 0), (2, 1), (0, 3)],
        {3: INV2_FRAC},
        {3: (Fraction(1, 1), INV1_FRAC)},
    ),
    "h7_v1": (
        4, {0: 2, 1: 3, 2: 4, 3: 3, 4: 1},
        [(1, 0), (2, 1), (3, 2), (0, 4)],
        {4: INV2_FRAC},
        {4: (Fraction(1, 1), INV1_FRAC)},
    ),
    "h7_v2": (
        4, {0: 3, 1: 4, 2: 3, 3: 2, 4: 1},
        [(1, 0), (2, 1), (0, 3), (3, 4)],
        {3: INV2_FRAC, 4: INV4_FRAC},
        {3: (Fraction(1, 1), INV1_FRAC), 4: (COS2_FRAC, INV2_FRAC)},
    ),
    "h8_v1": (
        5, {0: 1, 1: 2, 2: 3, 3: 4, 4: 3, 5: 0},
        [(1, 0), (2, 1), (3, 2), (4, 3), (0, 5)],
        {5: INV2_FRAC},
        {5: (Fraction(1, 1), INV1_FRAC)},
    ),
    "h8_v2": (
        5, {0: 2, 1: 3, 2: 4, 3: 3, 4: 1, 5: 0},
        [(1, 0), (2, 1), (3, 2), (0, 4), (4, 5)],
        {4: INV2_FRAC, 5: INV4_FRAC},
        {4: (Fraction(1, 1), INV1_FRAC), 5: (COS2_FRAC, INV2_FRAC)},
    ),
    "h8_v3": (
        5, {0: 3, 1: 4, 2: 3, 3: 2, 4: 1, 5: 0},
        [(1, 0), (2, 1), (0, 3), (3, 4), (4, 5)],
        {3: INV2_FRAC, 4: INV4_FRAC, 5: INV6_FRAC},
        {3: (Fraction(1, 1), INV1_FRAC), 4: (COS2_FRAC, INV2_FRAC), 5: ("COS3_LO", INV3_FRAC)},
    ),
    # Asymmetric peeling specs: h=7 uses [7/8, 19/20, 19/20]; h=8 uses [7/8, 7/8, 19/20, 19/20]
    "h7_v1_875": (
        4, {0: 2, 1: 3, 2: 4, 3: 3, 4: 1},
        [(1, 0), (2, 1), (3, 2), (0, 4)],
        {4: I875_2_FRAC},
        {4: (Fraction(1, 1), I875_1_FRAC)},
    ),
    "h7_v2_875": (
        4, {0: 3, 1: 4, 2: 3, 3: 2, 4: 1},
        [(1, 0), (2, 1), (0, 3), (3, 4)],
        {3: INV2_FRAC, 4: (INV1_FRAC * I875_1_FRAC) ** 2},
        {3: (Fraction(1, 1), INV1_FRAC), 4: ("COS_95_875_LO", INV1_FRAC * I875_1_FRAC)},
    ),
    "h8_v1_875": (
        5, {0: 1, 1: 2, 2: 3, 3: 4, 4: 3, 5: 0},
        [(1, 0), (2, 1), (3, 2), (4, 3), (0, 5)],
        {5: I875_2_FRAC},
        {5: (Fraction(1, 1), I875_1_FRAC)},
    ),
    "h8_v2_875": (
        5, {0: 2, 1: 3, 2: 4, 3: 3, 4: 1, 5: 0},
        [(1, 0), (2, 1), (3, 2), (0, 4), (4, 5)],
        {4: I875_2_FRAC, 5: I875_4_FRAC},
        {4: (Fraction(1, 1), I875_1_FRAC), 5: (COS_2_875_FRAC, I875_2_FRAC)},
    ),
    "h8_v3_875": (
        5, {0: 3, 1: 4, 2: 3, 3: 2, 4: 1, 5: 0},
        [(1, 0), (2, 1), (0, 3), (3, 4), (4, 5)],
        {3: INV2_FRAC, 4: (INV1_FRAC * I875_1_FRAC) ** 2, 5: (INV1_FRAC * I875_2_FRAC) ** 2},
        {
            3: (Fraction(1, 1), INV1_FRAC),
            4: ("COS_95_875_LO", INV1_FRAC * I875_1_FRAC),
            5: ("COS_95_2x875_LO", INV1_FRAC * I875_2_FRAC),
        },
    ),
}


def to_frac(x):
    return x if isinstance(x, Fraction) else Fraction(str(x))


def ceil_isqrt(n):
    """Exact ceil(sqrt(n)) for integer n >= 0."""
    assert n >= 0
    r = math.isqrt(n)
    return r if r * r == n else r + 1


def floor_rat_frac(f, Q):
    """Exact floor(f * Q) for Fraction f and positive int Q."""
    return (f.numerator * Q) // f.denominator


def ceil_rat_frac(f, Q):
    """Exact ceil(f * Q) for Fraction f and positive int Q."""
    return -((-f.numerator * Q) // f.denominator)


def cos3_lo_int(Q_X):
    """Exact integer L such that L / Q_X <= cos(3 * acos(sqrt(19/20))) = (4/5)*sqrt(19/20)."""
    # ((4/5)*sqrt(19/20))^2 = (16/25)*(19/20) = 76/125
    return math.isqrt((76 * Q_X * Q_X) // 125)


def exact_xk_min_int(k, Q_X):
    """Exact integer L such that L / Q_X <= -cos(pi/(k+1))^(k+1)."""
    if k <= 1:
        return 0
    if k == 2:
        return floor_rat_frac(Fraction(-1, 8), Q_X)
    if k == 3:
        return floor_rat_frac(Fraction(-1, 4), Q_X)
    if k == 4:
        # cos(pi/5)^5 = (11 + 5*sqrt(5)) / 64; upper bound sqrt(5) by ceil_isqrt(5 * Q_X^2) / Q_X
        s5_hi = ceil_isqrt(5 * Q_X * Q_X)
        # -(11*Q_X + 5*s5_hi) / 64 <= -cos(pi/5)^5 * Q_X
        return (-(11 * Q_X + 5 * s5_hi)) // 64
    if k == 5:
        return floor_rat_frac(Fraction(-27, 64), Q_X)
    return -Q_X


def x2_bounds_from_x1_rat(a_frac, b_frac, Q_X):
    """Exact outward integer bounds (lo_q, hi_q) on x_2 given x_1 in [a_frac, b_frac].

    Returns (lo_q, hi_q) with lo_q/Q_X <= min x_2 and hi_q/Q_X >= max x_2, using zero floats.
    """
    a = max(Fraction(0, 1), to_frac(a_frac))
    b = min(Fraction(1, 1), to_frac(b_frac))
    if a > b:
        return Q_X + 1, -Q_X - 1  # infeasible x1 interval

    def f_floor(x):
        # 0.5 * (x - sqrt(x)) * Q_X = (p * Q_X - sqrt(p * q * Q_X^2)) / (2 * q)
        p, q = x.numerator, x.denominator
        sq_hi = ceil_isqrt(p * q * Q_X * Q_X)
        return (p * Q_X - sq_hi) // (2 * q)

    def g_ceil(x):
        # 0.5 * (x + sqrt(x)) * Q_X = (p * Q_X + sqrt(p * q * Q_X^2)) / (2 * q)
        p, q = x.numerator, x.denominator
        sq_hi = ceil_isqrt(p * q * Q_X * Q_X)
        return -((-(p * Q_X + sq_hi)) // (2 * q))

    quarter = Fraction(1, 4)
    if a >= quarter:
        lo_q = f_floor(a)
    elif b <= quarter:
        lo_q = f_floor(b)
    else:
        lo_q = floor_rat_frac(Fraction(-1, 8), Q_X)
    hi_q = min(Q_X, g_ceil(b))
    return lo_q, hi_q


def cos_95_875_lo_int(Q_X):
    """Exact integer L <= cos(acos(sqrt(19/20)) + acos(sqrt(7/8))) * Q_X."""
    return math.isqrt((133 * Q_X * Q_X) // 160) - ceil_isqrt(-(-(Q_X * Q_X) // 160))


def cos_95_2x875_lo_int(Q_X):
    """Exact integer L <= cos(acos(sqrt(19/20)) + 2*acos(sqrt(7/8))) * Q_X."""
    return math.isqrt((171 * Q_X * Q_X) // 320) - ceil_isqrt(-(-(7 * Q_X * Q_X) // 320))


def resolve_slot_x_bounds_rat(spec_name, Q_X):
    """Return list of (slot, lo_q, hi_q) outward-rounded exact integers for a vframe spec."""
    _, _, _, _, slot_x_kind = VFRAME_SPECS[spec_name]
    out = []
    for slot in sorted(slot_x_kind.keys()):
        lo_k, hi_f = slot_x_kind[slot]
        if lo_k == "COS3_LO":
            lo_q = cos3_lo_int(Q_X)
        elif lo_k == "COS_95_875_LO":
            lo_q = cos_95_875_lo_int(Q_X)
        elif lo_k == "COS_95_2x875_LO":
            lo_q = cos_95_2x875_lo_int(Q_X)
        else:
            lo_q = floor_rat_frac(lo_k, Q_X)
        hi_q = ceil_rat_frac(hi_f, Q_X)
        out.append((int(slot), lo_q, hi_q))
    return out


def derive_effective_boxes_rat(raw_boxes, Q_X, spec_name=None):
    """Parse raw JSON boxes outward at Q_X, tighten x2 via exact x2_bounds_from_x1_rat,
    and append exact outward vframe slot bounds if spec_name is given.
    Returns (eff_boxes_rat, is_empty, reason).
    """
    raw_rat = [(int(k), floor_rat_frac(to_frac(lv), Q_X), ceil_rat_frac(to_frac(rv), Q_X)) for (k, lv, rv) in raw_boxes]
    for k, lv_q, rv_q in raw_rat:
        if lv_q > rv_q:
            return raw_rat, True, f"inverted box x{k}"
        if rv_q < exact_xk_min_int(k, Q_X):
            return raw_rat, True, f"x{k} < exact min"

    bmap = {k: (lv_q, rv_q) for k, lv_q, rv_q in raw_rat}
    eff = list(raw_rat)
    if 1 in bmap and 2 in bmap:
        d_lo, d_hi = x2_bounds_from_x1_rat(Fraction(bmap[1][0], Q_X), Fraction(bmap[1][1], Q_X), Q_X)
        if bmap[2][1] < d_lo or bmap[2][0] > d_hi:
            return raw_rat, True, f"x2 outside [{d_lo}/{Q_X},{d_hi}/{Q_X}]"
        idx2 = [i for i, (k, _, _) in enumerate(eff) if k == 2][0]
        k2, lo2, hi2 = eff[idx2]
        eff[idx2] = (k2, max(lo2, d_lo), min(hi2, d_hi))
    if spec_name is not None:
        eff.extend(resolve_slot_x_bounds_rat(spec_name, Q_X))
    return eff, False, ""


def is_strictly_pd_int(mat):
    """Exact fraction-free Bareiss Sylvester criterion (zero floats)."""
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
        for i in range(k + 1, n):
            aik = a[i][k]
            for j in range(k + 1, n):
                num = a[i][j] * piv - aik * a[k][j]
                q, rem = divmod(num, prev_piv)
                if rem != 0:
                    return False
                a[i][j] = q
        prev_piv = piv
    return True


def is_psd_via_exact_bareiss_diag_shift(mat, eps_num=0):
    if eps_num == 0:
        return is_strictly_pd_int(mat)
    m = [list(row) for row in mat]
    for i in range(len(m)):
        m[i][i] -= eps_num
    return is_strictly_pd_int(m)


def pack_cert_bundle(records):
    """Compactly pack list of dicts {p: int[], u_nz: [(idx, val), ...]} with zlib+b64."""
    chunks = []
    for rec in records:
        p = rec["p"]
        unz = rec["u_nz"]
        chunks.append(struct.pack("<II", len(p), len(unz)))
        chunks.append(struct.pack(f"<{len(p)}q", *p))
        for idx, val in unz:
            chunks.append(struct.pack("<Iq", idx, val))
    raw = b"".join(chunks)
    comp = zlib.compress(raw, level=9)
    return comp, len(raw), base64.b64encode(comp).decode("ascii")


def unpack_cert_bundle(comp_bytes):
    raw = zlib.decompress(comp_bytes)
    pos = 0
    out = []
    while pos < len(raw):
        np_, nu = struct.unpack_from("<II", raw, pos)
        pos += 8
        p = list(struct.unpack_from(f"<{np_}q", raw, pos))
        pos += 8 * np_
        unz = []
        for _ in range(nu):
            idx, val = struct.unpack_from("<Iq", raw, pos)
            pos += 12
            unz.append((idx, val))
        out.append({"p": p, "u_nz": unz})
    return out


def sym_idx(k):
    mp = {}
    c = 0
    for i in range(k):
        for j in range(i + 1):
            mp[(i, j)] = c
            mp[(j, i)] = c
            c += 1
    return mp


def tet_Q_int(tet, shift=0):
    vs = [v - shift for v in tet if v >= shift]
    d = {}
    for i in vs:
        d[(i, i)] = d.get((i, i), 0) + 2
    for ii in range(len(vs)):
        for jj in range(ii + 1, len(vs)):
            u, v = (vs[ii], vs[jj]) if vs[ii] >= vs[jj] else (vs[jj], vs[ii])
            d[(u, v)] = d.get((u, v), 0) + 1
    return d


def arrow_C_int(i, p_idx, shift=0):
    d = {}
    ii, pp = i - shift, p_idx - shift
    if ii >= 0:
        d[(ii, ii)] = d.get((ii, ii), 0) + 2
    if ii >= 0 and pp >= 0:
        u, v = (ii, pp) if ii >= pp else (pp, ii)
        d[(u, v)] = d.get((u, v), 0) - (2 if u == v else 1)
    return d


def verify_atom_exact_int(
    n_spine, n_loc, arrows, loc_items, n_parts,
    H0_off, t0_off, d0_off, H1_off, t1_off, d1_off,
    p_int, u_arr, boxes_rat, Q_P, Q_X, Q_U,
    vert_csq_frac=None,
):
    """EXACT integer construction & Bareiss check of (M0, M1) for one atom.

    Every entry of M0_int / M1_int represents the exact rational number M_{ij} * DEN, where:
      - DEN = D_C * D_L * Q_P * Q_X * Q_X * Q_U   (exact integer!)
      - D_C = lcm of fractional atom weight denominators
      - D_L = lcm of per-vertex squared-norm bound denominators (1 for standard templates,
              e.g. 19^6 for h8_v3)
      - p_int stores actual symmetric entries h_{ij} = p_int[...] / Q_P (NO sqrt(2) factor).
      - boxes_rat stores exact outward integers (k, lv_q, rv_q) representing [lv_q/Q_X, rv_q/Q_X].
      - u_arr stores nonnegative integers representing multipliers u_k / Q_U >= 0.
    """
    dim0, dim1 = n_loc, n_loc - 1
    idx0_sp = sym_idx(n_spine)
    idx1_sp = sym_idx(n_spine - 1)
    last = n_parts - 1
    vert_csq_frac = vert_csq_frac or {}

    D_C = 1
    for _, _, cc in loc_items:
        D_C = math.lcm(D_C, cc.denominator)
    D_L = 1
    for v in range(1, n_loc):
        lim = vert_csq_frac.get(v, Fraction(1, 1))
        D_L = math.lcm(D_L, lim.denominator)

    SC_P = D_L * Q_X * Q_X * Q_U
    SC_U = D_C * D_L * Q_P
    SC_NL = D_C * Q_P * Q_X * Q_X

    M0 = [[0] * dim0 for _ in range(dim0)]
    M1 = [[0] * dim1 for _ in range(dim1)]

    part_sum = {}
    part_Q0, part_Q1 = {}, {}
    part_s0, part_s1 = {}, {}
    for r, tet, cc in loc_items:
        ci = int(cc * D_C)
        part_sum[r] = part_sum.get(r, 0) + ci
        q0 = part_Q0.setdefault(r, {})
        for k, v in tet_Q_int(tet, 0).items():
            q0[k] = q0.get(k, 0) + ci * v
        q1 = part_Q1.setdefault(r, {})
        for k, v in tet_Q_int(tet, 1).items():
            q1[k] = q1.get(k, 0) + ci * v
        s0 = part_s0.setdefault(r, {})
        s1 = part_s1.setdefault(r, {})
        for v in tet:
            s0[v] = s0.get(v, 0) + ci
            if v >= 1:
                s1[v - 1] = s1.get(v - 1, 0) + ci

    for r, csum in part_sum.items():
        for si in range(n_spine):
            for sj in range(si + 1):
                pk = idx0_sp[(si, sj)]
                hp = p_int[H0_off[r] + pk] if r < last else -sum(p_int[H0_off[rr] + pk] for rr in range(last))
                val = csum * hp * SC_P
                M0[si][sj] += val
                if si != sj:
                    M0[sj][si] += val
        tp = p_int[t0_off + r] if r < last else -sum(p_int[t0_off + rr] for rr in range(last))
        for (i, j), v in part_Q0[r].items():
            val = tp * v * SC_P
            M0[i][j] += val
            if i != j:
                M0[j][i] += val
        for di in range(n_spine):
            dp = p_int[d0_off[r] + di]
            for ji, sj in part_s0[r].items():
                if di == ji:
                    M0[di][di] += 2 * sj * dp * SC_P
                else:
                    val = sj * dp * SC_P
                    M0[di][ji] += val
                    M0[ji][di] += val
        for si in range(n_spine - 1):
            for sj in range(si + 1):
                pk = idx1_sp[(si, sj)]
                hp = p_int[H1_off[r] + pk] if r < last else -sum(p_int[H1_off[rr] + pk] for rr in range(last))
                val = csum * hp * SC_P
                M1[si][sj] += val
                if si != sj:
                    M1[sj][si] += val
        tp1 = p_int[t1_off + r] if r < last else -sum(p_int[t1_off + rr] for rr in range(last))
        for (i, j), v in part_Q1[r].items():
            val = tp1 * v * SC_P
            M1[i][j] += val
            if i != j:
                M1[j][i] += val
        for di in range(n_spine - 1):
            dp = p_int[d1_off[r] + di]
            for ji, sj in part_s1[r].items():
                if di == ji:
                    M1[di][di] += 2 * sj * dp * SC_P
                else:
                    val = sj * dp * SC_P
                    M1[di][ji] += val
                    M1[ji][di] += val

    ui = 0
    for vi, vp in arrows:
        g = u_arr[ui]; ui += 1
        if g < 0:
            return False, "neg_gamma"
        if g > 0:
            sc = g * SC_U * Q_X * Q_X
            for (i, j), v in arrow_C_int(vi, vp, 0).items():
                M0[i][j] += sc * v
                if i != j:
                    M0[j][i] += sc * v
            for (i, j), v in arrow_C_int(vi, vp, 1).items():
                M1[i][j] += sc * v
                if i != j:
                    M1[j][i] += sc * v
    for v in range(1, n_loc):
        nv = u_arr[ui]; ui += 1
        if nv < 0:
            return False, "neg_norm"
        if nv > 0:
            lim = vert_csq_frac.get(v, Fraction(1, 1))
            lim_scaled = lim.numerator * (D_L // lim.denominator)
            M0[0][0] -= nv * SC_NL * lim_scaled
            sc_v = nv * SC_U * Q_X * Q_X
            M0[v][v] += sc_v
            M1[v - 1][v - 1] += sc_v
    for k, lv_q, rv_q in boxes_rat:
        bv = u_arr[ui]; ui += 1
        if bv < 0:
            return False, "neg_beta"
        if bv > 0:
            sc = bv * D_C * D_L * Q_P
            M0[k][k] += 2 * sc * Q_X * Q_X
            off_val = -sc * (lv_q + rv_q) * Q_X
            M0[k][0] += off_val
            M0[0][k] += off_val
            M0[0][0] += 2 * sc * lv_q * rv_q

    if not is_strictly_pd_int(M0):
        return False, "M0_not_pd"
    if not is_strictly_pd_int(M1):
        return False, "M1_not_pd"
    return True, "ok"


def solve_generic_with_full_x(
    dm, m, branch_lens, spine_arrows, slot_csq_frac, a, b, rhos, boxes_rat, Q_X,
    use_norm_bound=True, eps_cap=0.5, max_iter=150,
):
    """Exact unified solver mirroring diam_mr_sdp / v1frame_mr_sdp / vframe_diam8_ext.
    Solves directly against the exact outward-rounded rational intervals `boxes_rat`
    and returns full primal vector sol.x + offset metadata.
    """
    import clarabel
    import numpy as np
    from scipy import sparse

    n_parts, atoms = dm.build_template_mr_atoms(m, branch_lens, a, b, rhos)
    n_spine = m + 1
    boxes_f = [(k, lv_q / Q_X, rv_q / Q_X) for (k, lv_q, rv_q) in boxes_rat]

    sdim0_sp = n_spine * (n_spine + 1) // 2
    sdim1_sp = (n_spine - 1) * n_spine // 2
    idx0_sp, _ = dm.sym_pack_idx(n_spine)
    idx1_sp, _ = dm.sym_pack_idx(n_spine - 1)
    off = 0
    H0_off = [off + k * sdim0_sp for k in range(n_parts - 1)]; off += (n_parts - 1) * sdim0_sp
    t0_off = off; off += (n_parts - 1)
    d0_off = [off + k * n_spine for k in range(n_parts)]; off += n_parts * n_spine
    H1_off = [off + k * sdim1_sp for k in range(n_parts - 1)]; off += (n_parts - 1) * sdim1_sp
    t1_off = off; off += (n_parts - 1)
    d1_off = [off + k * (n_spine - 1) for k in range(n_parts)]; off += n_parts * (n_spine - 1)
    n_param_vars = off

    atom_specs = []
    for kind, slots, items in atoms:
        n_loc = n_spine
        arrows = list(spine_arrows)
        vert_csq = dict(slot_csq_frac)
        slot_loc = []
        for s in slots:
            if s[0] == "S":
                slot_loc.append(s[1])
            else:
                j = s[1]; prev = j
                csq = slot_csq_frac.get(j, Fraction(1, 1))
                for _ in range(branch_lens[j]):
                    v = n_loc; n_loc += 1
                    arrows.append((v, prev))
                    if csq > 1:
                        vert_csq[v] = csq
                    prev = v
                slot_loc.append(prev)
        loc_items = []
        if kind == "tri":
            for pid, (ap, i0, i1, i2), cc in items:
                loc_items.append((pid, (ap[1], slot_loc[i0], slot_loc[i1], slot_loc[i2]), float(cc)))
        else:
            for pid, (pa, pb, i0, i1), cc in items:
                loc_items.append((pid, (pa[1], pb[1], slot_loc[2], slot_loc[3]), float(cc)))
        atom_specs.append((n_loc, arrows, vert_csq, loc_items))

    gamma_offs, norm_offs, beta_offs = [], [], []
    n_box = len(boxes_f)
    for n_loc, arrows, _, _ in atom_specs:
        gamma_offs.append(off); off += len(arrows)
        norm_offs.append(off if use_norm_bound else -1)
        if use_norm_bound:
            off += (n_loc - 1)
        beta_offs.append(off); off += n_box
    eps_var = off; off += 1
    n_vars = off
    nn_count = eps_var - n_param_vars
    sq2 = math.sqrt(2.0)

    def add_sym(rows, cols, vals, rbase, idx_map, md, vcol, coeff):
        for (i, j), v in md.items():
            if i < j:
                continue
            rows.append(rbase + idx_map[(i, j)]); cols.append(vcol)
            vals.append(-coeff * v * (1.0 if i == j else sq2))

    def tet_Q(tet, shift=0):
        vs = [v - shift for v in tet if v >= shift]
        d = {}
        for i in vs:
            d[(i, i)] = d.get((i, i), 0.0) + 2.0
        for ii in range(len(vs)):
            for jj in range(ii + 1, len(vs)):
                u, v = (vs[ii], vs[jj]) if vs[ii] >= vs[jj] else (vs[jj], vs[ii])
                d[(u, v)] = d.get((u, v), 0.0) + 1.0
        return d

    def arrow_C(i, p, shift=0):
        d = {}; ii, pp = i - shift, p - shift
        if ii >= 0:
            d[(ii, ii)] = d.get((ii, ii), 0.0) + 2.0
        if ii >= 0 and pp >= 0:
            u, v = (ii, pp) if ii >= pp else (pp, ii)
            d[(u, v)] = d.get((u, v), 0.0) - (2.0 if u == v else 1.0)
        return d

    J0 = [{(k, k): 2.0, (k, 0): -(lv + rv), (0, 0): 2.0 * lv * rv} for (k, lv, rv) in boxes_f]
    rows, cols, vals, b_list, cones = [], [], [], [], []
    r_cur = 0
    for k in range(nn_count):
        rows.append(r_cur + k); cols.append(n_param_vars + k); vals.append(-1.0); b_list.append(0.0)
    cones.append(clarabel.NonnegativeConeT(nn_count)); r_cur += nn_count
    for k in range(n_param_vars):
        rows.append(r_cur); cols.append(k); vals.append(1.0); b_list.append(1.0); r_cur += 1
        rows.append(r_cur); cols.append(k); vals.append(-1.0); b_list.append(1.0); r_cur += 1
    rows.append(r_cur); cols.append(eps_var); vals.append(1.0); b_list.append(eps_cap); r_cur += 1
    cones.append(clarabel.NonnegativeConeT(2 * n_param_vars + 1))

    last = n_parts - 1
    for ai, (n_loc, arrows, vert_csq, loc_items) in enumerate(atom_specs):
        dim0, dim1 = n_loc, n_loc - 1
        idx0, sdim0 = dm.sym_pack_idx(dim0)
        idx1, sdim1 = dm.sym_pack_idx(dim1)
        part_sum, part_Q0, part_Q1, part_s0, part_s1 = {}, {}, {}, {}, {}
        for r, tet, cc in loc_items:
            part_sum[r] = part_sum.get(r, 0.0) + cc
            q0 = part_Q0.setdefault(r, {})
            for k, v in tet_Q(tet, 0).items():
                q0[k] = q0.get(k, 0.0) + cc * v
            q1 = part_Q1.setdefault(r, {})
            for k, v in tet_Q(tet, 1).items():
                q1[k] = q1.get(k, 0.0) + cc * v
            s0 = part_s0.setdefault(r, {}); s1 = part_s1.setdefault(r, {})
            for v in tet:
                s0[v] = s0.get(v, 0.0) + cc
                if v >= 1:
                    s1[v - 1] = s1.get(v - 1, 0.0) + cc

        rb0 = r_cur
        for r, csum in part_sum.items():
            for si in range(n_spine):
                for sj in range(si + 1):
                    pk_l, pk_s = idx0[(si, sj)], idx0_sp[(si, sj)]
                    if r < last:
                        rows.append(rb0 + pk_l); cols.append(H0_off[r] + pk_s); vals.append(-csum)
                    else:
                        for rr in range(last):
                            rows.append(rb0 + pk_l); cols.append(H0_off[rr] + pk_s); vals.append(csum)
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
            add_sym(rows, cols, vals, rb0, idx0, arrow_C(vi, vp, 0), gb + ki, 1.0)
        if use_norm_bound:
            nb = norm_offs[ai]
            for v in range(1, n_loc):
                lim_f = float(vert_csq.get(v, Fraction(1, 1)))
                add_sym(rows, cols, vals, rb0, idx0, {(0, 0): -lim_f, (v, v): 1.0}, nb + (v - 1), 1.0)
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
                    pk_l, pk_s = idx1[(si, sj)], idx1_sp[(si, sj)]
                    if r < last:
                        rows.append(rb1 + pk_l); cols.append(H1_off[r] + pk_s); vals.append(-csum)
                    else:
                        for rr in range(last):
                            rows.append(rb1 + pk_l); cols.append(H1_off[rr] + pk_s); vals.append(csum)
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
            add_sym(rows, cols, vals, rb1, idx1, arrow_C(vi, vp, 1), gb + ki, 1.0)
        if use_norm_bound:
            nb = norm_offs[ai]
            for v in range(1, n_loc):
                add_sym(rows, cols, vals, rb1, idx1, {(v - 1, v - 1): 1.0}, nb + (v - 1), 1.0)
        for di in range(dim1):
            rows.append(rb1 + idx1[(di, di)]); cols.append(eps_var); vals.append(1.0)
        b_list.extend([0.0] * sdim1); cones.append(clarabel.PSDTriangleConeT(dim1)); r_cur += sdim1

    t0 = time.time()
    st = clarabel.DefaultSettings()
    st.verbose = False; st.max_iter = max_iter
    st.tol_gap_abs = 1e-8; st.tol_gap_rel = 1e-8; st.tol_feas = 1e-8
    sol = clarabel.DefaultSolver(
        sparse.csc_matrix((n_vars, n_vars)),
        np.r_[np.zeros(eps_var), [-1.0]],
        sparse.csc_matrix((vals, (rows, cols)), shape=(r_cur, n_vars)),
        np.array(b_list, dtype=np.float64),
        cones, st,
    ).solve()
    dt = time.time() - t0
    eps = float(sol.x[eps_var]) if sol.x is not None else float("nan")
    offs = {
        "n_param_vars": n_param_vars, "eps_var": eps_var,
        "H0_off": H0_off, "t0_off": t0_off, "d0_off": d0_off,
        "H1_off": H1_off, "t1_off": t1_off, "d1_off": d1_off,
    }
    return str(sol.status), eps, dt, len(atoms), (list(sol.x) if sol.x is not None else None), offs


def run_bench(label, m, L, spine_arrows, slot_csq_frac, spec_name, json_paths, Q_P=10**7, Q_X=10**6, Q_U=10**7, out_bundle=None):
    import diam_mr_sdp as dm

    n_spine = m + 1
    certs = []
    for path in json_paths:
        certs.extend(json.load(open(path))["certified"])
    print(f"=== EXACT BAREISS BENCH {label} ({len(certs)} boxes, Q_P={Q_P}, Q_X={Q_X}, Q_U={Q_U}) ===", flush=True)

    recs = []
    meta = []
    empty_ok = 0
    t_ext = time.time()
    sq2 = math.sqrt(2.0)
    idx0_sp = sym_idx(n_spine)
    idx1_sp = sym_idx(n_spine - 1)

    for bi, c in enumerate(certs):
        eff_boxes_rat, is_emp, emp_reason = derive_effective_boxes_rat(c["boxes"], Q_X, spec_name=spec_name)
        if c.get("empty"):
            assert is_emp, f"Box {bi} claimed empty but exact check says non-empty: {c['boxes']}"
            empty_ok += 1
            continue
        if is_emp:
            empty_ok += 1
            continue
        a, b = c["a"], c["b"]
        rhos = [tuple(r) for r in c["rhos"]]
        st, eps, dt, n_atoms, full_x, offs = solve_generic_with_full_x(
            dm, m, L, spine_arrows, slot_csq_frac, a, b, rhos, eff_boxes_rat, Q_X
        )
        assert full_x is not None and eps > 0, f"Box {bi} failed on exact outward box: {st} eps={eps}"
        n_pv = offs["n_param_vars"]
        n_parts = len(offs["d0_off"])
        p_flt = list(full_x[:n_pv])
        for r in range(n_parts - 1):
            for si in range(n_spine):
                for sj in range(si):
                    p_flt[offs["H0_off"][r] + idx0_sp[(si, sj)]] /= sq2
            for si in range(n_spine - 1):
                for sj in range(si):
                    p_flt[offs["H1_off"][r] + idx1_sp[(si, sj)]] /= sq2
        p_int = [int(round(v * Q_P)) for v in p_flt]
        u_int = [max(0, int(round(v * Q_U))) for v in full_x[n_pv:offs["eps_var"]]]
        u_nz = [(i, v) for i, v in enumerate(u_int) if v > 0]
        recs.append({"p": p_int, "u_nz": u_nz})
        meta.append((a, b, rhos, eff_boxes_rat, eps, n_parts, offs))
    print(f"  Extracted {len(recs)} full solutions (+{empty_ok} exact-empty) in {time.time() - t_ext:.1f}s", flush=True)

    comp, raw_len, b64 = pack_cert_bundle(recs)
    if out_bundle:
        with open(out_bundle, "wb") as f:
            f.write(comp)
    tot_nz = sum(len(r["u_nz"]) for r in recs)
    tot_u = sum(o["eps_var"] - o["n_param_vars"] for *_, o in meta)
    print(
        f"  Size: raw={raw_len}B zlib={len(comp)}B b64={len(b64)}B "
        f"({len(comp)/max(1,len(recs)):.1f} B/box) | nnz_u={tot_nz}/{tot_u} ({100.0*tot_nz/max(1,tot_u):.1f}%)",
        flush=True,
    )

    unp = unpack_cert_bundle(comp)
    tot_atoms = 0
    passed_atoms = 0
    fail_reasons = {}
    t_rep = time.time()
    for bi, (rec, mt) in enumerate(zip(unp, meta)):
        a, b, rhos, eff_boxes_rat, eps, n_parts, offs = mt
        n_u = offs["eps_var"] - offs["n_param_vars"]
        u_full = [0] * n_u
        for idx, val in rec["u_nz"]:
            u_full[idx] = val
        _, atoms = dm.build_template_mr_atoms(m, L, a, b, rhos)
        upos = 0
        box_fail = 0
        for kind, slots, items in atoms:
            tot_atoms += 1
            n_loc = n_spine
            arrows = list(spine_arrows)
            vert_csq = dict(slot_csq_frac)
            slot_loc = []
            for s in slots:
                if s[0] == "S":
                    slot_loc.append(s[1])
                else:
                    j = s[1]; prev = j
                    csq = slot_csq_frac.get(j, Fraction(1, 1))
                    for _ in range(L[j]):
                        v = n_loc; n_loc += 1
                        arrows.append((v, prev))
                        if csq > 1:
                            vert_csq[v] = csq
                        prev = v
                    slot_loc.append(prev)
            loc_items = []
            if kind == "tri":
                for pid, (ap, i0, i1, i2), cc in items:
                    loc_items.append((pid, (ap[1], slot_loc[i0], slot_loc[i1], slot_loc[i2]), cc))
            else:
                for pid, (pa, pb, i0, i1), cc in items:
                    loc_items.append((pid, (pa[1], pb[1], slot_loc[2], slot_loc[3]), cc))
            atom_u_len = len(arrows) + (n_loc - 1) + len(eff_boxes_rat)
            ok, reason = verify_atom_exact_int(
                n_spine, n_loc, arrows, loc_items, n_parts,
                offs["H0_off"], offs["t0_off"], offs["d0_off"],
                offs["H1_off"], offs["t1_off"], offs["d1_off"],
                rec["p"], u_full[upos:upos + atom_u_len], eff_boxes_rat, Q_P, Q_X, Q_U,
                vert_csq_frac=vert_csq,
            )
            upos += atom_u_len
            if ok:
                passed_atoms += 1
            else:
                box_fail += 1
                fail_reasons[reason] = fail_reasons.get(reason, 0) + 1
        assert upos == n_u
        print(f"  Box {bi:3d}: atoms={len(atoms):3d} eps={eps:+.3e} fail={box_fail}", flush=True)
    dt_rep = time.time() - t_rep
    print(
        f"ZERO-FLOAT EXACT BAREISS REPLAY [{label}]: {passed_atoms}/{tot_atoms} atoms PASS "
        f"| empty_ok={empty_ok} | dt={dt_rep:.2f}s ({dt_rep/max(1,len(unp)):.3f}s/box) | fails={fail_reasons}",
        flush=True,
    )
    return passed_atoms == tot_atoms, len(comp), dt_rep, passed_atoms, tot_atoms


def bench_diam(tmpl, json_paths, Q_P=10**7, Q_X=10**6, Q_U=10**7, out_bundle=None):
    import diam_cover as dc
    m, L, _, _ = dc.TEMPLATES[tmpl]
    spine_arrows = [(k, k - 1) for k in range(1, m + 1)]
    return run_bench(tmpl, m, L, spine_arrows, {}, None, json_paths, Q_P, Q_X, Q_U, out_bundle)


def bench_vframe(spec_name, json_paths, Q_P=10**7, Q_X=10**6, Q_U=10**7, out_bundle=None):
    m, L, spine_arrows, slot_csq_frac, _ = VFRAME_SPECS[spec_name]
    return run_bench(spec_name, m, L, spine_arrows, slot_csq_frac, spec_name, json_paths, Q_P, Q_X, Q_U, out_bundle)


def verify_all_present():
    groups = [
        ("diam", "h5", ["cover_h5_0_09375.json", "cover_h5_09375_095.json"]),
        ("diam", "h6", ["cover_h6_0_0875.json", "cover_h6_0875_095.json"]),
        ("vframe", "h6_v1", ["cover_h6_v1frame_0_095.json"]),
        ("diam", "h7", ["cover_h7_0_0875.json"]),
        ("vframe", "h7_v1_875", ["cover_h7_v1_875.json"]),
        ("vframe", "h7_v2_875", ["cover_h7_v2_875.json"]),
        ("diam", "h8", ["cover_h8_0_0875_final.json"]),
        ("vframe", "h8_v1_875", ["cover_h8_v1_875.json"]),
        ("vframe", "h8_v2_875", ["cover_h8_v2_875.json"]),
        ("vframe", "h8_v3_875", ["cover_h8_v3_875.json"]),
    ]
    tot_bytes = 0
    tot_dt = 0.0
    all_ok = True
    for kind, name, files in groups:
        if not all(os.path.exists(p) for p in files):
            print(f"[SKIP] {name}: missing one of {files}", flush=True)
            continue
        fn = bench_diam if kind == "diam" else bench_vframe
        ok, nb, dt, pa, ta = fn(name, files)
        tot_bytes += nb
        tot_dt += dt
        all_ok = all_ok and ok
    print(f"=== VERIFY-ALL DONE: all_ok={all_ok} total_zlib={tot_bytes}B total_replay_dt={tot_dt:.2f}s ===", flush=True)
    if not all_ok:
        raise SystemExit(1)


def selftest():
    # 1. Exact Bareiss PD positive + negative + asymmetric tests
    assert is_strictly_pd_int([[3, -1, 0], [-1, 3, -1], [0, -1, 3]]) is True
    assert is_strictly_pd_int([[1, 1], [1, 1]]) is False
    assert is_strictly_pd_int([[2, -1], [0, 2]]) is False
    assert is_strictly_pd_int([[0, 0], [0, 1]]) is False
    assert is_strictly_pd_int([[2, -1], [-1, 2]]) is True
    assert is_psd_via_exact_bareiss_diag_shift([[2, -1], [-1, 2]], eps_num=1) is False

    # 2. Bundle pack/unpack + bit-flip corruption detection
    recs = [{"p": [12345, -67890, 0, 100000], "u_nz": [(0, 500), (7, 123456)]}]
    comp, raw_len, b64 = pack_cert_bundle(recs)
    unp = unpack_cert_bundle(comp)
    assert unp == recs
    bad_comp = comp[:-1] + bytes([comp[-1] ^ 0xFF])
    detected = False
    try:
        u2 = unpack_cert_bundle(bad_comp)
        detected = (u2 != recs)
    except Exception:
        detected = True
    assert detected, "Tampered payload not detected!"

    # 3. Exact outward rational x2_bounds_from_x1_rat + exact_xk_min_int + COS3_LO checks
    Q_X = 10 ** 6
    for x1_val in [0.0, 0.1, 0.25, 0.5, 0.875, 0.95, 1.0]:
        f_exact = 0.5 * (x1_val - math.sqrt(x1_val))
        g_exact = 0.5 * (x1_val + math.sqrt(x1_val))
        lo_q, hi_q = x2_bounds_from_x1_rat(Fraction(str(x1_val)), Fraction(str(x1_val)), Q_X)
        assert lo_q / Q_X <= f_exact + 1e-15 and hi_q / Q_X >= g_exact - 1e-15
    # Interval straddling 1/4 must include exact -1/8
    lo_q, hi_q = x2_bounds_from_x1_rat(Fraction(0, 1), Fraction(1, 2), Q_X)
    assert lo_q / Q_X <= -0.125 and hi_q / Q_X >= 0.5 * (0.5 + math.sqrt(0.5)) - 1e-15
    # Exact empty box proof check
    _, emp, _ = derive_effective_boxes_rat([(1, 0.8, 0.9), (2, -0.1251, -0.06)], Q_X)
    assert emp is True
    _, emp2, _ = derive_effective_boxes_rat([(4, -0.5, -0.35)], Q_X)
    assert emp2 is True
    _, emp3, _ = derive_effective_boxes_rat([(1, 0.0, 0.95), (2, -0.1251, 1.0)], Q_X, spec_name="h8_v3")
    assert emp3 is False
    # Check exact COS3_LO and asymmetric cosine lower bounds against math.cos
    cos3_f = math.cos(3.0 * math.acos(math.sqrt(0.95)))
    c3_q = cos3_lo_int(Q_X)
    assert c3_q / Q_X <= cos3_f and (c3_q + 2) / Q_X >= cos3_f
    a95_f = math.acos(math.sqrt(0.95))
    a875_f = math.acos(math.sqrt(0.875))
    c95875_f = math.cos(a95_f + a875_f)
    q95875 = cos_95_875_lo_int(Q_X)
    assert q95875 / Q_X <= c95875_f and (q95875 + 2) / Q_X >= c95875_f
    c952875_f = math.cos(a95_f + 2.0 * a875_f)
    q952875 = cos_95_2x875_lo_int(Q_X)
    assert q952875 / Q_X <= c952875_f and (q952875 + 2) / Q_X >= c952875_f
    _, emp4, _ = derive_effective_boxes_rat([(1, 0.0, 0.95), (2, -0.1251, 1.0)], Q_X, spec_name="h8_v3_875")
    assert emp4 is False
    # Check exact_xk_min_int for k=1..5
    for k in range(1, 6):
        true_min = -(math.cos(math.pi / (k + 1)) ** (k + 1))
        mk = exact_xk_min_int(k, Q_X)
        assert mk / Q_X <= true_min + 1e-15 and (mk + 2) / Q_X >= true_min - 1e-15

    # 4. verify_atom_exact_int with NON-UNIT rational vert_csq (e.g. INV2=400/361, INV4=160000/130321)
    # Minimal toy atom: n_spine=2, n_loc=2, arrows=[(0, 1)], loc_items=[(0,(0,1),1/2),(1,(0,1),1/2)]
    # Pick p_int with H0[0] = [[1,0],[0,1]] (scaled by Q_P=100), t0=0, d0=0, H1=[[-1]] (wait: +nv makes M1 PD!).
    Q_P = 100
    Q_U = 100
    # Offsets for n_parts=2, n_spine=2: sdim0_sp=3, sdim1_sp=1
    # H0_off=[0], t0_off=3, d0_off=[4,6], H1_off=[8], t1_off=9, d1_off=[10,11]
    p_toy = [0] * 12
    p_toy[0] = 2 * Q_P      # H0[0][0,0] = 2
    p_toy[2] = 2 * Q_P      # H0[0][1,1] = 2
    p_toy[8] = 0            # H1[0][0,0] = 0
    # Partition 0 has csum=1/2, partition 1 has -H0[0], so net H0 = 0!
    # Instead use partition 0 only with csum=1: M0 = H0[0] = 2I, M1 = [[0]].
    # Add norm multiplier nv=1 on v=1 with lim = 400/361: M0[0,0] -= 400/361, M0[1,1] += 1, M1[0,0] += 1.
    # Net M0 = diag(2 - 400/361, 3) = diag(322/361, 3) > 0, M1 = [[1]] > 0 -> PASS!
    # Flip H0[0][0,0] to 1 (= 1.0 < 400/361) -> M0[0,0] = -39/361 < 0 -> MUST FAIL!
    loc_toy = [(0, (0, 1), Fraction(1, 1))]
    u_toy = [0, 1 * Q_U]  # gamma=0, norm(v=1)=1.0
    ok_pos, r_pos = verify_atom_exact_int(
        2, 2, [(0, 1)], loc_toy, 2,
        [0], 3, [4, 6], [8], 9, [10, 11],
        p_toy, u_toy, [], Q_P, 100, Q_U,
        vert_csq_frac={1: INV2_FRAC},
    )
    assert ok_pos, f"Non-unit vert_csq positive test failed: {r_pos}"
    p_bad = list(p_toy)
    p_bad[0] = 1 * Q_P  # 1.0 - 400/361 < 0!
    ok_neg, r_neg = verify_atom_exact_int(
        2, 2, [(0, 1)], loc_toy, 2,
        [0], 3, [4, 6], [8], 9, [10, 11],
        p_bad, u_toy, [], Q_P, 100, Q_U,
        vert_csq_frac={1: INV2_FRAC},
    )
    assert (not ok_neg) and r_neg == "M0_not_pd", f"Non-unit vert_csq negative test failed: {ok_neg} {r_neg}"
    # Negative multiplier must be rejected!
    ok_nu, r_nu = verify_atom_exact_int(
        2, 2, [(0, 1)], loc_toy, 2,
        [0], 3, [4, 6], [8], 9, [10, 11],
        p_toy, [0, -1], [], Q_P, 100, Q_U,
        vert_csq_frac={1: INV2_FRAC},
    )
    assert (not ok_nu) and r_nu == "neg_norm"

    print(f"SELFTEST cert_exact_bareiss: PASS (vframe+exact_bounds+bareiss+tamper, raw={raw_len}B comp={len(comp)}B b64={len(b64)}B)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--bench-diam", nargs="+", default=None, help="<tmpl> <json1> [json2 ...]")
    ap.add_argument("--bench-vframe", nargs="+", default=None, help="<spec> <json1> [json2 ...]")
    ap.add_argument("--verify-all", action="store_true")
    ap.add_argument("--out-bundle", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest()
    if args.bench_diam:
        ok, *_ = bench_diam(args.bench_diam[0], args.bench_diam[1:], out_bundle=args.out_bundle)
        if not ok:
            raise SystemExit(1)
    if args.bench_vframe:
        ok, *_ = bench_vframe(args.bench_vframe[0], args.bench_vframe[1:], out_bundle=args.out_bundle)
        if not ok:
            raise SystemExit(1)
    if args.verify_all:
        verify_all_present()


if __name__ == "__main__":
    main()

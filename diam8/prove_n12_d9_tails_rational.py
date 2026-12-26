#!/usr/bin/env python3
"""Zero-float outward integer-interval tail theorem scanner & prover for n=12 templates.

Tests the 8 dominant n=12 templates (covering 247/298 = 82.9% of all n=12 diam>=9 trees,
non-overlapping with sibling P_12 / (10,1) / (9,2) / (8,3) single-tree jobs) in v_k-frame,
supporting BOTH d_fwd=3 (exact a_A0 = -1/4!) and d_fwd=4 (exact a_A0 = -cos^5(pi/5)).

For each template, searches lowest clean uniform rational threshold R in:
  [1/2, 3/5, 2/3, 3/4, 4/5, 7/8, 9/10, 19/20]
first at coarse grid to locate candidate R, then proves the winning lowest R on the
FULL rigorous grid (na=240, ns=16, nx=60, NS=60, n_steps=1800) with ZERO floating-point math!

Also includes a 1,000-trial adversarial random-chain check for the d_fwd=3 helper.
"""
import math
import random
import time

import prove_diam8_tails_rational as pr

S = pr.S


def u1_best_xd_lower_int(a_lo, a_hi, d_fwd, n_th=1800):
    """Exact integer LOWER bound (most negative) on cos(th)*cos(a)*cos^{d_fwd-1}((th-a)/(d_fwd-1))
    for a in [a_lo, a_hi] in [0, pi/2], th in [pi/2, pi]."""
    assert d_fwd in (3, 4, 5)
    rem_steps = d_fwd - 1
    bx = 0
    pi_h = pr.PI_S[1]
    half_l = pr.PI_S[0] // 2
    _, c_a_hi = pr.cos_S(a_lo, a_lo)
    max_rem = (rem_steps * pr.PI_S[0]) // 2
    for i in range(n_th // 2, n_th):
        th_lo = half_l + ((pi_h - half_l) * (i - n_th // 2)) // (n_th // 2)
        th_hi = min(pi_h, half_l + pr.cdiv((pi_h - half_l) * (i + 1 - n_th // 2), n_th // 2))
        rem_lo = th_lo - a_hi
        if rem_lo <= 0:
            r_hi = S
        elif rem_lo >= max_rem:
            continue
        else:
            _, c_r_hi = pr.cos_S(rem_lo // rem_steps, rem_lo // rem_steps)
            c_r_hi = max(0, min(S, c_r_hi))
            r_hi = pr.pow_nonneg_hi(c_r_hi, rem_steps)
        c_th_lo, _ = pr.cos_S(th_hi, th_hi)
        prod_1 = pr.cdiv(c_a_hi * r_hi, S)
        val = (c_th_lo * prod_1) // S
        if val < bx:
            bx = val
    return bx


def selftest_d3():
    """1,000-trial adversarial check of u1_best_xd_lower_int(d_fwd=3) and exact -1/4 bound."""
    rng = random.Random(20261226)
    # 1. Exact a_A0 for d_fwd=3 is -1/4
    a_A0_3 = -(S // 4)
    # Verify worst case of cos^3(t/3)*cos(t) on grid + exact algebraic minimum -1/4
    for i in range(1, 2000):
        t = math.pi * i / 2000.0
        val = (math.cos(t / 3.0) ** 3) * math.cos(t)
        assert val >= -0.25 - 1e-12, (t, val)
    # 2. 1,000 random valid 3-step chains v0=(1,0) -> u1 -> w1 -> w2 satisfying v_i.(v_i - v_{i-1}) <= 0
    for _ in range(1000):
        a = rng.uniform(0.0, math.pi / 2.0 - 1e-4)
        s = rng.uniform(0.05, 1.0)
        t1 = rng.uniform(0.0, math.pi / 2.0)
        t2 = rng.uniform(0.0, math.pi / 2.0)
        r = s * math.cos(a) * math.cos(t1) * math.cos(t2)
        th = a + t1 + t2
        x = r * math.cos(th)
        al = max(0, int(math.floor(a * S)) - 2000)
        ah = min(pr.PI_S[0] // 2, al + 10000)
        lb = u1_best_xd_lower_int(al, ah, d_fwd=3, n_th=600)
        assert x >= s * (lb / S) - 1e-9, f"VIOLATION x={x} < s*lb={s*lb/S} (a={a},t1={t1},t2={t2})"
    print("SELFTEST d_fwd=3 (1000 adversarial chains + exact -1/4): PASS", flush=True)


def verify_thm_d_int(name, d_fwd, t_max_hi, eb_pts, ab_lo, upper_A0, a_A0, na=240, ns=16, nx=60, NS=60):
    t0 = time.time()
    a_min = min(a_A0, ab_lo)
    if ab_lo <= -(S // 3):
        return False, -1, -1, 0, time.time() - t0
    z0 = pr.eval_x0_zero_band_int(a_min, S, S // 10000)
    min_pos = min(pr.eval_x0_pos_lb_int(a_min, S, max(S // 10000, (S * j) // 40), (S * (j + 1)) // 40) for j in range(39))
    min_ge1 = pr.eval_x0_ge_1_int(a_min, t_max_hi) if t_max_hi > S else min_pos

    upper = pr.build_upper_hull_int(upper_A0 + eb_pts)
    x_cuts = [a_min + ((-a_min) * k) // nx for k in range(nx)] + [0]
    rhos = [pr.hull_rho_upper_int(upper, xl, xh) for xl, xh in zip(x_cuts[:-1], x_cuts[1:])]

    half_h = pr.cdiv(pr.PI_S[1], 2)
    base_u = []
    for ia in range(na):
        al = (half_h * ia) // na
        ah = min(half_h, pr.cdiv(half_h * (ia + 1), na))
        bx = u1_best_xd_lower_int(al, ah, d_fwd=d_fwd)
        if bx <= -(S // 3):
            smin = max(0, (S * S) // (3 * (-bx)))
            for ks in range(ns):
                sl = smin + ((S - smin) * ks) // ns
                sh = min(S, smin + pr.cdiv((S - smin) * (ks + 1), ns))
                base_u.append((al, ah, sl, sh))

    min_neg = 10 * S
    n_bad = 0
    for al, ah, sl, sh in base_u:
        c_ah_lo, _ = pr.cos_S(ah, ah)
        _, c_al_hi = pr.cos_S(al, al)
        s_al_lo, _ = pr.sin_S(al, al)
        s_ah_lo, _ = pr.sin_S(ah, ah)
        c_lo = pr.mul_S_lo(sl, pr.mul_S_lo(c_ah_lo, c_ah_lo))
        c_hi = min(S - 1, pr.mul_S_hi(sh, pr.mul_S_hi(c_al_hi, c_al_hi)))
        if c_lo <= 0 or c_hi <= c_lo:
            continue
        c_al_lo, _ = pr.cos_S(al, al)
        rho_lo = pr.mul_S_lo(sl, min(pr.mul_S_lo(c_al_lo, s_al_lo), pr.mul_S_lo(c_ah_lo, s_ah_lo)))
        for jx in range(nx):
            xl, xh = x_cuts[jx], x_cuts[jx + 1]
            alpha_hi = pr.cdiv((S - c_lo) * S, S - xh)
            R_hi = pr.mul_S_hi(alpha_hi, rhos[jx])
            if rho_lo > R_hi and R_hi > 0:
                num_ar = (rho_lo + R_hi) * (rho_lo + R_hi)
                den_ar = 4 * rho_lo * R_hi
                ar_lo_S2 = (num_ar * S * S) // den_ar
                sq_ar_lo = pr.isqrt_floor(ar_lo_S2)
            else:
                sq_ar_lo = S
            alpha_lo = max(0, ((S - c_hi) * S) // (S - xl))
            lam_lo = min(S, pr.mul_S_lo(sq_ar_lo, alpha_lo))
            v = pr.eval_lb_exact_int(a_min, S, xl, xh, c_lo, c_hi, lam_lo, NS)
            if v <= 0:
                n_bad += 1
            if v < min_neg:
                min_neg = v

    ok = (min_neg > 0 and min_pos > 0 and z0 > 0 and min_ge1 > 0 and n_bad == 0)
    dt = time.time() - t0
    if ok or True:
        print(
            f"  [{'PROVED' if ok else 'FAIL  '}] {name:38s} neg={min_neg/S:+.6f} bad={n_bad:4d} "
            f"pos={min_pos/S:+.5f} ge1={min_ge1/S:+.5f} z0={z0/S:+.5f} aB={ab_lo/S:+.4f} dt={dt:.1f}s",
            flush=True,
        )
    return ok, min_neg, ab_lo, n_bad, dt


def build_back_env(back_lens, R_num, R_den, n_steps=1800):
    """back_lens = [d_1, d_2, ..., d_k] where d_j = side-branch length at v_{k-j}."""
    a_r = pr.exact_angle_upper(R_num, R_den)
    eb_pts = []
    ab_lo = 0
    t_max_hi = S
    num_inv = 1
    den_inv = 1
    for j, d_br in enumerate(back_lens, start=1):
        num_inv *= R_den
        den_inv *= R_num
        r_hi = pr.cdiv(num_inv * S, den_inv)
        t_max_hi = max(t_max_hi, r_hi)
        ang = j * a_r
        if ang >= pr.PI_S[0]:
            # Angle could exceed pi, return infeasible marker
            return [], -(S), t_max_hi
        if d_br > 0:
            pj, mj = pr.exact_outer_cardioid_int(d_br, r_hi, ang, n_steps=n_steps)
        else:
            pj, mj = pr.exact_outer_depth0_int(r_hi, ang)
        eb_pts.extend(pj)
        ab_lo = min(ab_lo, mj)
    return eb_pts, ab_lo, t_max_hi


def main():
    t_all = time.time()
    pr.selftest_intervals()
    selftest_d3()

    # Precompute forward envelopes for d_fwd=3 and d_fwd=4
    pts_A3, m_A3 = pr.exact_outer_cardioid_int(3, S, 0, n_steps=1800)
    uh_A3 = pr.build_upper_hull_int(pts_A3)
    a_A3 = min(-(S // 4), m_A3)
    pts_A4, m_A4 = pr.exact_outer_cardioid_int(4, S, 0, n_steps=1800)
    uh_A4 = pr.build_upper_hull_int(pts_A4)
    t5_l = pr.PI_S[0] // 5
    _, c5_h = pr.cos_S(t5_l, t5_l)
    a_A4 = min(-pr.pow_nonneg_hi(c5_h, 5), m_A4)

    # All 8 templates (at spine vertex k = m, so forward depth = h - m = 3, except test k = m-1 if needed!)
    # Format: (name, n_trees, d_fwd, back_lens=[L[k-1], L[k-2], ..., L[0]])
    targets = [
        ("h10_d10_1br @v7",  9, 3, [1, 1, 1, 1, 1, 1, 0]),
        ("h9_d9_1br   @v6", 42, 3, [2, 2, 2, 2, 1, 0]),
        ("h8_d9_1br   @v5", 51, 3, [2, 2, 3, 2, 1]),
        ("h7_d9_2br   @v4", 42, 3, [2, 2, 2, 2]),
        ("h6_d9_2br   @v3", 42, 3, [2, 2, 3]),
        ("h5_d9_2br   @v2", 42, 3, [2, 4]),
        ("h6_d9_1br   @v3",  9, 3, [1, 4, 1]),
        ("h7_d9_1br   @v4", 10, 3, [1, 4, 3, 1]),
    ]

    R_cands = [(1, 2), (3, 5), (2, 3), (3, 4), (4, 5), (7, 8), (9, 10), (19, 20)]
    summary = []
    for name, nt, d_fwd, back_lens in targets:
        uh = uh_A3 if d_fwd == 3 else uh_A4
        a_A0 = a_A3 if d_fwd == 3 else a_A4
        print(f"\n=== {name} (n={nt} trees, d_fwd={d_fwd}, back_lens={back_lens}) ===", flush=True)
        winner = None
        for rn, rd in R_cands:
            eb_pts, ab_lo, t_max_hi = build_back_env(back_lens, rn, rd, n_steps=600)
            if ab_lo <= -(S // 3):
                print(f"  [skip] R={rn}/{rd}: ab_lo={ab_lo/S:+.4f} <= -1/3", flush=True)
                continue
            ok, neg, ab, nbad, dt = verify_thm_d_int(
                f"[coarse] {name} R={rn}/{rd}", d_fwd, t_max_hi, eb_pts, ab_lo, uh, a_A0,
                na=90, ns=10, nx=36, NS=36,
            )
            if ok:
                winner = (rn, rd)
                break
        if winner is not None:
            rn, rd = winner
            eb_pts, ab_lo, t_max_hi = build_back_env(back_lens, rn, rd, n_steps=1800)
            ok_full, neg, ab, nbad, dt = verify_thm_d_int(
                f"[FULL] {name} R={rn}/{rd}", d_fwd, t_max_hi, eb_pts, ab_lo, uh, a_A0,
                na=240, ns=16, nx=60, NS=60,
            )
            summary.append((name, nt, f"{rn}/{rd}", ok_full, neg / S, ab / S))
        else:
            summary.append((name, nt, "NONE<=19/20", False, -1.0, -1.0))

    print("\n=== SUMMARY n=12 d=9/1br TAIL THEOREMS ===", flush=True)
    for name, nt, rstr, ok, neg, ab in summary:
        print(f"  {name:18s} n={nt:2d}  R={rstr:12s}  PROVED={str(ok):5s}  neg={neg:+.6f}  aB={ab:+.4f}", flush=True)
    print(f"TOTAL_DT={time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()

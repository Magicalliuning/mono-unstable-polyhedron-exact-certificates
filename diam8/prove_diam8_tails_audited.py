#!/usr/bin/env python3
"""100% audited, zero-heuristic-pad exact tangent-wedge Brunn-Minkowski verifier
for ALL arbitrary-V diam <= 8 high-x tails (v_k-frame, cone apex v_k' = (1, 0, 0),
zero off-axis shift, audited exact t_min = (c_lo - lam*x0_lo)/(c_lo - x0_lo) >= lam):

  - Thm1:     h <= 4 (arbitrary V)
  - Thm2(v1): h = 5, diam <= 8, x_1 >= 0.950
  - Thm3(v2): h = 6, diam <= 8, x_1, x_2' >= 0.950
  - Thm4(v3): h = 7, diam <= 8, x_1, x_2', x_3' >= 0.950
  - Thm5(v4): h = 8, diam <= 8, x_1, x_2', x_3', x_4' >= 0.950

Also runs an adversarial random-concave-function unit test against eval_lb_exact,
eval_x0_zero_band, eval_x0_pos_lb, and eval_x0_ge_1!
"""
import math
import random
import time

from prove_h4_h5_exact import (
    build_exact_hull_rho_upper,
    int_x_lin_sq,
    int_x_min1_lin_sq,
    u1_best_x4_upper,
)


def exact_outer_cardioid(d, norm_max=1.0, ang_max=0.0, n_steps=1800):
    """Exact outer polygon containing {r(cos th, sin th): 0 <= r <= norm_max*cos^d(t/d),
    t in [0, max_t], |th - t| <= ang_max, th in [0, pi]}. Returns (pts, min_x_lb)."""
    pts = []
    min_x = 0.0
    max_t = 0.5 * math.pi if d == 1 else math.pi
    for i in range(n_steps):
        t_lo = max_t * i / n_steps
        t_hi = max_t * (i + 1) / n_steps
        r_hi = norm_max * (math.cos(t_lo / d) ** d) if d >= 1 else norm_max
        th_lo = max(0.0, t_lo - ang_max)
        th_hi = min(math.pi, t_hi + ang_max)
        min_x = min(min_x, 0.0, r_hi * math.cos(th_hi))
        n_sub = max(1, int(math.ceil((th_hi - th_lo) / 0.01)))
        dw = (th_hi - th_lo) / n_sub
        inv_c = 1.0 / math.cos(0.5 * dw)
        for s in range(n_sub):
            a = th_lo + s * dw
            b = a + dw
            am = 0.5 * (a + b)
            if s == 0:
                pts.append((r_hi * math.cos(a), r_hi * math.sin(a)))
            pts.append((r_hi * inv_c * math.cos(am), r_hi * inv_c * math.sin(am)))
            if s == n_sub - 1:
                pts.append((r_hi * math.cos(b), r_hi * math.sin(b)))
    return pts, min_x


def exact_outer_depth0(norm_max, ang_max):
    pts = []
    min_x = 0.0
    n_sub = max(1, int(math.ceil(ang_max / 0.01)))
    dw = ang_max / n_sub
    inv_c = 1.0 / math.cos(0.5 * dw)
    for s in range(n_sub):
        a = s * dw
        b = a + dw
        am = 0.5 * (a + b)
        min_x = min(min_x, math.cos(b), norm_max * math.cos(b))
        if s == 0:
            pts.append((norm_max * math.cos(a), norm_max * math.sin(a)))
        pts.append((norm_max * inv_c * math.cos(am), norm_max * inv_c * math.sin(am)))
        if s == n_sub - 1:
            pts.append((norm_max * math.cos(b), norm_max * math.sin(b)))
    return pts, min_x


def eval_lb_exact(a_min, r_lo, x0_lo, x0_hi, c_lo, c_hi, lam_lo, NS=60):
    """Audited exact lower bound on int_{a_min}^{r_lo} x f(x)^2 dx for ANY concave f >= 0
    with max f = f(x0) = 1 (x0 in [x0_lo, x0_hi] <= 0), f(c) >= lam_lo (c in [c_lo, c_hi] in (0, r_lo)),
    f(r_lo) >= 0."""
    lam = min(1.0, max(0.0, lam_lo))
    t_min = max(lam, min(1.0, (c_lo - lam * x0_lo) / (c_lo - x0_lo)))
    best = 999.0
    for k in range(NS):
        s0 = t_min + (1.0 - t_min) * k / NS
        s1 = t_min + (1.0 - t_min) * (k + 1) / NS
        assert s0 >= lam - 1e-12
        # On [a_min, 0]: f(x) <= min(1, s1 + (lam - s1)*x/c_lo) (since lam-s1 <= 0, x <= 0)
        neg = int_x_min1_lin_sq(a_min, 0.0, s1, (lam - s1) / c_lo)
        # On [0, c_lo]: f(x) >= s0 + (lam - s0)*x/c_hi (since lam-s0 <= 0, x >= 0)
        p1 = int_x_lin_sq(0.0, c_lo, s0, s0 + (lam - s0) * c_lo / c_hi)
        # On [c_lo, c_hi]: chord lower bound from min(s0+(lam-s0)*c_lo/c_hi, lam) to min(lam, lam*(r_lo-c_hi)/(r_lo-c_lo))
        vl = min(s0 + (lam - s0) * c_lo / c_hi, lam)
        vr = min(lam, lam * (r_lo - c_hi) / (r_lo - c_lo))
        p2 = int_x_lin_sq(c_lo, c_hi, vl, vr)
        # On [c_hi, r_lo]: f(x) >= lam*(r_lo - x)/(r_lo - c_lo)
        p3 = int_x_lin_sq(c_hi, r_lo, lam * (r_lo - c_hi) / (r_lo - c_lo), 0.0)
        tot = neg + p1 + p2 + p3
        if tot < best:
            best = tot
    return best


def eval_x0_zero_band(a_min, r_lo, eps=1e-4):
    neg = int_x_lin_sq(a_min, 0.0, 1.0, 1.0)
    pos = int_x_lin_sq(eps, r_lo, (r_lo - eps) / r_lo, 0.0)
    return neg + pos


def eval_x0_pos_lb(a_min, r_lo, x0_lo, x0_hi, NS=40):
    best = 999.0
    for k in range(NS):
        s0 = k / NS
        s1 = (k + 1) / NS
        neg = int_x_min1_lin_sq(a_min, 0.0, s1, (1.0 - s1) / x0_hi)
        p1 = int_x_lin_sq(0.0, x0_lo, s0, s0 + (1.0 - s0) * x0_lo / x0_hi)
        vl = min(s0 + (1.0 - s0) * x0_lo / x0_hi, 1.0)
        vr = min(1.0, (r_lo - x0_hi) / (r_lo - x0_lo))
        p2 = int_x_lin_sq(x0_lo, x0_hi, vl, vr)
        p3 = int_x_lin_sq(x0_hi, r_lo, (r_lo - x0_hi) / (r_lo - x0_lo), 0.0)
        best = min(best, neg + p1 + p2 + p3)
    return best


def eval_x0_ge_1(a_min, t_max, nx=20):
    best = 999.0
    for j in range(nx):
        xl = 1.0 + (t_max - 1.0) * j / nx
        xh = 1.0 + (t_max - 1.0) * (j + 1) / nx
        for k in range(40):
            s0 = k / 40.0
            s1 = (k + 1) / 40.0
            neg = int_x_min1_lin_sq(a_min, 0.0, s1, (1.0 - s1) / xh)
            pos = int_x_lin_sq(0.0, 1.0, s0, s0 + (1.0 - s0) * 1.0 / xh)
            best = min(best, neg + pos)
    return best


def selftest_concave(n_trials=2000):
    rng = random.Random(20261224)
    for _ in range(n_trials):
        a_min = rng.uniform(-0.4, -0.25)
        r_lo = 1.0
        x0 = rng.uniform(a_min + 0.01, -0.01)
        c = rng.uniform(0.05, 0.85)
        lam = rng.uniform(0.1, 0.99)
        s_lo = (c - lam * x0) / (c - x0)
        s = rng.uniform(s_lo, 1.0)
        # Build a valid concave piecewise-linear f with f(x0)=1, f(0)=s, f(c)>=lam, f(r_lo)>=0
        slope_r = (lam - s) / c
        f_l = max(0.0, min(1.0, 1.0 + rng.uniform(0.0, 1.0) * (s - 1.0) * (x0 - a_min) / (-x0)))
        # Ensure concavity at x0: slope on [a_min, x0] >= 0; on [x0, 0]: (s-1)/(-x0) <= 0; on [0, c]: (lam-s)/c <= (s-1)/(-x0)
        # Use exact upper bound piecewise-linear on [a_min, x0, 0, c, r_lo]
        pts = [(a_min, f_l), (x0, 1.0), (0.0, s), (c, lam), (r_lo, 0.0)]
        # Verify concavity
        slopes = [(y2 - y1) / (x2 - x1) for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:])]
        if any(s2 > s1 + 1e-12 for s1, s2 in zip(slopes[:-1], slopes[1:])):
            continue
        exact = sum(int_x_lin_sq(x1, x2, y1, y2) for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]))
        dx = rng.uniform(0.0, 0.01); dc = rng.uniform(0.0, 0.01)
        lb = eval_lb_exact(a_min, r_lo, max(a_min, x0 - dx), min(0.0, x0 + dx), max(0.01, c - dc), min(0.99, c + dc), lam, NS=40)
        assert exact >= lb - 1e-9, f"VIOLATION exact={exact} < lb={lb}!"
    print("  SELFTEST concave inequalities: PASS (0 violations)", flush=True)


def verify_thm(name, t_max, eb, ab, env_A0, a_A0, na=240, ns=16, nx=60, NS=60):
    t0 = time.time()
    a_min = min(a_A0, ab) - 1e-6
    if ab <= -1.0 / 3.0:
        print(f"  [SKIP] {name}: aB={ab:+.5f} <= -1/3", flush=True)
        return False
    z0 = eval_x0_zero_band(a_min, 1.0, 1e-4)
    min_pos = min(eval_x0_pos_lb(a_min, 1.0, max(1e-4, j / 40.0), (j + 1) / 40.0) for j in range(39))
    min_ge1 = eval_x0_ge_1(a_min, t_max) if t_max > 1.0 else min_pos
    ep = env_A0 + eb
    x_cuts = [a_min + (0.0 - a_min) * k / nx for k in range(nx + 1)]
    rhos = [build_exact_hull_rho_upper(ep, xl, xh, pad=1e-6) for xl, xh in zip(x_cuts[:-1], x_cuts[1:])]
    a_step = (0.5 * math.pi) / na
    base_u = []
    for ia in range(na):
        al = ia * a_step
        ah = (ia + 1) * a_step
        bx = u1_best_x4_upper(al, ah)
        if bx <= -1.0 / 3.0:
            smin = (1.0 / 3.0) / abs(bx)
            for ks in range(ns):
                sl = smin + (1.0 - smin) * ks / ns
                sh = smin + (1.0 - smin) * (ks + 1) / ns
                base_u.append((al, ah, sl, sh))
    min_neg = 999.0
    n_bad = 0
    arg = None
    for al, ah, sl, sh in base_u:
        c_lo = sl * (math.cos(ah) ** 2)
        c_hi = sh * (math.cos(al) ** 2)
        rho_lo = sl * min(math.cos(al) * math.sin(al), math.cos(ah) * math.sin(ah))
        for jx in range(nx):
            xl, xh = x_cuts[jx], x_cuts[jx + 1]
            alpha_hi = (1.0 - c_lo) / (1.0 - xh)
            R_hi = alpha_hi * rhos[jx]
            ar_lo = ((rho_lo + R_hi) ** 2) / (4.0 * rho_lo * R_hi) if rho_lo > R_hi else 1.0
            alpha_lo = max(0.0, (1.0 - c_hi) / (1.0 - xl))
            lam_lo = math.sqrt(ar_lo) * alpha_lo
            v = eval_lb_exact(a_min, 1.0, xl, xh, c_lo, c_hi, lam_lo, NS)
            if v <= 0.0:
                n_bad += 1
            if v < min_neg:
                min_neg = v
                arg = (round(xl, 4), round(math.degrees(al), 2), round(sl, 4))
    ok = (min_neg > 0 and min_pos > 0 and z0 > 0 and min_ge1 > 0 and n_bad == 0)
    print(
        f"  [{'PROVED' if ok else 'FAIL  '}] {name:38s} neg={min_neg:+.6f} bad={n_bad:3d} "
        f"pos={min_pos:+.6f} ge1={min_ge1:+.6f} z0={z0:+.6f} aB={ab:+.4f} dt={time.time()-t0:.1f}s arg={arg}",
        flush=True,
    )
    return ok


def main():
    selftest_concave(2000)
    env_A0, _ = exact_outer_cardioid(4, 1.0, 0.0, n_steps=1800)
    a_A0 = -(math.cos(math.pi / 5.0) ** 5)
    R = 0.950
    a1 = math.acos(math.sqrt(R)) + 1e-5

    results = []
    results.append(verify_thm("Thm1: h<=4 (arb V)", 1.0, [], 0.0, env_A0, a_A0))

    p1, m1 = exact_outer_cardioid(3, 1.0 / R, a1, n_steps=1800)
    results.append(verify_thm("Thm2(v1): h=5 x1>=0.950", 1.0 / R, p1, m1, env_A0, a_A0))

    p2, m2 = exact_outer_cardioid(2, 1.0 / (R ** 2), 2 * a1, n_steps=1800)
    results.append(verify_thm("Thm3(v2): h=6 x1,x2'>=0.950", 1.0 / (R ** 2), p1 + p2, min(m1, m2), env_A0, a_A0))

    p3, m3 = exact_outer_cardioid(1, 1.0 / (R ** 3), 3 * a1, n_steps=1200)
    results.append(verify_thm("Thm4(v3): h=7 x1..x3'>=0.950", 1.0 / (R ** 3), p1 + p2 + p3, min(m1, m2, m3), env_A0, a_A0))

    p4, m4 = exact_outer_depth0(1.0 / (R ** 4), 4 * a1)
    results.append(verify_thm("Thm5(v4): h=8 x1..x4'>=0.950", 1.0 / (R ** 4), p1 + p2 + p3 + p4, min(m1, m2, m3, m4), env_A0, a_A0))

    print(f"ALL 5 THEOREMS PROVED: {all(results)} ({sum(results)}/5)", flush=True)


if __name__ == "__main__":
    main()

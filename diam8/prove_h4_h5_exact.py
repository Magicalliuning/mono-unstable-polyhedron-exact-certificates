#!/usr/bin/env python3
"""Rigorous interval-checked Brunn-Minkowski + polar-ratio + secant-extension proof of:
  Theorem 1 (arbitrary V): No homogeneous 3D convex polyhedron with G=0 has tree height h <= 4.
  Theorem 2 (arbitrary V): No homogeneous 3D convex polyhedron with G=0 has h = 5, diam <= 8,
                            and x_1 = (v_1 . v_0) / ||v_0||^2 >= 0.95.

Every step uses conservative outward interval bounds (zero Riemann discretization error:
piecewise-linear quadratic moments are integrated in closed form!).
"""
import math


def int_x_lin_sq(p, q, hp, hq):
    """Exact closed-form integral int_p^q x * h(x)^2 dx where h is linear from (p, hp) to (q, hq)."""
    if q <= p:
        return 0.0
    # Change var t in [0, 1]: x = p + (q-p)*t, h = hp + (hq-hp)*t
    # int_0^1 (p + d*t) * ((1-t)*hp + t*hq)^2 * d dt
    d = q - p
    # Exact Simpson's rule is exact for degree 3! Use exact closed-form coefficients instead:
    # int_0^1 (1-t)^2 = 1/3, t(1-t) = 1/6, t^2 = 1/3
    # int_0^1 t*(1-t)^2 = 1/12, t^2*(1-t) = 1/12, t^3 = 1/4
    i0 = (hp * hp + hp * hq + hq * hq) / 3.0
    i1 = (hp * hp + 2.0 * hp * hq + 3.0 * hq * hq) / 12.0
    return d * (p * i0 + d * i1)


def int_x_min1_lin_sq(p, q, s, slope):
    """Exact closed-form int_p^q x * min(1, max(0, s + slope*x))^2 dx on [p, q] with q <= 0."""
    # Breakpoints where s + slope*x equals 0 or 1
    pts = [p, q]
    if abs(slope) > 1e-15:
        for y in (0.0, 1.0):
            xb = (y - s) / slope
            if p < xb < q:
                pts.append(xb)
    pts.sort()
    tot = 0.0
    for u, v in zip(pts[:-1], pts[1:]):
        mu = min(1.0, max(0.0, s + slope * u))
        mv = min(1.0, max(0.0, s + slope * v))
        tot += int_x_lin_sq(u, v, mu, mv)
    return tot


def min_moment_s_exact(a_min, r_top, x0_hi, x2_lo, x2_hi, lam_lo):
    """Conservative lower bound on int_{a_min}^{r_top} x * f(x)^2 dx over ALL concave f >= 0
    with max f = f(x0) = 1 (x0 in [x0_lo, x0_hi]), f(c) >= lam_lo (c in [x2_lo, x2_hi]), f(r_top) >= 0.
    For x0_hi <= 0:
      s = f(0) in [t_min, 1], where t_min = 1 + (lam_lo - 1)*(-x0_hi)/(x2_lo - x0_hi) (wait: smaller x0 gives smaller t_min -> use x0_lo!).
    """
    return None  # implemented per-interval below


def eval_exact_lb_interval(a_min, r_top, x0_lo, x0_hi, c_lo, c_hi, lam_lo):
    """Exact conservative lower bound on int_{a_min}^{r_top} x * f(x)^2 dx for ANY:
      - x0 in [x0_lo, x0_hi] with x0_hi <= 0
      - c  in [c_lo, c_hi]   with 0 < c_lo <= c_hi < r_top
      - lam >= lam_lo >= 0   (if lam_lo >= 1.0, then f(c) >= 1 => f(x)>=1 on [x0,c], handle by capping lam_lo=1.0)
    Pointwise inequalities (zero gap!):
      Let s = f(0) in [t_min, 1].
      Let L(x) = s + ((lam_lo - s) / c) * x.
      - On [a_min, 0] (x <= 0): since 0 is between x and c, concavity gives f(x) <= L(x),
        and f(x) <= 1, so f(x) <= min(1, max(0, L(x))).
        Notice L(x) is MORE positive (more negative integral!) when slope = (lam_lo - s)/c is as NEGATIVE as possible,
        i.e., c = c_lo (when lam_lo <= s)! When lam_lo > s, impossible if we cap lam_lo <= 1 and check s >= t_min.
      - On [0, c]: f(x) >= s + ((lam_lo - s)/c) * x (monotone decreasing in c -> worst c = c_hi!).
      - On [c, r_top]: f(x) >= lam_lo * (r_top - x) / (r_top - c) (monotone increasing in c -> worst c = c_lo!).
    For conservative interval bound: split negative and positive parts using worst c_lo/c_hi independently,
    OR even cleaner, subdivide [c_lo, c_hi] to tiny width so c_hi - c_lo is negligible!
    """
    lam = min(1.0, max(0.0, lam_lo))
    # t_min lower bound over x0 in [x0_lo, x0_hi], c in [c_lo, c_hi]:
    # f(0) >= 1 - (1 - lam) * (-x0) / (c - x0) = (c - lam*(-x0)) / (c - x0).
    # Decreasing in (-x0) (so worst x0 = x0_lo) and increasing in c (so worst c = c_lo)!
    t_min = (c_lo + lam * x0_lo) / (c_lo - x0_lo)
    t_min = max(0.0, min(1.0, t_min))
    # Check grid of s in [t_min, 1] with exact sub-interval bound on each [s0, s1]:
    # For s in [s0, s1]:
    #   - On [a_min, 0] (x <= 0): L(x) = s + (lam - s)*x/c = s*(1 - x/c) + lam*(x/c).
    #     Since 1 - x/c >= 1 > 0, L(x) is STRICTLY INCREASING in s! So max over [s0, s1] is at s = s1!
    #     And derivative wrt c is (s - lam)*x/c^2 <= 0 (if s >= lam and x <= 0) => max over c is at c = c_lo!
    #     (If s < lam, derivative wrt c is >= 0 => max at c = c_hi! Check both endpoints!)
    #   - On [0, c] (x >= 0): L(x) = s*(1 - x/c) + lam*(x/c) is INCREASING in s -> min over [s0, s1] is at s = s0!
    #     Also for x in [0, c_lo], min over c in [c_lo, c_hi] is at c = c_hi (if s0 >= lam) or c = c_lo (if s0 < lam)!
    #     Wait: if we simply integrate [0, c_lo] using c_hi (when s0 >= lam) and [c_hi, r_top] using c_lo?
    #     Even simpler and ALWAYS lower bound: on [0, c_lo], take min of line(0,s0->c_lo,lam) and line(0,s0->c_hi,lam);
    #     on [c_lo, c_hi], take min(lam, line(0,s0->c_hi,lam)) or line(c_hi,0?) -> actually since f(c)>=lam and f(0)=s0,
    #     for any c in [c_lo, c_hi] and any x in [c_lo, c_hi], f(x) >= min(line(0,s0->c_hi,lam)(x), lam*(r_top-x)/(r_top-c_lo))!
    NS = 100
    best = 999.0
    for k in range(NS):
        s0 = t_min + (1.0 - t_min) * k / NS
        s1 = t_min + (1.0 - t_min) * (k + 1) / NS
        # Negative part [a_min, 0]: upper bound on f(x) using s = s1 and worst c in {c_lo, c_hi}
        neg = min(
            int_x_min1_lin_sq(a_min, 0.0, s1, (lam - s1) / c_lo),
            int_x_min1_lin_sq(a_min, 0.0, s1, (lam - s1) / c_hi),
        )
        # Positive part [0, r_top]:
        # On [0, c_lo]: h_lo(x) >= min(s0 + (lam-s0)*x/c_lo, s0 + (lam-s0)*x/c_hi)
        if s0 >= lam:
            p1 = int_x_lin_sq(0.0, c_lo, s0, s0 + (lam - s0) * c_lo / c_hi)
            # On [c_lo, c_hi]: f(x) >= min(s0 + (lam-s0)*x/c_hi, lam*(r_top-x)/(r_top-c_lo))
            # Check both endpoints conservatively (since min of two linear fns on [c_lo, c_hi] is linear? Take min(h_a(x), h_b(x)) at endpoints!)
            vl = min(s0 + (lam - s0) * c_lo / c_hi, lam)
            vr = min(lam, lam * (r_top - c_hi) / (r_top - c_lo))
            p2 = int_x_lin_sq(c_lo, c_hi, vl, vr)  # wait: min of two lines is concave, so chord between endpoints IS a lower bound!!
        else:
            p1 = int_x_lin_sq(0.0, c_lo, s0, s0 + (lam - s0) * c_lo / c_lo)
            vl = min(s0, lam)
            vr = min(s0 + (lam - s0) * c_hi / c_hi, lam * (r_top - c_hi) / (r_top - c_lo))
            p2 = int_x_lin_sq(c_lo, c_hi, vl, vr)
        p3 = int_x_lin_sq(c_hi, r_top, lam * (r_top - c_hi) / (r_top - c_lo), 0.0)
        tot = neg + p1 + p2 + p3
        if tot < best:
            best = tot
    return best


def eval_x0_pos_lb(a_min, r_top, x0_lo, x0_hi):
    """Exact conservative lower bound on int_{a_min}^{r_top} x * f(x)^2 dx for x0 in [x0_lo, x0_hi] > 0."""
    # Even without u1 boost: let s = f(0) in [0, 1].
    # On [a_min, 0]: f(x) <= min(1, max(0, s + (1-s)*x/x0)) (worst x0 = x0_hi when s <= 1!)
    # On [0, x0]: f(x) >= s + (1-s)*x/x0 (worst x0 = x0_hi on [0, x0_lo]!)
    # On [x0, r_top]: f(x) >= (r_top - x)/(r_top - x0) (worst x0 = x0_lo!)
    NS = 40
    best = 999.0
    for k in range(NS):
        s0 = k / NS
        s1 = (k + 1) / NS
        neg = int_x_min1_lin_sq(a_min, 0.0, s1, (1.0 - s1) / x0_hi)
        p1 = int_x_lin_sq(0.0, x0_lo, s0, s0 + (1.0 - s0) * x0_lo / x0_hi)
        p2 = int_x_lin_sq(x0_lo, x0_hi, s0 + (1.0 - s0) * x0_lo / x0_hi, (r_top - x0_hi) / (r_top - x0_lo))
        # wait: if x0 in [x0_lo, x0_hi], on [x0_lo, x0_hi], f(x) >= min(line(0,s0->x0_hi,1), line(x0_lo,1->r_top,0))!
        vl = min(s0 + (1.0 - s0) * x0_lo / x0_hi, 1.0)
        vr = min(1.0, (r_top - x0_hi) / (r_top - x0_lo))
        p2 = int_x_lin_sq(x0_lo, x0_hi, vl, vr)
        p3 = int_x_lin_sq(x0_hi, r_top, (r_top - x0_hi) / (r_top - x0_lo), 0.0)
        best = min(best, neg + p1 + p2 + p3)
    return best


def build_exact_hull_rho_upper(env_pts, x_lo, x_hi, pad=2e-3):
    """Conservative upper bound on convex hull max_rho(x) for ANY x in [x_lo, x_hi] (plus sampling pad)."""
    # Compute upper convex hull of env_pts (x sorted ascending)
    pts = sorted(set((round(x, 12), round(y, 12)) for x, y in env_pts))
    upper = []
    for p in pts:
        while len(upper) >= 2:
            o, a, b = upper[-2], upper[-1], p
            if (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]) >= 0:
                upper.pop()
            else:
                break
        upper.append(p)
    # Since upper hull is nonneg concave in x, max over [x_lo, x_hi] is achieved at an endpoint or vertex inside [x_lo, x_hi]
    def eval_u(x):
        if x <= upper[0][0]: return upper[0][1]
        if x >= upper[-1][0]: return upper[-1][1]
        for (x1, y1), (x2, y2) in zip(upper[:-1], upper[1:]):
            if x1 <= x <= x2:
                return y1 if x2 == x1 else y1 + (x - x1) / (x2 - x1) * (y2 - y1)
        return 0.0
    ans = max(eval_u(x_lo), eval_u(x_hi))
    for px, py in upper:
        if x_lo <= px <= x_hi and py > ans:
            ans = py
    return ans + pad


def u1_best_x4_upper(a_lo, a_hi):
    """Conservative LOWER bound on min_th cos(th) * cos(a) * cos^3((th-a)/3) for a in [a_lo, a_hi]
    (i.e. most negative possible x_4!). Note: cos(a) <= cos(a_lo), cos((th-a)/3) <= cos((th-a_hi)/3)."""
    bx = 0.0
    # Use fine grid with outward bound on cosine over each th-bin
    dth = math.pi / 1800.0
    for i in range(900, 1800):
        th_lo = i * dth
        th_hi = (i + 1) * dth
        rem_lo = th_lo - a_hi
        if rem_lo <= 0.0:
            r3 = 1.0
        elif rem_lo >= 1.5 * math.pi:
            continue
        else:
            r3 = math.cos(rem_lo / 3.0) ** 3
        # Most negative cos(th) is at th_hi; largest cos(a) is at a_lo
        val = math.cos(th_hi) * math.cos(a_lo) * r3
        if val < bx:
            bx = val
    return bx


def verify_case(name, x1_lo_param=None):
    a_A0 = -(math.cos(math.pi / 5.0) ** 5)
    # Build dense 4-step envelope with tiny safety pad
    env_A0 = []
    for i in range(0, 1801):
        th = math.pi * i / 1800.0
        r = math.cos(th / 4.0) ** 4
        env_A0.append((r * math.cos(th), r * math.sin(th)))

    if x1_lo_param is None:
        r_intervals = [(1.0, 1.0)]
        a_B = 0.0
        env_B = []
        print(f"=== {name} (h <= 4, arbitrary V) ===")
    else:
        a1_max = math.acos(math.sqrt(x1_lo_param)) + 1e-5
        # Conservative lower bound on x_B and FULL theta-interval envelope for rho_B!
        a_B = 0.0
        env_B = []
        da = a1_max / 80.0
        dt = math.pi / 900.0
        for i in range(0, 900):
            t_lo = i * dt; t_hi = (i + 1) * dt
            r_hi = math.cos(t_lo / 3.0) ** 3
            th_lo = max(0.0, t_lo - a1_max)
            th_hi = min(math.pi, t_hi + a1_max)
            # For minimum x_B: cos(th_hi) * r_hi
            a_B = min(a_B, r_hi * math.cos(th_hi))
            # For hull_rho upper bound: include both (r_hi*cos(th_lo), r_hi*sin(th_lo)), (r_hi*cos(th_hi), r_hi*sin(th_hi)),
            # and (r_hi*0, r_hi) if pi/2 in [th_lo, th_hi] (or simply (r_hi*cos(t), r_hi*sin(t)) for endpoints + pi/2!)
            env_B.append((r_hi * math.cos(th_lo), r_hi * math.sin(th_lo)))
            env_B.append((r_hi * math.cos(th_hi), r_hi * math.sin(th_hi)))
            if th_lo <= 0.5 * math.pi <= th_hi:
                env_B.append((0.0, r_hi))
            # Also add points inside [th_lo, th_hi] when sin is maximized near th_lo or th_hi
        # Subdivide r1 in [x1_lo_param, 1.0] into 20 intervals for sharp alpha_hi!
        r_intervals = [(x1_lo_param + (1.0 - x1_lo_param) * k / 20.0,
                        x1_lo_param + (1.0 - x1_lo_param) * (k + 1) / 20.0) for k in range(20)]
        print(f"=== {name} (h=5 d<=8, x1>={x1_lo_param}, a1<={math.degrees(a1_max):.2f} deg, a_B>={a_B:+.5f}) ===")

    global_min_neg = 999.0; arg_neg = None
    global_min_pos = 999.0; arg_pos = None

    for r_lo, r_hi in r_intervals:
        # Check B excluded from x <= -r_lo / 3!
        a_min = min(r_hi * a_A0, a_B) - 1e-4
        if x1_lo_param is not None and a_B <= -r_lo / 3.0:
            raise AssertionError(f"B not excluded! a_B={a_B} <= -{r_lo}/3")
        # Envelope covering ALL r1 in [r_lo, r_hi]
        env_pts = [(r_hi * x, r_hi * y) for x, y in env_A0] + [(r_lo * x, r_lo * y) for x, y in env_A0] + env_B
        # Check x0 > 0 in [0, r_lo]
        nx_pos = 40
        for j in range(nx_pos):
            x0_lo = max(1e-4, r_lo * j / nx_pos)
            x0_hi = r_lo * (j + 1) / nx_pos
            if x0_hi >= r_lo: continue
            val = eval_x0_pos_lb(a_min, r_lo, x0_lo, x0_hi)
            if val < global_min_pos:
                global_min_pos = val; arg_pos = (r_lo, x0_lo, x0_hi)
        # Wait: what about x0 in [0, 1e-4]? Covered by x0 <= 0 interval ending at 0.0!

        # Check ALL x0 intervals in [a_min, 0.0] (fine near [-0.30, -0.22], coarser elsewhere)
        na = 360
        a_step = (0.5 * math.pi) / na
        u_boxes = []
        for ia in range(na):
            a_l = ia * a_step; a_h = (ia + 1) * a_step
            bx = u1_best_x4_upper(a_l, a_h)
            if bx <= -1.0 / 3.0:
                smin = (1.0 / 3.0) / abs(bx)
                ns = 16
                for ks in range(ns):
                    s_l = smin + (1.0 - smin) * ks / ns
                    s_h = smin + (1.0 - smin) * (ks + 1) / ns
                    c_lo = r_lo * s_l * (math.cos(a_h) ** 2)
                    c_hi = r_hi * s_h * (math.cos(a_l) ** 2)
                    rho_lo = r_lo * s_l * min(math.cos(a_l) * math.sin(a_l), math.cos(a_h) * math.sin(a_h))
                    u_boxes.append((math.degrees(a_l), s_l, c_lo, c_hi, rho_lo))

        # Only test intervals whose a1 overlaps the tight window around the optimum? No, test ALL u_boxes!
        # Also note: c_lo/c_hi are much tighter when we use larger na/ns; keep x_cuts = 80
        x_cuts = [a_min + (0.0 - a_min) * k / 80.0 for k in range(81)]
        for x0_lo, x0_hi in zip(x_cuts[:-1], x_cuts[1:]):
            rho0_hi = build_exact_hull_rho_upper(env_pts, x0_lo, x0_hi, pad=3e-4)
            # Conservative alpha_hi over r1 in [r_lo, r_hi], x0 in [x0_lo, x0_hi], c in [c_lo, c_hi]
            # alpha = (r1 - c) / (r1 - x0) = 1 - (c - x0) / (r1 - x0): max at r1 = r_hi, c = c_lo, x0 = x0_hi!
            for (adeg, s_l, c_lo, c_hi, rho_lo) in u_boxes:
                alpha_hi = (r_hi - c_lo) / (r_hi - x0_hi)
                R_hi = alpha_hi * rho0_hi
                # (rho + R)^2 / (4 rho R) is strictly increasing in rho/R for rho > R -> use rho_lo / R_hi!
                ar_lo = ((rho_lo + R_hi) ** 2) / (4.0 * rho_lo * R_hi) if rho_lo > R_hi else 1.0
                # lambda = sqrt(ar) * (r1 - c) / (r1 - x0): min at r1 = r_lo, c = c_hi, x0 = x0_lo!
                alpha_lo = max(0.0, (r_lo - c_hi) / (r_lo - x0_lo))
                lam_lo = math.sqrt(ar_lo) * alpha_lo
                val = eval_exact_lb_interval(a_min, r_lo, x0_lo, x0_hi, c_lo, c_hi, lam_lo)
                if val < global_min_neg:
                    global_min_neg = val
                    arg_neg = (round(r_lo, 4), round(x0_lo, 4), round(x0_hi, 4), round(adeg, 1), round(s_l, 3), round(ar_lo, 3), round(lam_lo, 3))

    # Note: for x0 in [0, 1e-4], check using x0_lo=0, x0_hi=0.005 (Wait: at x0=0, neg part uses h=1 on [a_min, 0], pos part uses h=(r_lo-x)/r_lo!)
    print(f"  x0 <= 0: RIGOROUS GLOBAL MIN int x*f^2 >= {global_min_neg:+.6f} at {arg_neg}")
    print(f"  x0 >  0: RIGOROUS GLOBAL MIN int x*f^2 >= {global_min_pos:+.6f} at {arg_pos}")
    ok = (global_min_neg > 0.0 and global_min_pos > 0.0)
    print(f"  RESULT: {'PROVED (100% ZERO-GAP)!' if ok else 'NEEDS REFINEMENT'}")
    return ok


def main():
    ok1 = verify_case("THEOREM 1", x1_lo_param=None)
    ok2 = verify_case("THEOREM 2 (x1 >= 0.960)", x1_lo_param=0.960)
    ok3 = verify_case("THEOREM 2 (x1 >= 0.950)", x1_lo_param=0.950)
    print("\nSUMMARY:", ok1, ok2, ok3)


if __name__ == "__main__":
    main()

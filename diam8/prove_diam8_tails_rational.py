#!/usr/bin/env python3
"""Zero-floating-point, outward-rounded integer-interval Brunn-Minkowski verifier
for ALL 5 arbitrary-V diam <= 8 high-x tail theorems (pure Python stdlib only!):

  - Thm1:     h <= 4 (arbitrary V)
  - Thm2(v1): h = 5, diam <= 8, x_1 >= 19/20
  - Thm3(v2): h = 6, diam <= 8, x_1, x_2' >= 19/20
  - Thm4(v3): h = 7, diam <= 8, x_1, x_2', x_3' >= 19/20
  - Thm5(v4): h = 8, diam <= 8, x_1, x_2', x_3', x_4' >= 19/20

Every trigonometric value, square root, angle bound, convex hull upper envelope,
and cubic moment integral uses exact integer arithmetic with outward rounding
(scale S = 10**12, internal trig scale T = 10**28). Zero float math enters any
inequality check (floats are used solely for human-readable logging).
"""
import math
import random
import time

S = 10 ** 12
T = 10 ** 28
T_OVER_S = T // S


def cdiv(a, b):
    """Exact ceil(a / b) for integer a and positive integer b."""
    return -((-a) // b)


def isqrt_floor(n):
    return math.isqrt(n)


def isqrt_ceil(n):
    r = math.isqrt(n)
    return r if r * r == n else r + 1


def atan_inv_iv(q, scale=T):
    """Exact outward interval [lo, hi] for arctan(1/q) * scale, integer q >= 5."""
    # Alternating series: sum_{k=0}^{inf} (-1)^k / ((2k+1) * q^(2k+1))
    # Stop when next term upper bound < 1 (in units of 1/scale).
    s_lo = 0
    s_hi = 0
    q2 = q * q
    p = q  # q^(2k+1)
    k = 0
    while True:
        denom = (2 * k + 1) * p
        t_lo = scale // denom
        t_hi = cdiv(scale, denom)
        if k % 2 == 0:
            s_lo += t_lo
            s_hi += t_hi
            if t_hi <= 1 and k >= 6:
                # Truncated after + term => exact value in [s_lo - t_hi, s_hi]
                return s_lo - t_hi, s_hi
        else:
            s_lo -= t_hi
            s_hi -= t_lo
            if t_hi <= 1 and k >= 6:
                # Truncated after - term => exact value in [s_lo, s_hi + t_hi]
                return s_lo, s_hi + t_hi
        p *= q2
        k += 1


def pi_iv_T():
    """Machin's formula: pi = 16*atan(1/5) - 4*atan(1/239) at scale T."""
    a5_l, a5_h = atan_inv_iv(5, T)
    a239_l, a239_h = atan_inv_iv(239, T)
    return 16 * a5_l - 4 * a239_h, 16 * a5_h - 4 * a239_l


def _cos_pt_T(x_l, x_h):
    """Outward interval for cos(x)*T over 0 <= x_l <= x_h <= 2*T (use cosine decreasing on [0, pi])."""
    # Actually valid on [0, pi] (x_h <= 3.15*T); since terms alternate and |x| <= pi,
    # compute series up to k=26 where pi^52 / 52! < 1e-34 << 1/T = 1e-28.
    def eval_cos(x):
        # Returns (lo, hi) for cos(x/T) * T, 0 <= x <= 3.2*T
        x2_lo = (x * x) // T
        x2_hi = cdiv(x * x, T)
        s_lo = T
        s_hi = T
        tl = T
        th = T
        for k in range(1, 30):
            d = (2 * k - 1) * (2 * k)
            nl = (tl * x2_lo) // (T * d)
            nh = cdiv(th * x2_hi, T * d)
            if k % 2 == 1:
                s_lo -= nh
                s_hi -= nl
            else:
                s_lo += nl
                s_hi += nh
            # Check rigorous tail bound once term is decreasing (d > x^2/T^2, i.e. d > 11 => k >= 3)
            if k >= 4 and nh <= 1:
                if k % 2 == 0:
                    return max(-T, s_lo - 2 * nh), min(T, s_hi)
                else:
                    return max(-T, s_lo), min(T, s_hi + 2 * nh)
            tl, th = nl, nh
        raise RuntimeError("cos series did not converge")

    # cos is strictly decreasing on [0, pi]
    c_at_xh_l, _ = eval_cos(x_h)
    _, c_at_xl_h = eval_cos(x_l)
    return c_at_xh_l, c_at_xl_h


def _sin_pt_T(x_l, x_h):
    """Outward interval for sin(x)*T over 0 <= x_l <= x_h <= pi*T."""
    def eval_sin(x):
        x2_lo = (x * x) // T
        x2_hi = cdiv(x * x, T)
        s_lo = x
        s_hi = x
        tl = x
        th = x
        for k in range(1, 30):
            d = (2 * k) * (2 * k + 1)
            nl = (tl * x2_lo) // (T * d)
            nh = cdiv(th * x2_hi, T * d)
            if k % 2 == 1:
                s_lo -= nh
                s_hi -= nl
            else:
                s_lo += nl
                s_hi += nh
            if k >= 4 and nh <= 1:
                if k % 2 == 0:
                    return max(0, s_lo - 2 * nh), min(T, s_hi)
                else:
                    return max(0, s_lo), min(T, s_hi + 2 * nh)
            tl, th = nl, nh
        raise RuntimeError("sin series did not converge")

    pi_l, pi_h = PI_T
    half_l, half_h = pi_l // 2, cdiv(pi_h, 2)
    # sin is increasing on [0, pi/2], decreasing on [pi/2, pi], max=1 at pi/2
    s_xl_l, s_xl_h = eval_sin(x_l)
    s_xh_l, s_xh_h = eval_sin(x_h)
    lo = min(s_xl_l, s_xh_l)
    if x_h <= half_l:
        hi = s_xh_h
    elif x_l >= half_h:
        hi = s_xl_h
    else:
        hi = T
    return max(0, lo), min(T, hi)


PI_T = pi_iv_T()
PI_S = (PI_T[0] // T_OVER_S, cdiv(PI_T[1], T_OVER_S))


def cos_S(x_l_S, x_h_S):
    """Outward interval for cos(x)*S, 0 <= x_l_S <= x_h_S <= PI_S[1]."""
    xl = max(0, x_l_S * T_OVER_S)
    xh = min(PI_T[1], x_h_S * T_OVER_S)
    cl, ch = _cos_pt_T(xl, xh)
    return cl // T_OVER_S, cdiv(ch, T_OVER_S)


def sin_S(x_l_S, x_h_S):
    xl = max(0, x_l_S * T_OVER_S)
    xh = min(PI_T[1], x_h_S * T_OVER_S)
    sl, sh = _sin_pt_T(xl, xh)
    return sl // T_OVER_S, cdiv(sh, T_OVER_S)


def pow_nonneg_hi(x_hi, d):
    """Upper bound on (x_hi/S)^d * S for x_hi >= 0, integer d >= 0."""
    res = S
    for _ in range(d):
        res = cdiv(res * x_hi, S)
    return res


def pow_nonneg_lo(x_lo, d):
    res = S
    for _ in range(d):
        res = (res * x_lo) // S
    return res


def mul_S_lo(a, b):
    return (a * b) // S


def mul_S_hi(a, b):
    return cdiv(a * b, S)


def exact_outer_cardioid_int(d, nm_hi, ang_hi, n_steps=1800):
    """Exact integer outer polygon vertices (px, py) strictly containing
    {r(cos th, sin th) : 0 <= r <= nm*cos^d(t/d), t in [0, max_t], |th - t| <= ang, th in [0, pi]}.
    Returns (pts_S, min_x_lo_S) where every vertex satisfies true_x in [px_lo, px_hi]
    and true_y <= py_hi; we emit conservative top vertices (px_lo, py_hi) and (px_hi, py_hi)
    for exact integer upper-hull bounding!"""
    pts = []
    min_x = 0
    max_t_hi = cdiv(PI_S[1], 2) if d == 1 else PI_S[1]
    # Maximum angular sub-wedge width <= 0.01 rad (= S // 100)
    max_dw = S // 100
    for i in range(n_steps):
        t_lo = (max_t_hi * i) // n_steps
        t_hi = min(max_t_hi, cdiv(max_t_hi * (i + 1), n_steps))
        if d >= 1:
            # cos(t/d) upper bound at t_lo/d
            arg_lo = t_lo // d
            arg_hi = cdiv(t_lo, d)
            _, c_hi = cos_S(arg_lo, arg_hi)
            c_hi = max(0, min(S, c_hi))
            r_hi = mul_S_hi(nm_hi, pow_nonneg_hi(c_hi, d))
        else:
            r_hi = nm_hi
        th_lo = max(0, t_lo - ang_hi)
        th_hi = min(PI_S[1], t_hi + ang_hi)
        c_th_lo, _ = cos_S(th_hi, th_hi)
        # r_hi * cos(th_hi) lower bound (if cos < 0, r_hi*c_th_lo <= true x)
        if c_th_lo < 0:
            cand_x = (r_hi * c_th_lo) // S
            if cand_x < min_x:
                min_x = cand_x
        if th_hi <= th_lo:
            continue
        n_sub = max(1, cdiv(th_hi - th_lo, max_dw))
        dw = cdiv(th_hi - th_lo, n_sub)
        # Tangent-wedge inflation factor 1 / cos(dw/2)
        c_half_lo, _ = cos_S(0, cdiv(dw, 2))
        assert c_half_lo > 0
        r_tan = cdiv(r_hi * S, c_half_lo)
        for s in range(n_sub):
            a = th_lo + (th_hi - th_lo) * s // n_sub
            b = th_lo + cdiv((th_hi - th_lo) * (s + 1), n_sub)
            am_l = (a + b) // 2
            am_h = cdiv(a + b, 2)
            # Emit outer box corners for endpoints (at s=0, s=n_sub-1) and tangent vertex at midpoint
            for rr, al, ah in (
                ([(r_hi, a, a)] if s == 0 else [])
                + [(r_tan, am_l, am_h)]
                + ([(r_hi, b, b)] if s == n_sub - 1 else [])
            ):
                cl, ch = cos_S(al, ah)
                _, sh = sin_S(al, ah)
                px_l = (rr * cl) // S
                px_h = cdiv(rr * ch, S)
                py_h = cdiv(rr * sh, S)
                pts.append((px_l, py_h))
                if px_h != px_l:
                    pts.append((px_h, py_h))
    return pts, min_x


def exact_outer_depth0_int(nm_hi, ang_hi):
    pts = []
    min_x = 0
    max_dw = S // 100
    n_sub = max(1, cdiv(ang_hi, max_dw))
    dw = cdiv(ang_hi, n_sub)
    c_half_lo, _ = cos_S(0, cdiv(dw, 2))
    r_tan = cdiv(nm_hi * S, c_half_lo)
    for s in range(n_sub):
        a = (ang_hi * s) // n_sub
        b = min(PI_S[1], cdiv(ang_hi * (s + 1), n_sub))
        am_l = (a + b) // 2
        am_h = cdiv(a + b, 2)
        cb_lo, _ = cos_S(b, b)
        if cb_lo < 0:
            min_x = min(min_x, (nm_hi * cb_lo) // S)
        for rr, al, ah in (
            ([(nm_hi, a, a)] if s == 0 else [])
            + [(r_tan, am_l, am_h)]
            + ([(nm_hi, b, b)] if s == n_sub - 1 else [])
        ):
            cl, ch = cos_S(al, ah)
            _, sh = sin_S(al, ah)
            px_l = (rr * cl) // S
            px_h = cdiv(rr * ch, S)
            py_h = cdiv(rr * sh, S)
            pts.append((px_l, py_h))
            if px_h != px_l:
                pts.append((px_h, py_h))
    return pts, min_x


def build_upper_hull_int(pts):
    """Exact integer upper convex hull (x ascending, strictly concave slopes)."""
    # Deduplicate by keeping only max y for each x
    best = {}
    for x, y in pts:
        prev = best.get(x)
        if prev is None or y > prev:
            best[x] = y
    spts = sorted(best.items())
    upper = []
    for p in spts:
        while len(upper) >= 2:
            o, a, b = upper[-2], upper[-1], p
            if (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]) >= 0:
                upper.pop()
            else:
                break
        upper.append(p)
    return upper


def hull_rho_upper_int(upper, x_lo, x_hi):
    """Exact integer ceiling upper bound on upper convex hull over [x_lo, x_hi]."""
    def eval_ceil(x):
        if x <= upper[0][0]:
            return upper[0][1]
        if x >= upper[-1][0]:
            return upper[-1][1]
        lo_i, hi_i = 0, len(upper) - 1
        while hi_i - lo_i > 1:
            mid = (lo_i + hi_i) // 2
            if upper[mid][0] <= x:
                lo_i = mid
            else:
                hi_i = mid
        x1, y1 = upper[lo_i]
        x2, y2 = upper[hi_i]
        if x2 == x1:
            return max(y1, y2)
        return y1 + cdiv((x - x1) * (y2 - y1), x2 - x1)

    ans = max(eval_ceil(x_lo), eval_ceil(x_hi))
    for px, py in upper:
        if x_lo <= px <= x_hi and py > ans:
            ans = py
    return ans


def int_x_lin_sq_lo(p, q, hp, hq):
    """Exact integer floor of int_p^q x * h(x)^2 dx (x in units of S, h in units of S),
    returning value in units of S (i.e., scaled by S, dividing out S^3).
    Note: exact integral = d * (p * (hp^2 + hp*hq + hq^2) / 3 + d * (hp^2 + 2*hp*hq + 3*hq^2) / 12) / S^3
    = d * (4 * p * (hp^2 + hp*hq + hq^2) + d * (hp^2 + 2*hp*hq + 3*hq^2)) // (12 * S^3)."""
    if q <= p:
        return 0
    d = q - p
    num = d * (4 * p * (hp * hp + hp * hq + hq * hq) + d * (hp * hp + 2 * hp * hq + 3 * hq * hq))
    return num // (12 * S * S * S)


def int_x_min1_lin_sq_neg_lo(p, q, s_hi, lam_lo, c_lo):
    """Exact integer lower bound on int_p^q x * min(1, max(0, s + (lam-s)*x/c))^2 dx
    with p < q <= 0, lam_lo <= s_hi <= S, c_lo > 0.
    Uses exact upper bound m(x) = min(S, s_hi + cdiv((lam_lo - s_hi)*x, c_lo)) >= f(x)."""
    # Note (lam_lo - s_hi) <= 0 and x <= 0 => (lam_lo - s_hi)*x >= 0 => m(x) >= s_hi >= 0.
    # Find breakpoint where s_hi + (lam_lo - s_hi)*x/c_lo == S (for x <= 0):
    diff = s_hi - lam_lo  # >= 0
    pts = [p, q]
    if diff > 0:
        # x_b = -(S - s_hi) * c_lo / diff  (<= 0)
        xb_lo = -cdiv((S - s_hi) * c_lo, diff)
        xb_hi = -(((S - s_hi) * c_lo) // diff)
        for xb in (xb_lo, xb_hi):
            if p < xb < q:
                pts.append(xb)
    pts.sort()
    tot = 0
    for u, v in zip(pts[:-1], pts[1:]):
        if v <= u:
            continue
        mu = min(S, s_hi + cdiv(-diff * u, c_lo))
        mv = min(S, s_hi + cdiv(-diff * v, c_lo))
        # Since x <= 0 and mu, mv >= true f(u), f(v), and both lie on a linear piece (or flat 1):
        tot += int_x_lin_sq_lo(u, v, mu, mv)
    return tot


def eval_lb_exact_int(a_min, r_lo, x0_lo, x0_hi, c_lo, c_hi, lam_lo, NS=60):
    """Zero-float audited lower bound on int_{a_min}^{r_lo} x f(x)^2 dx (scaled by S).
    Preconditions: a_min <= x0_lo <= x0_hi <= 0 < c_lo <= c_hi < r_lo, 0 <= lam_lo <= S."""
    lam = max(0, min(S, lam_lo))
    # t_min >= (c_lo - lam*x0_lo) / (c_lo - x0_lo) >= lam
    num_t = c_lo * S - lam * x0_lo
    den_t = c_lo - x0_lo
    t_min = max(lam, min(S, num_t // den_t))
    best = 10 * S
    for k in range(NS):
        s0 = t_min + ((S - t_min) * k) // NS
        s1 = min(S, t_min + cdiv((S - t_min) * (k + 1), NS))
        # Negative part [a_min, 0]: upper bound using s1, lam, c_lo
        neg = int_x_min1_lin_sq_neg_lo(a_min, 0, s1, lam, c_lo)
        # Positive part [0, r_lo] using s0, lam, c_hi (on [0, c_lo]), c_lo (on [c_hi, r_lo])
        # h(c_lo) >= s0 + floor((lam - s0) * c_lo / c_hi)  (lam - s0 <= 0)
        h_clo = max(0, s0 + ((lam - s0) * c_lo) // c_hi)
        p1 = int_x_lin_sq_lo(0, c_lo, s0, h_clo)
        vl = min(h_clo, lam)
        h_chi = max(0, (lam * (r_lo - c_hi)) // (r_lo - c_lo))
        vr = min(lam, h_chi)
        p2 = int_x_lin_sq_lo(c_lo, c_hi, vl, vr)
        p3 = int_x_lin_sq_lo(c_hi, r_lo, h_chi, 0)
        tot = neg + p1 + p2 + p3
        if tot < best:
            best = tot
    return best


def eval_x0_zero_band_int(a_min, r_lo, eps):
    neg = int_x_lin_sq_lo(a_min, 0, S, S)
    pos = int_x_lin_sq_lo(eps, r_lo, ((r_lo - eps) * S) // r_lo, 0)
    return neg + pos


def eval_x0_pos_lb_int(a_min, r_lo, x0_lo, x0_hi, NS=40):
    best = 10 * S
    for k in range(NS):
        s0 = (S * k) // NS
        s1 = min(S, cdiv(S * (k + 1), NS))
        # On [a_min, 0]: f(x) <= min(1, s1 + (1 - s1)*x/x0_hi)  (x <= 0, 1 - s1 >= 0 => x/x0_hi <= 0 -> worst x0 = x0_hi!)
        diff = S - s1
        pts = [a_min, 0]
        if diff > 0:
            xb_lo = max(a_min, -cdiv(s1 * x0_hi, diff))
            if a_min < xb_lo < 0:
                pts.append(xb_lo)
        pts.sort()
        neg = 0
        for u, v in zip(pts[:-1], pts[1:]):
            # f(x) <= max(0, s1 + diff*x/x0_hi); on x<=0, diff*x/x0_hi <= 0, ceil toward +inf
            mu = min(S, max(0, s1 + cdiv(diff * u, x0_hi)))
            mv = min(S, max(0, s1 + cdiv(diff * v, x0_hi)))
            neg += int_x_lin_sq_lo(u, v, mu, mv)
        h_xlo = max(0, s0 + ((S - s0) * x0_lo) // x0_hi)
        p1 = int_x_lin_sq_lo(0, x0_lo, s0, h_xlo)
        h_xhi = max(0, ((r_lo - x0_hi) * S) // (r_lo - x0_lo))
        p2 = int_x_lin_sq_lo(x0_lo, x0_hi, min(h_xlo, S), min(S, h_xhi))
        p3 = int_x_lin_sq_lo(x0_hi, r_lo, h_xhi, 0)
        tot = neg + p1 + p2 + p3
        if tot < best:
            best = tot
    return best


def eval_x0_ge_1_int(a_min, t_max, nx=20):
    best = 10 * S
    for j in range(nx):
        xh = S + cdiv((t_max - S) * (j + 1), nx)
        for k in range(40):
            s0 = (S * k) // 40
            s1 = min(S, cdiv(S * (k + 1), 40))
            diff = S - s1
            pts = [a_min, 0]
            if diff > 0:
                xb_lo = max(a_min, -cdiv(s1 * xh, diff))
                if a_min < xb_lo < 0:
                    pts.append(xb_lo)
            pts.sort()
            neg = 0
            for u, v in zip(pts[:-1], pts[1:]):
                mu = min(S, max(0, s1 + cdiv(diff * u, xh)))
                mv = min(S, max(0, s1 + cdiv(diff * v, xh)))
                neg += int_x_lin_sq_lo(u, v, mu, mv)
            h1 = max(0, s0 + ((S - s0) * S) // xh)
            pos = int_x_lin_sq_lo(0, S, s0, h1)
            tot = neg + pos
            if tot < best:
                best = tot
    return best


def u1_best_x4_lower_int(a_lo, a_hi, n_th=1800):
    """Exact integer LOWER bound (most negative) on cos(th)*cos(a)*cos^3((th-a)/3)
    for a in [a_lo, a_hi] in [0, pi/2], th in [pi/2, pi]."""
    bx = 0
    pi_h = PI_S[1]
    half_l = PI_S[0] // 2
    _, c_a_hi = cos_S(a_lo, a_lo)
    for i in range(n_th // 2, n_th):
        th_lo = half_l + ((pi_h - half_l) * (i - n_th // 2)) // (n_th // 2)
        th_hi = min(pi_h, half_l + cdiv((pi_h - half_l) * (i + 1 - n_th // 2), n_th // 2))
        rem_lo = th_lo - a_hi
        if rem_lo <= 0:
            r3_hi = S
        elif rem_lo >= (3 * PI_S[0]) // 2:
            continue
        else:
            _, c_r_hi = cos_S(rem_lo // 3, rem_lo // 3)
            c_r_hi = max(0, min(S, c_r_hi))
            r3_hi = pow_nonneg_hi(c_r_hi, 3)
        c_th_lo, _ = cos_S(th_hi, th_hi)  # <= 0
        # Most negative product uses c_th_lo (<= 0), c_a_hi (>= 0), r3_hi (>= 0)
        prod_1 = cdiv(c_a_hi * r3_hi, S)
        val = (c_th_lo * prod_1) // S
        if val < bx:
            bx = val
    return bx


def selftest_intervals():
    rng = random.Random(20261224)
    # 1. Verify PI_T
    assert abs(PI_T[0] / T - math.pi) < 1e-15 and PI_T[0] / T <= math.pi <= PI_T[1] / T
    # 2. Verify cos_S, sin_S, sqrt on 1000 points
    for _ in range(1000):
        x = rng.uniform(0.0, math.pi)
        xl = max(0, int(math.floor(x * S)))
        xh = min(PI_S[1], xl + 1)
        cl, ch = cos_S(xl, xh)
        sl, sh = sin_S(xl, xh)
        cx, sx = math.cos(x), math.sin(x)
        assert cl / S <= cx + 1e-15 and ch / S >= cx - 1e-15, (x, cl / S, cx, ch / S)
        assert sl / S <= sx + 1e-15 and sh / S >= sx - 1e-15, (x, sl / S, sx, sh / S)
    # 3. Verify angle bound a1 >= acos(sqrt(19/20))
    a1 = 225514 * 10 ** 6  # 0.225514 rad
    c1_lo, _ = cos_S(a1, a1)
    assert c1_lo > 0 and c1_lo * c1_lo * 20 <= 19 * S * S, "a1 too small!"
    # 4. Verify a_A0 <= -cos^5(pi/5)
    t5_l = PI_S[0] // 5
    _, c5_h = cos_S(t5_l, t5_l)
    a_A0 = -pow_nonneg_hi(c5_h, 5)
    assert a_A0 / S <= -(math.cos(math.pi / 5.0) ** 5)
    # 5. Adversarial concave function check against eval_lb_exact_int
    for _ in range(1000):
        a_min = rng.randint(-40 * S // 100, -25 * S // 100)
        x0 = rng.randint(a_min + S // 100, -S // 100)
        c = rng.randint(5 * S // 100, 85 * S // 100)
        lam = rng.randint(10 * S // 100, 99 * S // 100)
        s_lo = (c * S - lam * x0) // (c - x0) + 1
        if s_lo >= S:
            continue
        s = rng.randint(s_lo, S)
        fl = rng.randint(0, S)
        pts = [(a_min, fl), (x0, S), (0, s), (c, lam), (S, 0)]
        ok_conc = True
        for (x1, y1), (x2, y2), (x3, y3) in zip(pts, pts[1:], pts[2:]):
            # (y2 - y1)/(x2 - x1) >= (y3 - y2)/(x3 - x2)
            if (y2 - y1) * (x3 - x2) < (y3 - y2) * (x2 - x1):
                ok_conc = False
                break
        if not ok_conc:
            continue
        exact_lo = sum(int_x_lin_sq_lo(x1, x2, y1, y2) for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]))
        dx = rng.randint(0, S // 200)
        dc = rng.randint(0, S // 200)
        lb = eval_lb_exact_int(a_min, S, max(a_min, x0 - dx), min(0, x0 + dx), max(S // 100, c - dc), min(99 * S // 100, c + dc), lam, NS=40)
        assert exact_lo >= lb, f"VIOLATION exact={exact_lo} < lb={lb}!"
    print(f"SELFTEST outward integer intervals + concave checks: PASS (a1={a1/S:.6f}, a_A0={a_A0/S:.6f})", flush=True)
    return a1, a_A0


def verify_thm_int(name, t_max_hi, eb_pts, ab_lo, upper_A0, a_A0, na=240, ns=16, nx=60, NS=60):
    t0 = time.time()
    a_min = min(a_A0, ab_lo)
    third_ceil = cdiv(S, 3)  # > 1/3 => -third_ceil < -1/3; we require ab_lo > -S // 3!
    assert ab_lo > -(S // 3), f"{name}: ab_lo={ab_lo/S:.6f} <= -1/3"
    z0 = eval_x0_zero_band_int(a_min, S, S // 10000)
    min_pos = min(eval_x0_pos_lb_int(a_min, S, max(S // 10000, (S * j) // 40), (S * (j + 1)) // 40) for j in range(39))
    min_ge1 = eval_x0_ge_1_int(a_min, t_max_hi) if t_max_hi > S else min_pos

    upper = build_upper_hull_int(upper_A0 + eb_pts)
    x_cuts = [a_min + ((-a_min) * k) // nx for k in range(nx)] + [0]
    rhos = [hull_rho_upper_int(upper, xl, xh) for xl, xh in zip(x_cuts[:-1], x_cuts[1:])]

    half_h = cdiv(PI_S[1], 2)
    base_u = []
    for ia in range(na):
        al = (half_h * ia) // na
        ah = min(half_h, cdiv(half_h * (ia + 1), na))
        bx = u1_best_x4_lower_int(al, ah)
        if bx <= -(S // 3):
            # smin <= (1/3) / |bx| = S^2 / (3 * (-bx))
            smin = max(0, (S * S) // (3 * (-bx)))
            for ks in range(ns):
                sl = smin + ((S - smin) * ks) // ns
                sh = min(S, smin + cdiv((S - smin) * (ks + 1), ns))
                base_u.append((al, ah, sl, sh))

    min_neg = 10 * S
    n_bad = 0
    arg = None
    for al, ah, sl, sh in base_u:
        c_ah_lo, _ = cos_S(ah, ah)
        _, c_al_hi = cos_S(al, al)
        s_al_lo, _ = sin_S(al, al)
        s_ah_lo, _ = sin_S(ah, ah)
        c_lo = mul_S_lo(sl, mul_S_lo(c_ah_lo, c_ah_lo))
        c_hi = min(S - 1, mul_S_hi(sh, mul_S_hi(c_al_hi, c_al_hi)))
        if c_lo <= 0 or c_hi <= c_lo:
            continue
        c_al_lo, _ = cos_S(al, al)
        rho_lo = mul_S_lo(sl, min(mul_S_lo(c_al_lo, s_al_lo), mul_S_lo(c_ah_lo, s_ah_lo)))
        for jx in range(nx):
            xl, xh = x_cuts[jx], x_cuts[jx + 1]
            alpha_hi = cdiv((S - c_lo) * S, S - xh)
            R_hi = mul_S_hi(alpha_hi, rhos[jx])
            if rho_lo > R_hi and R_hi > 0:
                # (rho_lo + R_hi)^2 / (4 * rho_lo * R_hi) >= 1, scaled by S^2 for exact isqrt!
                num_ar = (rho_lo + R_hi) * (rho_lo + R_hi)
                den_ar = 4 * rho_lo * R_hi
                ar_lo_S2 = (num_ar * S * S) // den_ar
                sq_ar_lo = isqrt_floor(ar_lo_S2)
            else:
                sq_ar_lo = S
            alpha_lo = max(0, ((S - c_hi) * S) // (S - xl))
            lam_lo = min(S, mul_S_lo(sq_ar_lo, alpha_lo))
            v = eval_lb_exact_int(a_min, S, xl, xh, c_lo, c_hi, lam_lo, NS)
            if v <= 0:
                n_bad += 1
            if v < min_neg:
                min_neg = v
                arg = (round(xl / S, 4), round(math.degrees(al / S), 2), round(sl / S, 4))

    ok = (min_neg > 0 and min_pos > 0 and z0 > 0 and min_ge1 > 0 and n_bad == 0)
    print(
        f"  [{'PROVED' if ok else 'FAIL  '}] {name:32s} neg={min_neg/S:+.6f} bad={n_bad:3d} "
        f"pos={min_pos/S:+.6f} ge1={min_ge1/S:+.6f} z0={z0/S:+.6f} aB={ab_lo/S:+.4f} "
        f"dt={time.time()-t0:.1f}s arg={arg}",
        flush=True,
    )
    assert ok, f"{name} FAILED!"
    return ok


def exact_angle_upper(num, den):
    """Exact integer a_hi >= acos(sqrt(num/den)) * S, verified strictly via cos_S."""
    a_est = int(math.ceil(math.acos(math.sqrt(num / den)) * S)) + 2000
    c_lo, _ = cos_S(a_est, a_est)
    assert c_lo > 0 and c_lo * c_lo * den <= num * S * S, f"angle check failed for {num}/{den}"
    return a_est


def main():
    import sys
    use_asym = "--asym" in sys.argv
    t_all = time.time()
    a1, a_A0 = selftest_intervals()
    # R = 19/20 => 1/R = 20/19
    inv1 = cdiv(20 * S, 19)
    inv2 = cdiv(400 * S, 361)
    inv3 = cdiv(8000 * S, 6859)
    inv4 = cdiv(160000 * S, 130321)

    pts_A0, m_A0 = exact_outer_cardioid_int(4, S, 0, n_steps=1800)
    a_A0_use = min(a_A0, m_A0)
    uh_A0 = build_upper_hull_int(pts_A0)

    p1, m1 = exact_outer_cardioid_int(3, inv1, a1, n_steps=1800)
    p2, m2 = exact_outer_cardioid_int(2, inv2, 2 * a1, n_steps=1800)
    verify_thm_int("Thm1: h<=4 (arb V)", S, [], 0, uh_A0, a_A0_use)
    verify_thm_int("Thm2(v1): h=5 x1>=19/20", inv1, p1, m1, uh_A0, a_A0_use)
    verify_thm_int("Thm3(v2): h=6 x1,x2'>=19/20", inv2, p1 + p2, min(m1, m2), uh_A0, a_A0_use)

    if use_asym:
        # Asymmetric peeling: R_1=7/8 for h=7; R_1=R_2=7/8 for h=8 (inner two steps stay 19/20)
        a_875 = exact_angle_upper(7, 8)
        a_95 = exact_angle_upper(19, 20)
        r3_7 = cdiv(8 * 20 * 20 * S, 7 * 19 * 19)
        p3_a, m3_a = exact_outer_cardioid_int(1, r3_7, 2 * a_95 + a_875, n_steps=1800)
        verify_thm_int("Thm4_asym: h7 [7/8,19/20,19/20]", r3_7, p1 + p2 + p3_a, min(m1, m2, m3_a), uh_A0, a_A0_use)

        r3_8 = r3_7
        r4_8 = cdiv(8 * 8 * 20 * 20 * S, 7 * 7 * 19 * 19)
        p3_b, m3_b = exact_outer_cardioid_int(1, r3_8, 2 * a_95 + a_875, n_steps=1800)
        p4_b, m4_b = exact_outer_depth0_int(r4_8, 2 * a_95 + 2 * a_875)
        verify_thm_int("Thm5_asym: h8 [7/8,7/8,19/20,19/20]", r4_8, p1 + p2 + p3_b + p4_b, min(m1, m2, m3_b, m4_b), uh_A0, a_A0_use)
        print(f"ALL 5 ASYM THEOREMS PROVED (ZERO-FLOAT EXACT INTEGER INTERVALS)! total_dt={time.time()-t_all:.1f}s", flush=True)
    else:
        p3, m3 = exact_outer_cardioid_int(1, inv3, 3 * a1, n_steps=1200)
        p4, m4 = exact_outer_depth0_int(inv4, 4 * a1)
        verify_thm_int("Thm4(v3): h=7 x1..x3'>=19/20", inv3, p1 + p2 + p3, min(m1, m2, m3), uh_A0, a_A0_use)
        verify_thm_int("Thm5(v4): h=8 x1..x4'>=19/20", inv4, p1 + p2 + p3 + p4, min(m1, m2, m3, m4), uh_A0, a_A0_use)
        print(f"ALL 5 THEOREMS PROVED (ZERO-FLOAT EXACT INTEGER INTERVALS)! total_dt={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()

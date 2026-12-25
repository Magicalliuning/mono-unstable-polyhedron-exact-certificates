#!/usr/bin/env python3
"""Adaptive multi-ratio 2-apex branch-and-bound box cover for arbitrary-V diam <= 8
templates:
  - h5: m=2, L={0:3, 1:4, 2:3}  (2D box: x1, x2)
  - h6: m=3, L={0:2, 1:3, 2:4, 3:3} (3D box: x1, x2, x3)
  - h7: m=4, L={0:1, 1:2, 2:3, 3:4, 4:3} (4D box: x1, x2, x3, x4)
  - h8: m=5, L={1:1, 2:2, 3:3, 4:4, 5:3} (5D box: x1..x5)

Note: Using use_norm_bound=True gives ||v_i||^2 <= ||v_0||^2, and C_i forces
x_k in [-1, 1] (actually x_1 >= 0 from v_1*(v_1-v_0) <= 0 => ||v_1||^2 <= v_1.v_0 => x_1 >= 0,
though we can cover [-1, 1] directly if cheap or use the exact 1-line lemma x_1 in [0, 1]).
"""
import argparse
import math
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import diam_mr_sdp as dm


def exact_xk_min(k):
    """Exact universal lower bound x_k >= -cos^{k+1}(pi/(k+1)) (rounded down slightly for safety)."""
    if k <= 1:
        return 0.0
    return -(math.cos(math.pi / (k + 1)) ** (k + 1)) - 1e-6


def x2_bounds_from_x1(a, b):
    """Exact universal bounds on x_2 given x_1 in [a, b] in [0, 1] (from ||v_1||^2 <= x_1, v_2*(v_2-v_1)<=0)."""
    a = max(0.0, a)
    b = min(1.0, b)
    if a >= 0.25:
        lo = 0.5 * (a - math.sqrt(a)) - 1e-6
    elif b <= 0.25:
        lo = 0.5 * (b - math.sqrt(b)) - 1e-6
    else:
        lo = -0.125 - 1e-6
    hi = min(1.0, 0.5 * (b + math.sqrt(b)) + 1e-6)
    return lo, hi


def box_is_empty(boxes):
    bmap = {k: (lo, hi) for k, lo, hi in boxes}
    if 1 in bmap and 2 in bmap:
        x1_lo, x1_hi = bmap[1]
        x2_lo, x2_hi = bmap[2]
        req_lo, req_hi = x2_bounds_from_x1(x1_lo, x1_hi)
        if x2_hi < req_lo or x2_lo > req_hi:
            return True, f"x2 outside [{req_lo:.4f},{req_hi:.4f}] from x1 in [{x1_lo:.4f},{x1_hi:.4f}]"
    for k, lo, hi in boxes:
        if hi < exact_xk_min(k):
            return True, f"x{k} < exact min {exact_xk_min(k):.4f}"
    return False, ""


def mem_available_gib():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        return 999.0
    return 999.0


TEMPLATES = {
    "h5": (2, {0: 3, 1: 4, 2: 3}, [((0, 1), [(1, 1)]), ((0, 2), [(1, 1)]), ((0, 1), [(1, 2), (1, 1), (2, 1)]), ((0, 2), [(1, 2), (1, 1), (2, 1)])], [(1, 0.0, 1.0), (2, -0.1251, 1.0)]),
    "h6": (3, {0: 2, 1: 3, 2: 4, 3: 3}, [((0, 2), [(1, 1)]), ((0, 1), [(1, 1)]), ((0, 3), [(1, 1)]), ((0, 2), [(1, 2), (1, 1), (2, 1)]), ((0, 1), [(1, 2), (1, 1), (2, 1)]), ((0, 3), [(1, 2), (1, 1), (2, 1)])], [(1, 0.0, 1.0), (2, -0.1251, 1.0), (3, -0.2501, 1.0)]),
    "h7": (4, {0: 1, 1: 2, 2: 3, 3: 4, 4: 3}, [((0, 2), [(1, 1)]), ((0, 3), [(1, 1)]), ((0, 2), [(1, 2), (1, 1), (2, 1)]), ((0, 3), [(1, 2), (1, 1), (2, 1)]), ((0, 1), [(1, 2), (1, 1), (2, 1)])], [(1, 0.0, 1.0), (2, -0.1251, 1.0), (3, -0.2501, 1.0), (4, -0.3467, 1.0)]),
    "h8": (5, {1: 1, 2: 2, 3: 3, 4: 4, 5: 3}, [((0, 3), [(1, 1)]), ((0, 2), [(1, 1)]), ((0, 3), [(1, 2), (1, 1), (2, 1)]), ((0, 2), [(1, 2), (1, 1), (2, 1)]), ((0, 4), [(1, 2), (1, 1), (2, 1)])], [(1, 0.0, 1.0), (2, -0.1251, 1.0), (3, -0.2501, 1.0), (4, -0.3467, 1.0), (5, -0.4220, 1.0)]),
}


def try_box_worker(job):
    m, L, combos, boxes, use_nb, eps_thresh = job
    empty, reason = box_is_empty(boxes)
    if empty:
        return True, boxes, {"empty": True, "reason": reason, "eps": 1.0, "st": "EMPTY", "dt": 0.0, "n_atoms": 0, "a": -1, "b": -1, "rhos": []}
    # Clamp x2 tightly to exact range from x1 before calling SDP!
    bmap = {k: (lo, hi) for k, lo, hi in boxes}
    sdp_boxes = list(boxes)
    if 1 in bmap and 2 in bmap:
        req_lo, req_hi = x2_bounds_from_x1(bmap[1][0], bmap[1][1])
        idx2 = [i for i, (k, _, _) in enumerate(sdp_boxes) if k == 2][0]
        k2, lo2, hi2 = sdp_boxes[idx2]
        sdp_boxes[idx2] = (k2, max(lo2, req_lo), min(hi2, req_hi))
    t0 = time.time()
    best_eps = -1e9
    for (a, b), rhos in combos:
        st, eps, dt, n_atoms = dm.solve_template_mr_sdp(
            m, L, a, b, rhos, boxes=sdp_boxes, use_norm_bound=use_nb, max_iter=120, verbose=False
        )
        if eps > best_eps:
            best_eps = eps
        if eps > eps_thresh and "Infeasible" not in st and "Solved" in st:
            return True, boxes, {"a": a, "b": b, "rhos": [list(r) for r in rhos], "eps": eps, "st": st, "dt": round(time.time() - t0, 2), "n_atoms": n_atoms, "sdp_boxes": sdp_boxes}
    return False, boxes, {"eps": best_eps, "dt": round(time.time() - t0, 2)}


def split_box(boxes):
    # Prioritize shallow spine indices (x1, x2, ...) weighted so x1/x2 split first!
    def score(i):
        k, lo, hi = boxes[i]
        w = hi - lo
        weight = 2.0 ** max(0, 4 - k)  # k=1 -> 8x, k=2 -> 4x, k=3 -> 2x, k>=4 -> 1x
        return (w * weight, w, -k)
    idx = max(range(len(boxes)), key=score)
    k, lo, hi = boxes[idx]
    mid = round(0.5 * (lo + hi), 6)
    b1 = list(boxes); b1[idx] = (k, lo, mid)
    b2 = list(boxes); b2[idx] = (k, mid, hi)
    return b1, b2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmpl", choices=["h5", "h6", "h7", "h8"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-width", type=float, default=0.05)
    ap.add_argument("--max-boxes", type=int, default=400)
    ap.add_argument("--eps-thresh", type=float, default=1e-4)
    ap.add_argument("--x1-lo", type=float, default=0.0)
    ap.add_argument("--x1-hi", type=float, default=1.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    m, L, combos, root_box = TEMPLATES[args.tmpl]
    root_box = list(root_box)
    root_box[0] = (1, args.x1_lo, args.x1_hi)
    out_path = args.out or f"cover_{args.tmpl}.json"
    print(f"=== COVER {args.tmpl} m={m} L={L} root={root_box} workers={args.workers} min_w={args.min_width} ===", flush=True)

    # First try unboxed only if full range!
    if args.x1_lo == 0.0 and args.x1_hi == 1.0:
        ok, _, info = try_box_worker((m, L, combos, [], True, args.eps_thresh))
        if ok:
            print(f"  UNBOXED CERTIFIED! {info}", flush=True)
            with open(out_path, "w") as f:
                json.dump({"tmpl": args.tmpl, "certified": [{"boxes": [], **info}], "gaps": []}, f, indent=2)
            return

    stack = [root_box]
    certified = []
    gaps = []
    inflight = {}
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        while stack or inflight:
            while stack and len(inflight) < args.workers and len(certified) + len(gaps) + len(inflight) < args.max_boxes:
                if mem_available_gib() < 12.0:
                    print(f"  [PAUSE] MemAvailable={mem_available_gib():.2f}G < 12G", flush=True)
                    time.sleep(15)
                    break
                bx = stack.pop()
                fut = ex.submit(try_box_worker, (m, L, combos, bx, True, args.eps_thresh))
                inflight[fut] = bx
            if not inflight:
                break
            for fut in as_completed(list(inflight.keys())):
                bx = inflight.pop(fut)
                ok, _, info = fut.result()
                if ok:
                    certified.append({"boxes": bx, **info})
                    print(
                        f"  OK  [{len(certified):3d} ok / {len(gaps):2d} gap / {len(stack):3d} q] "
                        f"box={[(k, round(a,3), round(b,3)) for k,a,b in bx]} ({info['a']},{info['b']}) "
                        f"r={info['rhos']} eps={info['eps']:+.3e} dt={info['dt']:.1f}s",
                        flush=True,
                    )
                else:
                    max_w = max(b - a for _, a, b in bx)
                    if max_w <= args.min_width or len(certified) + len(gaps) + len(stack) + len(inflight) >= args.max_boxes:
                        gaps.append({"boxes": bx, **info})
                        print(
                            f"  GAP [{len(certified):3d} ok / {len(gaps):2d} gap / {len(stack):3d} q] "
                            f"box={[(k, round(a,3), round(b,3)) for k,a,b in bx]} best_eps={info['eps']:+.3e} dt={info['dt']:.1f}s",
                            flush=True,
                        )
                    else:
                        b1, b2 = split_box(bx)
                        stack.append(b2)
                        stack.append(b1)
                        print(
                            f"  SPL box={[(k, round(a,3), round(b,3)) for k,a,b in bx]} best_eps={info['eps']:+.3e} -> 2 children (q={len(stack)})",
                            flush=True,
                        )
                with open(out_path, "w") as f:
                    json.dump({"tmpl": args.tmpl, "certified": certified, "gaps": gaps, "pending": stack}, f, indent=2)
                break

    print(f"DONE {args.tmpl}: certified={len(certified)} gaps={len(gaps)} pending={len(stack)} total_dt={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

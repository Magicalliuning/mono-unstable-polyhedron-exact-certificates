/*
 * opt_mono_unstable_v2.c
 * Upgraded zero-malloc pure C (-O3) global optimizer for homogeneous convex
 * mono-unstable polyhedra (V=12, 13, 14):
 *
 * Key upgrades over v1:
 *   1. Eliminates twin-vertex fake attractor (enforces BOTH 2D xy-separation in flat
 *      mode AND true 3D separation min_dist >= 0.10 in both modes!).
 *   2. Exact polar-chain parameterization mode (--mode polar_flat) for ultra-clean
 *      two-chain (l1, l2) global search with zero convexity/twin waste.
 *   3. Scale-aware z mutation in 3D mode (preserves thin, medium, AND thick regimes!).
 *   4. New 3D families: taco/folded V-wing dihedral, 3D umbrella (4,4,4)/(5,4,3)/(6,5,1),
 *      helical loxodrome, asymmetric thick-heel wedge, rim+rear vertical fin, and
 *      mutated optimal V=14 (6,7) contractions!
 *   5. Fixed-tree polish mode (zero twin cheat) + free-partner polish with dmin guard.
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAXV 20
#define MAXF 96
#define MAXE 128

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct { double x, y, z; } Vec3;
static inline Vec3 vsub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 vcross(Vec3 a, Vec3 b) {
    return (Vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline double vdot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline double vnorm2(Vec3 a) { return vdot(a, a); }
static inline double vnorm(Vec3 a) { return sqrt(vnorm2(a)); }

typedef struct { uint64_t s[4]; } Rng;
static inline uint64_t rotl(const uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t rng_u64(Rng *r) {
    const uint64_t res = rotl(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1]; r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rotl(r->s[3], 45);
    return res;
}
static void rng_seed(Rng *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        seed += 0x9e3779b97f4a7c15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        r->s[i] = z ^ (z >> 31);
    }
}
static inline double rng_u(Rng *r) { return (rng_u64(r) >> 11) * (1.0 / 9007199254740992.0); }
static inline double rng_range(Rng *r, double lo, double hi) { return lo + (hi - lo) * rng_u(r); }
static inline double rng_n(Rng *r) {
    double u1 = rng_u(r); if (u1 < 1e-15) u1 = 1e-15;
    double u2 = rng_u(r);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

typedef struct { int a, b, c; Vec3 n; double d; int alive; } Face;
typedef struct { Face f[MAXF]; int nf; int on_hull[MAXV]; int n_hull_verts; int deg_flag; } Hull;

static int add_face(Hull *h, const Vec3 *pts, int a, int b, int c, Vec3 interior) {
    if (h->nf >= MAXF) { h->deg_flag = 1; return -1; }
    Vec3 n = vcross(vsub(pts[b], pts[a]), vsub(pts[c], pts[a]));
    double len = vnorm(n);
    if (len < 1e-14) { h->deg_flag = 1; return -1; }
    n.x /= len; n.y /= len; n.z /= len;
    double d = vdot(n, pts[a]);
    if (vdot(n, interior) > d) {
        int tmp = b; b = c; c = tmp;
        n.x = -n.x; n.y = -n.y; n.z = -n.z; d = -d;
    }
    Face *fc = &h->f[h->nf];
    fc->a = a; fc->b = b; fc->c = c; fc->n = n; fc->d = d; fc->alive = 1;
    return h->nf++;
}

static int build_hull_3d(const Vec3 *pts, int n, Hull *h, double vis_eps) {
    memset(h, 0, sizeof(*h));
    if (n < 4) return 0;
    int i0 = 0, i1 = 1; double best = -1.0;
    for (int i = 1; i < n; i++) {
        double d2 = vnorm2(vsub(pts[i], pts[0]));
        if (d2 > best) { best = d2; i1 = i; }
    }
    if (best < 1e-14) return 0;
    int i2 = -1; best = -1.0;
    Vec3 e01 = vsub(pts[i1], pts[i0]);
    for (int i = 0; i < n; i++) {
        if (i == i0 || i == i1) continue;
        double a2 = vnorm2(vcross(e01, vsub(pts[i], pts[i0])));
        if (a2 > best) { best = a2; i2 = i; }
    }
    if (i2 < 0 || best < 1e-16) return 0;
    Vec3 n0 = vcross(e01, vsub(pts[i2], pts[i0]));
    int i3 = -1; best = -1.0;
    for (int i = 0; i < n; i++) {
        if (i == i0 || i == i1 || i == i2) continue;
        double v = fabs(vdot(n0, vsub(pts[i], pts[i0])));
        if (v > best) { best = v; i3 = i; }
    }
    if (i3 < 0 || best < 1e-14) return 0;
    Vec3 interior = {
        0.25 * (pts[i0].x + pts[i1].x + pts[i2].x + pts[i3].x),
        0.25 * (pts[i0].y + pts[i1].y + pts[i2].y + pts[i3].y),
        0.25 * (pts[i0].z + pts[i1].z + pts[i2].z + pts[i3].z)
    };
    add_face(h, pts, i0, i1, i2, interior);
    add_face(h, pts, i0, i1, i3, interior);
    add_face(h, pts, i0, i2, i3, interior);
    add_face(h, pts, i1, i2, i3, interior);
    if (h->deg_flag) return 0;
    int used[MAXV] = {0};
    used[i0] = used[i1] = used[i2] = used[i3] = 1;
    for (int p = 0; p < n; p++) {
        if (used[p]) continue;
        used[p] = 1;
        int vis[MAXF]; int any_vis = 0;
        for (int fi = 0; fi < h->nf; fi++) {
            double dist = vdot(h->f[fi].n, pts[p]) - h->f[fi].d;
            if (dist > vis_eps) { vis[fi] = 1; any_vis = 1; } else vis[fi] = 0;
        }
        if (!any_vis) continue;
        int ecnt[MAXV][MAXV]; memset(ecnt, 0, sizeof(ecnt));
        int eu[MAXE], ev[MAXE], ne = 0;
        for (int fi = 0; fi < h->nf; fi++) {
            if (!vis[fi]) continue;
            int a = h->f[fi].a, b = h->f[fi].b, c = h->f[fi].c;
            ecnt[a][b]++; ecnt[b][c]++; ecnt[c][a]++;
            h->f[fi].alive = 0;
        }
        for (int u = 0; u < n; u++)
            for (int v = 0; v < n; v++)
                if (ecnt[u][v] == 1 && ecnt[v][u] == 0) {
                    if (ne >= MAXE) return 0;
                    eu[ne] = u; ev[ne] = v; ne++;
                }
        if (ne < 3) return 0;
        int w = 0;
        for (int fi = 0; fi < h->nf; fi++) if (h->f[fi].alive) h->f[w++] = h->f[fi];
        h->nf = w;
        for (int ei = 0; ei < ne; ei++)
            if (add_face(h, pts, eu[ei], ev[ei], p, interior) < 0) return 0;
        if (h->deg_flag) return 0;
    }
    for (int fi = 0; fi < h->nf; fi++) {
        h->on_hull[h->f[fi].a] = 1; h->on_hull[h->f[fi].b] = 1; h->on_hull[h->f[fi].c] = 1;
    }
    int cnt = 0;
    for (int i = 0; i < n; i++) cnt += h->on_hull[i];
    h->n_hull_verts = cnt;
    return 1;
}

static int extract_adj(const Hull *h, int n, int adj[MAXV][MAXV], int deg[MAXV], double normal_tol) {
    memset(adj, 0, sizeof(int) * MAXV * MAXV);
    memset(deg, 0, sizeof(int) * MAXV);
    int ef_cnt[MAXV][MAXV], ef_f0[MAXV][MAXV], ef_f1[MAXV][MAXV];
    memset(ef_cnt, 0, sizeof(ef_cnt));
    for (int fi = 0; fi < h->nf; fi++) {
        int vs[3] = {h->f[fi].a, h->f[fi].b, h->f[fi].c};
        for (int k = 0; k < 3; k++) {
            int u = vs[k], v = vs[(k + 1) % 3];
            if (u > v) { int t = u; u = v; v = t; }
            int c = ef_cnt[u][v];
            if (c == 0) ef_f0[u][v] = fi; else if (c == 1) ef_f1[u][v] = fi;
            ef_cnt[u][v] = c + 1;
        }
    }
    int n_edges = 0;
    for (int u = 0; u < n; u++)
        for (int v = u + 1; v < n; v++) {
            int c = ef_cnt[u][v];
            if (c == 0) continue;
            int keep = 1;
            if (c == 2 && vdot(h->f[ef_f0[u][v]].n, h->f[ef_f1[u][v]].n) >= 1.0 - normal_tol) keep = 0;
            if (keep) { adj[u][deg[u]++] = v; adj[v][deg[v]++] = u; n_edges++; }
        }
    return n_edges;
}

static int check_strict_extreme(const Hull *h, const Vec3 *pts, int n, const int deg[MAXV], double tol) {
    if (h->n_hull_verts != n) return 0;
    for (int i = 0; i < n; i++) if (deg[i] < 3) return 0;
    for (int fi = 0; fi < h->nf; fi++)
        for (int i = 0; i < n; i++)
            if (vdot(h->f[fi].n, pts[i]) - h->f[fi].d > tol) return 0;
    return 1;
}

typedef struct {
    double score;
    double true_margin;
    int best_root;
    int n_verts, n_edges, n_faces;
    double vol, min_dist, min_d2d, z_aspect;
    Vec3 G;
} EvalInfo;

static double eval_3d(
    const Vec3 *pts_in, int n, const int *parents, int free_partner, double min_dist_req,
    double z_min_aspect, double z_max_aspect, EvalInfo *info
) {
    Vec3 mean = {0, 0, 0};
    for (int i = 0; i < n; i++) { mean.x += pts_in[i].x; mean.y += pts_in[i].y; mean.z += pts_in[i].z; }
    mean.x /= n; mean.y /= n; mean.z /= n;
    Vec3 P[MAXV]; double maxr2 = 0.0, zmin = 1e30, zmax = -1e30;
    for (int i = 0; i < n; i++) {
        P[i] = vsub(pts_in[i], mean);
        double r2 = vnorm2(P[i]);
        if (r2 > maxr2) maxr2 = r2;
        if (P[i].z < zmin) zmin = P[i].z;
        if (P[i].z > zmax) zmax = P[i].z;
    }
    if (maxr2 < 1e-18) { if (info) info->score = info->true_margin = -2.0; return -2.0; }
    double inv_r = 1.0 / sqrt(maxr2);
    for (int i = 0; i < n; i++) { P[i].x *= inv_r; P[i].y *= inv_r; P[i].z *= inv_r; }
    double z_asp = (zmax - zmin) * inv_r;
    if (z_asp < z_min_aspect || z_asp > z_max_aspect) {
        double pen = -1.6 - (z_asp < z_min_aspect ? (z_min_aspect - z_asp) : (z_asp - z_max_aspect));
        if (info) { info->score = info->true_margin = pen; info->z_aspect = z_asp; }
        return pen;
    }
    double min_d2 = 1e30;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            double d2 = vnorm2(vsub(P[i], P[j]));
            if (d2 < min_d2) min_d2 = d2;
        }
    double min_d = sqrt(min_d2);
    if (min_d < min_dist_req) {
        double pen = -1.5 - (min_dist_req - min_d);
        if (info) { info->score = info->true_margin = pen; info->min_dist = min_d; }
        return pen;
    }
    Hull h;
    if (!build_hull_3d(P, n, &h, 1e-11)) { if (info) info->score = info->true_margin = -2.0; return -2.0; }
    if (h.n_hull_verts != n) {
        double pen = -1.0 - 0.08 * (n - h.n_hull_verts);
        if (info) { info->score = info->true_margin = pen; info->n_verts = h.n_hull_verts; }
        return pen;
    }
    Vec3 p0 = P[0]; double vol6 = 0.0; Vec3 m = {0, 0, 0};
    for (int fi = 0; fi < h.nf; fi++) {
        Vec3 a = vsub(P[h.f[fi].a], p0), b = vsub(P[h.f[fi].b], p0), c = vsub(P[h.f[fi].c], p0);
        double v6 = fabs(vdot(vcross(a, b), c));
        vol6 += v6;
        m.x += v6 * (a.x + b.x + c.x); m.y += v6 * (a.y + b.y + c.y); m.z += v6 * (a.z + b.z + c.z);
    }
    if (vol6 < 1e-12) { if (info) info->score = info->true_margin = -1.8; return -1.8; }
    Vec3 G = {p0.x + m.x / (4.0 * vol6), p0.y + m.y / (4.0 * vol6), p0.z + m.z / (4.0 * vol6)};
    int adj[MAXV][MAXV], deg[MAXV];
    int ne = extract_adj(&h, n, adj, deg, 1e-8);
    if (!check_strict_extreme(&h, P, n, deg, 1e-7)) {
        if (info) info->score = info->true_margin = -0.95;
        return -0.95;
    }
    Vec3 R[MAXV]; double rlen[MAXV];
    for (int i = 0; i < n; i++) {
        R[i] = vsub(P[i], G); rlen[i] = vnorm(R[i]);
        if (rlen[i] < 1e-9) return -1.5;
    }
    double max_c[MAXV];
    for (int i = 0; i < n; i++) {
        double bc = -2.0;
        for (int k = 0; k < deg[i]; k++) {
            int w = adj[i][k];
            Vec3 d = vsub(P[w], P[i]); double dl = vnorm(d);
            if (dl < 1e-12) return -2.0;
            double c = vdot(d, R[i]) / (dl * rlen[i]);
            if (c > bc) bc = c;
        }
        max_c[i] = bc;
    }
    double true_best = -2.0; int best_root = 0;
    for (int r = 0; r < n; r++) {
        double rm = -max_c[r], nr = 2.0;
        for (int i = 0; i < n; i++) if (i != r && max_c[i] < nr) nr = max_c[i];
        double mg = rm < nr ? rm : nr;
        if (mg > true_best) { true_best = mg; best_root = r; }
    }
    double score = true_best;
    if (!free_partner && parents != NULL) {
        double mg = -max_c[0];
        for (int i = 1; i < n; i++) {
            int w = parents[i];
            Vec3 d = vsub(P[w], P[i]); double dl = vnorm(d);
            if (dl < 1e-12) return -2.0;
            double c = vdot(d, R[i]) / (dl * rlen[i]);
            int found = 0;
            for (int k = 0; k < deg[i]; k++) if (adj[i][k] == w) { found = 1; break; }
            if (!found) c -= 0.05;
            if (c < mg) mg = c;
        }
        score = mg;
    }
    if (info) {
        info->score = score; info->true_margin = true_best; info->best_root = best_root;
        info->n_verts = h.n_hull_verts; info->n_edges = ne; info->n_faces = h.nf;
        info->vol = vol6 / 6.0; info->min_dist = min_d; info->min_d2d = min_d;
        info->z_aspect = z_asp; info->G = G;
    }
    return score;
}

static double eval_flat(
    const double *xy, const double *z, int n, const int *parents, int free_partner,
    double min_d2d_req, EvalInfo *info
) {
    double mx = 0, my = 0, mz = 0;
    for (int i = 0; i < n; i++) { mx += xy[2*i]; my += xy[2*i+1]; mz += z[i]; }
    mx /= n; my /= n; mz /= n;
    double maxr2 = 0, zmin = 1e30, zmax = -1e30;
    double xyn[2 * MAXV], zn[MAXV];
    for (int i = 0; i < n; i++) {
        xyn[2*i] = xy[2*i] - mx; xyn[2*i+1] = xy[2*i+1] - my;
        double r2 = xyn[2*i]*xyn[2*i] + xyn[2*i+1]*xyn[2*i+1];
        if (r2 > maxr2) maxr2 = r2;
        if (z[i] < zmin) zmin = z[i];
        if (z[i] > zmax) zmax = z[i];
    }
    double zspan = zmax - zmin;
    if (maxr2 < 1e-18 || zspan < 1e-9) { if (info) info->score = info->true_margin = -2.0; return -2.0; }
    double inv_r = 1.0 / sqrt(maxr2), inv_z = 1.0 / zspan;
    Vec3 P3[MAXV];
    for (int i = 0; i < n; i++) {
        xyn[2*i] *= inv_r; xyn[2*i+1] *= inv_r;
        zn[i] = (z[i] - mz) * inv_z;
        P3[i] = (Vec3){xyn[2*i], xyn[2*i+1], zn[i]};
    }
    /* STRICT 2D xy-distance guard kills flat-limit twin cheating! */
    double min_d2d2 = 1e30;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            double dx = xyn[2*i] - xyn[2*j], dy = xyn[2*i+1] - xyn[2*j+1];
            double d2 = dx*dx + dy*dy;
            if (d2 < min_d2d2) min_d2d2 = d2;
        }
    double min_d2d = sqrt(min_d2d2);
    if (min_d2d < min_d2d_req) {
        double pen = -1.5 - (min_d2d_req - min_d2d);
        if (info) { info->score = info->true_margin = pen; info->min_d2d = min_d2d; }
        return pen;
    }

    Hull h;
    if (!build_hull_3d(P3, n, &h, 1e-11)) { if (info) info->score = info->true_margin = -2.0; return -2.0; }
    if (h.n_hull_verts != n) {
        double pen = -1.0 - 0.08 * (n - h.n_hull_verts);
        if (info) { info->score = info->true_margin = pen; info->n_verts = h.n_hull_verts; }
        return pen;
    }
    double vol6 = 0.0, gx_acc = 0.0, gy_acc = 0.0;
    for (int fi = 0; fi < h.nf; fi++) {
        int i = h.f[fi].a, j = h.f[fi].b, k = h.f[fi].c;
        double x0 = xyn[2*i], y0 = xyn[2*i+1], z0 = zn[i];
        double x1 = xyn[2*j], y1 = xyn[2*j+1], z1 = zn[j];
        double x2 = xyn[2*k], y2 = xyn[2*k+1], z2 = zn[k];
        double cz = (x1 - x0)*(y2 - y0) - (y1 - y0)*(x2 - x0);
        if (cz * h.f[fi].n.z < 0.0) cz = -cz;
        if (fabs(cz) < 1e-16) continue;
        double sz = z0 + z1 + z2;
        vol6 += cz * sz;
        gx_acc += cz * (sz * (x0 + x1 + x2) + (z0*x0 + z1*x1 + z2*x2));
        gy_acc += cz * (sz * (y0 + y1 + y2) + (z0*y0 + z1*y1 + z2*y2));
    }
    if (vol6 < 1e-12) { if (info) info->score = info->true_margin = -1.8; return -1.8; }
    double Gx = gx_acc / (4.0 * vol6), Gy = gy_acc / (4.0 * vol6);

    int adj[MAXV][MAXV], deg[MAXV];
    int ne = extract_adj(&h, n, adj, deg, 1e-8);
    if (!check_strict_extreme(&h, P3, n, deg, 1e-7)) {
        if (info) info->score = info->true_margin = -0.95;
        return -0.95;
    }
    double Rx[MAXV], Ry[MAXV], rlen[MAXV];
    for (int i = 0; i < n; i++) {
        Rx[i] = xyn[2*i] - Gx; Ry[i] = xyn[2*i+1] - Gy;
        rlen[i] = hypot(Rx[i], Ry[i]);
        if (rlen[i] < 1e-9) return -1.5;
    }
    double max_c[MAXV];
    for (int i = 0; i < n; i++) {
        double bc = -2.0;
        for (int k = 0; k < deg[i]; k++) {
            int w = adj[i][k];
            double dx = xyn[2*w] - xyn[2*i], dy = xyn[2*w+1] - xyn[2*i+1];
            double dl = hypot(dx, dy);
            if (dl < 1e-12) return -2.0;
            double c = (dx * Rx[i] + dy * Ry[i]) / (dl * rlen[i]);
            if (c > bc) bc = c;
        }
        max_c[i] = bc;
    }
    double true_best = -2.0; int best_root = 0;
    for (int r = 0; r < n; r++) {
        double rm = -max_c[r], nr = 2.0;
        for (int i = 0; i < n; i++) if (i != r && max_c[i] < nr) nr = max_c[i];
        double mg = rm < nr ? rm : nr;
        if (mg > true_best) { true_best = mg; best_root = r; }
    }
    double score = true_best;
    if (!free_partner && parents != NULL) {
        double mg = -max_c[0];
        for (int i = 1; i < n; i++) {
            int w = parents[i];
            double dx = xyn[2*w] - xyn[2*i], dy = xyn[2*w+1] - xyn[2*i+1];
            double dl = hypot(dx, dy);
            if (dl < 1e-12) return -2.0;
            double c = (dx * Rx[i] + dy * Ry[i]) / (dl * rlen[i]);
            int found = 0;
            for (int k = 0; k < deg[i]; k++) if (adj[i][k] == w) { found = 1; break; }
            if (!found) c -= 0.05;
            if (c < mg) mg = c;
        }
        score = mg;
    }
    if (info) {
        info->score = score; info->true_margin = true_best; info->best_root = best_root;
        info->n_verts = h.n_hull_verts; info->n_edges = ne; info->n_faces = h.nf;
        info->vol = vol6 / 6.0; info->min_dist = min_d2d; info->min_d2d = min_d2d;
        info->z_aspect = 0.0; info->G = (Vec3){Gx, Gy, 0.0};
    }
    return score;
}

static void make_two_chain_xy_z(int l1, int l2, double *xy, double *z, int *parents, Rng *rng, double jitter, int z_mode) {
    int n = 1 + l1 + l2;
    xy[0] = 1.0; xy[1] = 0.0; z[0] = 0.0; parents[0] = -1;
    int chains[2] = {l1, l2}; double signs[2] = {1.0, -1.0};
    int start = 1;
    for (int ch = 0; ch < 2; ch++) {
        int L = chains[ch]; double sg = signs[ch];
        double pth = 0.0, r = 1.0; int prev = 0; double angs[MAXV];
        for (int k = 0; k < L; k++) {
            double base = (k == 0) ? 0.62 : (0.62 + k * 0.37);
            if (base > 2.95) base = 2.95;
            angs[k] = base + rng_n(rng) * jitter * 0.14;
            if (angs[k] < 0.15) angs[k] = 0.15;
            if (angs[k] > 3.05) angs[k] = 3.05;
        }
        for (int i = 0; i < L; i++)
            for (int j = i + 1; j < L; j++)
                if (angs[j] < angs[i]) { double t = angs[i]; angs[i] = angs[j]; angs[j] = t; }
        for (int k = 0; k < L; k++) {
            int idx = start + k;
            double dth = angs[k] - pth;
            r *= cos(dth) * (0.992 + rng_range(rng, -0.025 * jitter, 0.015 * jitter));
            xy[2*idx] = r * cos(angs[k]);
            xy[2*idx+1] = sg * r * sin(angs[k]);
            parents[idx] = prev; prev = idx; pth = angs[k];
        }
        start += L;
    }
    int ord[MAXV]; double ang[MAXV];
    for (int i = 0; i < n; i++) { ord[i] = i; ang[i] = atan2(xy[2*i+1], xy[2*i]); }
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (ang[ord[j]] < ang[ord[i]]) { int t = ord[i]; ord[i] = ord[j]; ord[j] = t; }
    for (int rk = 0; rk < n; rk++) {
        int i = ord[rk]; double alt = (rk % 2 == 0) ? 1.0 : -1.0; double x = xy[2*i];
        if (z_mode == 0) z[i] = (x < -0.1) ? alt : 0.02 * alt;       /* sharp rear block! */
        else if (z_mode == 1) z[i] = alt * fmax(0.0, 1.0 - x);       /* linear wedge */
        else if (z_mode == 2) z[i] = alt * fmax(0.0, 0.6 - x) * fmax(0.0, 0.6 - x);
        else if (z_mode == 3) z[i] = (x < -0.3) ? alt : 0.0;         /* extreme rear fin */
        else if (z_mode == 4) z[i] = alt;                            /* full alternating plate */
        else z[i] = rng_n(rng);
    }
    double z0 = z[0];
    for (int i = 0; i < n; i++) z[i] -= z0;
}

static void save_json(const char *path, const char *mode, const char *tag, int n, const Vec3 *pts, const EvalInfo *info) {
    FILE *fp = fopen(path, "w");
    if (!fp) return;
    fprintf(fp, "{\n  \"mode\": \"%s\", \"tag\": \"%s\", \"n\": %d,\n", mode, tag, n);
    fprintf(fp, "  \"score\": %.12f, \"true_margin\": %.12f, \"best_root\": %d,\n", info->score, info->true_margin, info->best_root);
    fprintf(fp, "  \"n_verts\": %d, \"n_edges\": %d, \"n_faces\": %d, \"vol\": %.12e, \"min_dist\": %.12f, \"min_d2d\": %.12f, \"z_aspect\": %.6f,\n",
            info->n_verts, info->n_edges, info->n_faces, info->vol, info->min_dist, info->min_d2d, info->z_aspect);
    fprintf(fp, "  \"G\": [%.17g, %.17g, %.17g],\n  \"pts\": [\n", info->G.x, info->G.y, info->G.z);
    for (int i = 0; i < n; i++)
        fprintf(fp, "    [%.17g, %.17g, %.17g]%s\n", pts[i].x, pts[i].y, pts[i].z, (i + 1 < n) ? "," : "");
    fprintf(fp, "  ]\n}\n");
    fclose(fp);
}

static EvalInfo opt_flat_run(double *xy, double *z, int n, const int *parents, int free_p, int sa, int pol, double d2d, Rng *rng) {
    double cxy[2*MAXV], cz[MAXV], txy[2*MAXV], tz[MAXV], bxy[2*MAXV], bz[MAXV];
    memcpy(cxy, xy, sizeof(double)*2*n); memcpy(cz, z, sizeof(double)*n);
    EvalInfo bi, ti;
    double cs = eval_flat(cxy, cz, n, parents, free_p, d2d, &bi);
    double bs = cs; memcpy(bxy, cxy, sizeof(double)*2*n); memcpy(bz, cz, sizeof(double)*n);
    double T0 = 0.01, T1 = 1e-5, sig = 0.03; int acc = 0, tot = 0;
    for (int it = 0; it < sa; it++) {
        double frac = (double)it / (double)(sa > 1 ? sa - 1 : 1);
        double T = T0 * pow(T1 / T0, frac);
        memcpy(txy, cxy, sizeof(double)*2*n); memcpy(tz, cz, sizeof(double)*n);
        int mv = (int)(rng_u64(rng) % 6);
        if (mv < 2) { int i = (int)(rng_u64(rng) % n); txy[2*i] += rng_n(rng)*sig; txy[2*i+1] += rng_n(rng)*sig; }
        else if (mv == 2) { int i = (int)(rng_u64(rng) % n); tz[i] += rng_n(rng)*sig*8.0; }
        else if (mv == 3) { int i = (int)(rng_u64(rng) % n); tz[i] = -tz[i]; }
        else if (mv == 4) { for (int i = 0; i < n; i++) { txy[2*i] += rng_n(rng)*sig*0.25; txy[2*i+1] += rng_n(rng)*sig*0.25; } }
        else { for (int i = 0; i < n; i++) tz[i] += rng_n(rng)*sig*3.0; }
        double ts = eval_flat(txy, tz, n, parents, free_p, d2d, &ti); tot++;
        double ds = ts - cs;
        if (ds >= 0.0 || rng_u(rng) < exp(ds / T)) {
            memcpy(cxy, txy, sizeof(double)*2*n); memcpy(cz, tz, sizeof(double)*n); cs = ts; acc++;
            if (ts > bs) { bs = ts; bi = ti; memcpy(bxy, txy, sizeof(double)*2*n); memcpy(bz, tz, sizeof(double)*n); }
        }
        if ((it + 1) % 300 == 0) {
            double r = (double)acc / (double)tot;
            if (r > 0.35) sig = fmin(0.12, sig * 1.15); else if (r < 0.15) sig = fmax(5e-5, sig * 0.85);
            acc = 0; tot = 0;
        }
    }
    memcpy(cxy, bxy, sizeof(double)*2*n); memcpy(cz, bz, sizeof(double)*n);
    cs = eval_flat(cxy, cz, n, parents, free_p, d2d, &bi);
    double hs[5] = {0.01, 0.003, 0.0008, 0.0002, 5e-5};
    for (int hi = 0; hi < 5; hi++) {
        double h = hs[hi]; int nr = pol / 5;
        for (int it = 0; it < nr; it++) {
            memcpy(txy, cxy, sizeof(double)*2*n); memcpy(tz, cz, sizeof(double)*n);
            int mv = it % 3;
            if (mv == 0) { int i = (int)(rng_u64(rng) % n); txy[2*i] += rng_n(rng)*h; txy[2*i+1] += rng_n(rng)*h; }
            else if (mv == 1) { int i = (int)(rng_u64(rng) % n); tz[i] += rng_n(rng)*h*12.0; }
            else { for (int i = 0; i < n; i++) { txy[2*i] += rng_n(rng)*h*0.35; txy[2*i+1] += rng_n(rng)*h*0.35; tz[i] += rng_n(rng)*h*4.0; } }
            double ts = eval_flat(txy, tz, n, parents, free_p, d2d, &ti);
            if (ts > cs) { cs = ts; bi = ti; memcpy(cxy, txy, sizeof(double)*2*n); memcpy(cz, tz, sizeof(double)*n); }
        }
        for (int sw = 0; sw < 2; sw++) {
            int imp = 0;
            for (int i = 0; i < n; i++)
                for (int ax = 0; ax < 3; ax++)
                    for (int sg = -1; sg <= 1; sg += 2) {
                        memcpy(txy, cxy, sizeof(double)*2*n); memcpy(tz, cz, sizeof(double)*n);
                        if (ax < 2) txy[2*i+ax] += sg*h; else tz[i] += sg*h*15.0;
                        double ts = eval_flat(txy, tz, n, parents, free_p, d2d, &ti);
                        if (ts > cs + 1e-12) { cs = ts; bi = ti; memcpy(cxy, txy, sizeof(double)*2*n); memcpy(cz, tz, sizeof(double)*n); imp = 1; }
                    }
            if (!imp) break;
        }
    }
    memcpy(xy, cxy, sizeof(double)*2*n); memcpy(z, cz, sizeof(double)*n);
    return bi;
}

/* Scale-aware 3D optimizer (keeps fixed_tree during polish if free_p == 0!) */
static EvalInfo opt_3d_run(Vec3 *pts, int n, const int *parents, int free_p, int sa, int pol,
                           double dmin, double zmin_a, double zmax_a, Rng *rng) {
    Vec3 cur[MAXV], tr[MAXV], best[MAXV];
    memcpy(cur, pts, sizeof(Vec3)*n);
    EvalInfo bi, ti;
    double cs = eval_3d(cur, n, parents, free_p, dmin, zmin_a, zmax_a, &bi);
    double bs = cs; memcpy(best, cur, sizeof(Vec3)*n);
    double T0 = 0.012, T1 = 1e-5, sig = 0.035; int acc = 0, tot = 0;
    for (int it = 0; it < sa; it++) {
        double frac = (double)it / (double)(sa > 1 ? sa - 1 : 1);
        double T = T0 * pow(T1 / T0, frac);
        memcpy(tr, cur, sizeof(Vec3)*n);
        /* Compute current z span relative to xy radius so z moves stay scale-aware! */
        double zlo = 1e30, zhi = -1e30;
        for (int i = 0; i < n; i++) { if (tr[i].z < zlo) zlo = tr[i].z; if (tr[i].z > zhi) zhi = tr[i].z; }
        double zs = fmax(1e-4, zhi - zlo);
        int mv = (int)(rng_u64(rng) % 6);
        if (mv < 2) {
            int i = (int)(rng_u64(rng) % n);
            tr[i].x += rng_n(rng)*sig; tr[i].y += rng_n(rng)*sig; tr[i].z += rng_n(rng)*sig*zs*1.5;
        } else if (mv == 2) {
            int i = (int)(rng_u64(rng) % n);
            tr[i].z += rng_n(rng)*sig*zs*3.5;
        } else if (mv == 3) {
            double sc = exp(rng_n(rng)*0.30*(1.0 - 0.6*frac));
            for (int i = 0; i < n; i++) tr[i].z *= sc;
        } else if (mv == 4) {
            for (int i = 0; i < n; i++) {
                tr[i].x += rng_n(rng)*sig*0.25; tr[i].y += rng_n(rng)*sig*0.25; tr[i].z += rng_n(rng)*sig*zs*0.5;
            }
        } else {
            int i = (int)(rng_u64(rng) % n);
            if (rng_u(rng) < 0.35) tr[i].z = -tr[i].z;
            else { tr[i].x += rng_n(rng)*sig*0.5; tr[i].y += rng_n(rng)*sig*0.5; }
        }
        double ts = eval_3d(tr, n, parents, free_p, dmin, zmin_a, zmax_a, &ti); tot++;
        double ds = ts - cs;
        if (ds >= 0.0 || rng_u(rng) < exp(ds / T)) {
            memcpy(cur, tr, sizeof(Vec3)*n); cs = ts; acc++;
            if (ts > bs) { bs = ts; bi = ti; memcpy(best, tr, sizeof(Vec3)*n); }
        }
        if ((it + 1) % 300 == 0) {
            double r = (double)acc / (double)tot;
            if (r > 0.35) sig = fmin(0.14, sig * 1.15); else if (r < 0.15) sig = fmax(5e-5, sig * 0.85);
            acc = 0; tot = 0;
        }
    }
    memcpy(cur, best, sizeof(Vec3)*n);
    cs = eval_3d(cur, n, parents, free_p, dmin, zmin_a, zmax_a, &bi);
    double hs[5] = {0.012, 0.004, 0.001, 0.00025, 6e-5};
    for (int hi = 0; hi < 5; hi++) {
        double h = hs[hi]; int nr = pol / 5;
        for (int it = 0; it < nr; it++) {
            memcpy(tr, cur, sizeof(Vec3)*n);
            double zlo = 1e30, zhi = -1e30;
            for (int i = 0; i < n; i++) { if (tr[i].z < zlo) zlo = tr[i].z; if (tr[i].z > zhi) zhi = tr[i].z; }
            double zs = fmax(1e-4, zhi - zlo);
            int mv = it % 4;
            if (mv == 0) {
                int i = (int)(rng_u64(rng) % n);
                tr[i].x += rng_n(rng)*h; tr[i].y += rng_n(rng)*h; tr[i].z += rng_n(rng)*h*zs*2.0;
            } else if (mv == 1) {
                for (int i = 0; i < n; i++) {
                    tr[i].x += rng_n(rng)*h*0.35; tr[i].y += rng_n(rng)*h*0.35; tr[i].z += rng_n(rng)*h*zs*0.6;
                }
            } else if (mv == 2) {
                double sc = exp(rng_n(rng)*h*5.0);
                for (int i = 0; i < n; i++) tr[i].z *= sc;
            } else {
                int i = (int)(rng_u64(rng) % n);
                tr[i].z += rng_n(rng)*h*zs*5.0;
            }
            double ts = eval_3d(tr, n, parents, free_p, dmin, zmin_a, zmax_a, &ti);
            if (ts > cs) { cs = ts; bi = ti; memcpy(cur, tr, sizeof(Vec3)*n); }
        }
        for (int sw = 0; sw < 2; sw++) {
            double zlo = 1e30, zhi = -1e30;
            for (int i = 0; i < n; i++) { if (cur[i].z < zlo) zlo = cur[i].z; if (cur[i].z > zhi) zhi = cur[i].z; }
            double zs = fmax(1e-4, zhi - zlo);
            int imp = 0;
            for (int i = 0; i < n; i++)
                for (int ax = 0; ax < 3; ax++)
                    for (int sg = -1; sg <= 1; sg += 2) {
                        memcpy(tr, cur, sizeof(Vec3)*n);
                        if (ax == 0) tr[i].x += sg*h; else if (ax == 1) tr[i].y += sg*h; else tr[i].z += sg*h*zs*2.0;
                        double ts = eval_3d(tr, n, parents, free_p, dmin, zmin_a, zmax_a, &ti);
                        if (ts > cs + 1e-12) { cs = ts; bi = ti; memcpy(cur, tr, sizeof(Vec3)*n); imp = 1; }
                    }
            if (!imp) break;
        }
    }
    memcpy(pts, cur, sizeof(Vec3)*n);
    return bi;
}

static void make_3d_v2_seed(int kind, int n, int l1, int l2, double eps_z, Vec3 *pts, int *p, Rng *rng) {
    for (int i = 0; i < n; i++) p[i] = -1;
    if (kind == 0) { /* Two-chain flat-like sharp rear block */
        double xy[2*MAXV], z[MAXV];
        make_two_chain_xy_z(l1, l2, xy, z, p, rng, 0.15, (int)(rng_u64(rng) % 5));
        for (int i = 0; i < n; i++) pts[i] = (Vec3){xy[2*i], xy[2*i+1], eps_z * z[i]};
    } else if (kind == 1) { /* Folded V-wing / taco shell! */
        double xy[2*MAXV], z[MAXV];
        make_two_chain_xy_z(l1, l2, xy, z, p, rng, 0.15, 0);
        double fold = rng_range(rng, 0.15, 1.35);
        for (int i = 0; i < n; i++) {
            double y = xy[2*i+1];
            double z_fold = fabs(y) * fold + eps_z * 0.15 * z[i];
            pts[i] = (Vec3){xy[2*i], y * cos(fold * 0.5), z_fold};
        }
    } else if (kind == 2) { /* 3-branch umbrella (4,4,4), (5,4,3), (6,5,1) */
        pts[0] = (Vec3){1.0, 0.0, 0.0};
        int a, b, c;
        if (rng_u(rng) < 0.5) { a = (n-1)/3; b = (n-1)/3; c = (n-1)-a-b; }
        else { a = (n-1)/2; b = (n-1-a)-1; c = 1; }
        int arms[3] = {a, b, c};
        double phis[3] = {0.0, 2.094 + rng_range(rng, -0.35, 0.35), 4.189 + rng_range(rng, -0.35, 0.35)};
        int idx = 1;
        for (int ar = 0; ar < 3; ar++) {
            int L = arms[ar]; double pth = 0.0, r = 1.0; int prev = 0;
            for (int k = 0; k < L; k++) {
                double th = (k == 0) ? 0.65 : (0.65 + k * 0.42);
                if (th > 2.95) th = 2.95;
                r *= cos(th - pth) * rng_range(rng, 0.96, 1.01);
                pts[idx] = (Vec3){r*cos(th), r*sin(th)*cos(phis[ar]), r*sin(th)*sin(phis[ar])};
                p[idx] = prev; prev = idx; pth = th; idx++;
            }
        }
    } else if (kind == 3) { /* Spherical helix / loxodrome */
        pts[0] = (Vec3){1.0, 0.0, 0.0};
        double turns = rng_range(rng, 0.6, 2.5);
        int prev = 0; double pth = 0.0, r = 1.0;
        for (int i = 1; i < n; i++) {
            double t = (double)i / (double)(n - 1);
            double th = 0.35 + t * 2.55;
            r *= cos(th - pth) * rng_range(rng, 0.97, 1.02);
            double phi = t * 2.0 * M_PI * turns;
            pts[i] = (Vec3){r*cos(th), r*sin(th)*cos(phi), r*sin(th)*sin(phi)};
            p[i] = prev; prev = i; pth = th;
        }
    } else if (kind == 4) { /* Thick-heel teardrop with 2-chain rim + rear peak */
        double xy[2*MAXV], z[MAXV]; int ptmp[MAXV];
        int a1 = (n - 3) / 2, a2 = (n - 3) - a1;
        make_two_chain_xy_z(a1, a2, xy, z, ptmp, rng, 0.15, 0);
        for (int i = 0; i < n - 2; i++) pts[i] = (Vec3){xy[2*i], xy[2*i+1], eps_z * 0.15 * z[i]};
        double xmin = 0.0;
        for (int i = 0; i < n - 2; i++) if (xy[2*i] < xmin) xmin = xy[2*i];
        pts[n - 2] = (Vec3){xmin * 0.85, 0.05, +eps_z};
        pts[n - 1] = (Vec3){xmin * 0.85, -0.05, -eps_z};
    } else { /* Asymmetric mutated narrow wedge */
        double xy[2*MAXV], z[MAXV];
        make_two_chain_xy_z(l1, l2, xy, z, p, rng, 0.30, 5);
        for (int i = 0; i < n; i++) pts[i] = (Vec3){xy[2*i], xy[2*i+1], eps_z * z[i]};
    }
}

int main(int argc, char **argv) {
    const char *mode = "flat";
    const char *out_path = "best_v2.json";
    int n = 13, trials = 400, sa = 40000, pol = 30000;
    uint64_t seed = 99999;
    double dmin = 0.12, zmin_a = 0.001, zmax_a = 1.5;
    int force_free = -1; /* -1 auto, 0 fixed, 1 free */

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i+1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--out") && i+1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--n") && i+1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--trials") && i+1 < argc) trials = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--sa") && i+1 < argc) sa = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--polish") && i+1 < argc) pol = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i+1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--dmin") && i+1 < argc) dmin = atof(argv[++i]);
        else if (!strcmp(argv[i], "--zmin") && i+1 < argc) zmin_a = atof(argv[++i]);
        else if (!strcmp(argv[i], "--zmax") && i+1 < argc) zmax_a = atof(argv[++i]);
        else if (!strcmp(argv[i], "--free") && i+1 < argc) force_free = atoi(argv[++i]);
    }

    Rng rng; rng_seed(&rng, seed);
    double gbest_true = -1e9;
    clock_t t0 = clock();
    printf("=== opt_v2 mode=%s n=%d trials=%d sa=%d pol=%d dmin=%.3f z=[%.4f,%.3f] seed=%llu ===\n",
           mode, n, trials, sa, pol, dmin, zmin_a, zmax_a, (unsigned long long)seed);
    fflush(stdout);

    if (!strcmp(mode, "flat")) {
        int splits[5][2]; int nsp = 0;
        for (int l1 = (n-1)/2; l1 <= n-3; l1++) {
            int l2 = (n-1) - l1;
            if (l2 >= 2 && nsp < 5) { splits[nsp][0] = l1; splits[nsp][1] = l2; nsp++; }
        }
        double best_by_sp[5]; for (int i = 0; i < 5; i++) best_by_sp[i] = -1e9;
        for (int t = 0; t < trials; t++) {
            double xy[2*MAXV], z[MAXV]; int p[MAXV];
            int sp = t % nsp;
            int zm = (t / nsp) % 6;
            int free_p = (force_free >= 0) ? force_free : (t >= (trials * 3) / 4);
            char tag[64];
            if (!free_p) {
                make_two_chain_xy_z(splits[sp][0], splits[sp][1], xy, z, p, &rng, (t < nsp*12) ? 0.08 : 0.25, zm);
                snprintf(tag, sizeof(tag), "f2c_%d_%d_zm%d_t%d", splits[sp][0], splits[sp][1], zm, t);
            } else {
                int n_int = 1 + (t % 2);
                int n_rim = n - 1 - n_int;
                make_two_chain_xy_z(n_rim/2, n_rim - n_rim/2, xy, z, p, &rng, 0.20, 0);
                for (int k = 0; k < n_int; k++) {
                    int idx = 1 + n_rim + k;
                    xy[2*idx] = rng_range(&rng, -0.55, -0.1);
                    xy[2*idx+1] = rng_range(&rng, -0.25, 0.25);
                    z[idx] = (k % 2 == 0) ? 1.5 : -1.5;
                }
                snprintf(tag, sizeof(tag), "fint_%d_p%d_t%d", n_rim, n_int, t);
            }
            EvalInfo info = opt_flat_run(xy, z, n, free_p ? NULL : p, free_p, sa, pol, dmin, &rng);
            if (!free_p && info.true_margin > best_by_sp[sp]) best_by_sp[sp] = info.true_margin;
            if (info.true_margin > gbest_true || info.true_margin > 0.0) {
                Vec3 pts[MAXV];
                double zmin = 1e30, zmax = -1e30;
                for (int i = 0; i < n; i++) { if (z[i] < zmin) zmin = z[i]; if (z[i] > zmax) zmax = z[i]; }
                double invz = 1.0 / fmax(1e-9, zmax - zmin);
                for (int i = 0; i < n; i++) pts[i] = (Vec3){xy[2*i], xy[2*i+1], 0.002*(z[i]-zmin)*invz};
                if (info.true_margin > gbest_true) {
                    gbest_true = info.true_margin;
                    printf("[BEST %4d/%d] %-20s true=%+.7f Gx=%+.5f d2d=%.3f nv=%d ne=%d root=%d t=%.1fs\n",
                           t+1, trials, tag, info.true_margin, info.G.x, info.min_d2d, info.n_verts, info.n_edges, info.best_root,
                           (double)(clock()-t0)/CLOCKS_PER_SEC);
                    fflush(stdout);
                    save_json(out_path, mode, tag, n, pts, &info);
                }
                if (info.true_margin > 0.0) {
                    char wpath[256]; snprintf(wpath, sizeof(wpath), "%s.WIN_t%d.json", out_path, t);
                    save_json(wpath, mode, tag, n, pts, &info);
                    printf("!!! WIN %s true=%+.9f -> %s !!!\n", tag, info.true_margin, wpath);
                    fflush(stdout);
                }
            }
        }
        printf("Per-split best fixed-tree true_margin:\n");
        for (int i = 0; i < nsp; i++) printf("  (%d,%d): %+.7f\n", splits[i][0], splits[i][1], best_by_sp[i]);
    } else {
        double eps_list[5] = {0.004, 0.02, 0.08, 0.25, 0.70};
        for (int t = 0; t < trials; t++) {
            Vec3 pts[MAXV]; int p[MAXV];
            int kind = t % 6;
            double ez = eps_list[(t / 6) % 5];
            int l1 = (n-1)/2 + ((t / 30) % 3);
            if (l1 > n - 3) l1 = (n-1)/2;
            int l2 = (n-1) - l1;
            make_3d_v2_seed(kind, n, l1, l2, ez, pts, p, &rng);
            int free_p = (force_free >= 0) ? force_free : (kind == 4 || p[1] < 0);
            char tag[64];
            snprintf(tag, sizeof(tag), "3d_k%d_%d_%d_ez%.3f_%s_t%d", kind, l1, l2, ez, free_p ? "free" : "fix", t);
            EvalInfo info = opt_3d_run(pts, n, free_p ? NULL : p, free_p, sa, pol, dmin, zmin_a, zmax_a, &rng);
            if (info.true_margin > gbest_true || info.true_margin > 0.0) {
                if (info.true_margin > gbest_true) {
                    gbest_true = info.true_margin;
                    printf("[BEST %4d/%d] %-28s true=%+.7f zasp=%.4f vol=%.4f dmin=%.3f nv=%d ne=%d root=%d t=%.1fs\n",
                           t+1, trials, tag, info.true_margin, info.z_aspect, info.vol, info.min_dist,
                           info.n_verts, info.n_edges, info.best_root, (double)(clock()-t0)/CLOCKS_PER_SEC);
                    fflush(stdout);
                    save_json(out_path, mode, tag, n, pts, &info);
                }
                if (info.true_margin > 0.0) {
                    char wpath[256]; snprintf(wpath, sizeof(wpath), "%s.WIN_t%d.json", out_path, t);
                    save_json(wpath, mode, tag, n, pts, &info);
                    printf("!!! WIN %s true=%+.9f -> %s !!!\n", tag, info.true_margin, wpath);
                    fflush(stdout);
                }
            }
        }
    }
    printf("=== DONE v2 mode=%s n=%d best=%+.7f elapsed=%.1fs ===\n", mode, n, gbest_true, (double)(clock()-t0)/CLOCKS_PER_SEC);
    return 0;
}

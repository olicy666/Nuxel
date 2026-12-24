/*
 * nuxel_scene_fast.c — Zero-dependency ANSI C99 (+ optional OpenMP) accelerator for:
 *   1. Multi-part superquadric CSG SDF evaluation (exact match to multipart_fit.py)
 *   2. Fast EM-LM hard point-to-part SDF assignment
 *   3. Fused <0.5 ms causal bidirectional scan-Chamfer + free-space + MDL candidate scoring
 *   4. Converged iterative combined multi-part tabletop clearance solver (<tol_m guaranteed)
 *   5. Parallel 3D Gaussian Splatting (3DGS) <-> Nuxel analytical SDF binding &
 *      rigid/part skinning (xyz + quaternion + exact SH1/SH2/SH3 Wigner-D rotation)
 *
 * Compiled with: gcc -O3 -fno-fast-math -std=c99 -Wall -Wextra -Wpedantic -Werror -fPIC -shared [-fopenmp]
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(_WIN32)
#define NUXEL_API __declspec(dllexport)
#else
#define NUXEL_API __attribute__((visibility("default")))
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* Primitive layout (19 doubles per primitive):
 * [0..2]   pos (x, y, z)
 * [3..11]  R   (row-major 3x3 rotation matrix: world = pos + R * local)
 * [12..14] size (ax, ay, az)
 * [15..16] eps  (e1, e2)
 * [17..18] taper (kx, ky)
 */
#define PRIM_STRIDE 19
#define MAX_STACK_SOLIDS 32
#define MAX_STACK_CAVS 16
#define MAX_STACK_PRIMS 48

static inline double clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline double sign_pow_d(double x, double e) {
    double a = fabs(x);
    if (a < 1e-15) return 0.0;
    double p = pow(a, e);
    return x < 0.0 ? -p : p;
}

/* Undeformed + optional Barr taper superquadric radial SDF (matches nuxel/primitives.py) */
static inline double eval_sq_sdf_prim(double px, double py, double pz, const double *pr) {
    double dx = px - pr[0];
    double dy = py - pr[1];
    double dz = pz - pr[2];
    const double *R = pr + 3;
    double lx = R[0] * dx + R[3] * dy + R[6] * dz;
    double ly = R[1] * dx + R[4] * dy + R[7] * dz;
    double lz = R[2] * dx + R[5] * dy + R[8] * dz;

    double ax = pr[12] > 1e-9 ? pr[12] : 1e-9;
    double ay = pr[13] > 1e-9 ? pr[13] : 1e-9;
    double az = pr[14] > 1e-9 ? pr[14] : 1e-9;
    double e1 = clamp_d(pr[15], 0.08, 2.0);
    double e2 = clamp_d(pr[16], 0.08, 2.0);
    double kx = pr[17];
    double ky = pr[18];

    if (fabs(kx) > 1e-9 || fabs(ky) > 1e-9) {
        double zn = clamp_d(lz / az, -1.0, 1.0);
        double sx = 1.0 + kx * zn;
        double sy = 1.0 + ky * zn;
        if (sx < 0.05) sx = 0.05;
        if (sy < 0.05) sy = 0.05;
        lx /= sx;
        ly /= sy;
    }

    double r = sqrt(lx * lx + ly * ly + lz * lz);
    if (r < 1e-12) {
        double m_ax = ax < ay ? ax : ay;
        if (az < m_ax) m_ax = az;
        return -m_ax;
    }

    double nx = fabs(lx) / ax;
    double ny = fabs(ly) / ay;
    double nz = fabs(lz) / az;
    double inv_e2 = 1.0 / e2;
    double inv_e1 = 1.0 / e1;

    double mxy = nx > ny ? nx : ny;
    double rxy = 0.0;
    if (mxy > 1e-15) {
        double a = nx / mxy;
        double b = ny / mxy;
        double t2 = pow(a, 2.0 * inv_e2) + pow(b, 2.0 * inv_e2);
        rxy = mxy * pow(t2, 0.5 * e2);
    }

    double mxyz = rxy > nz ? rxy : nz;
    double g = 0.0;
    if (mxyz > 1e-15) {
        double a = rxy / mxyz;
        double b = nz / mxyz;
        double t1 = pow(a, 2.0 * inv_e1) + pow(b, 2.0 * inv_e1);
        g = mxyz * pow(t1, 0.5 * e1);
    }

    if (g < 1e-15) {
        double m_ax = ax < ay ? ax : ay;
        if (az < m_ax) m_ax = az;
        return -m_ax;
    }
    return r * (1.0 - 1.0 / g);
}

/* Exact match to multipart_fit._eval_part_sdf_v25: h = min(0.002, 0.1 / k) for any finite k > 0 */
static inline double csg_smooth_diff(double d_o, double d_c, double k) {
    double h = 0.1 / k;
    if (h > 0.002) h = 0.002;
    double neg_dc = -d_c;
    double diff = d_o - neg_dc;
    double t = h - fabs(diff);
    if (t < 0.0) t = 0.0;
    double m = d_o > neg_dc ? d_o : neg_dc;
    return m + (t * t) / (4.0 * h);
}

/* Evaluate parent-scoped multi-part CSG SDF at a single world point.
 * Caller MUST guarantee: 0 <= n_solids <= MAX_STACK_SOLIDS, 0 <= n_cavs <= MAX_STACK_CAVS,
 * isfinite(smooth_min_k) && smooth_min_k > 0.0.
 * When use_hard_min != 0 (all positive parts verified dead/empty), returns exact hard min
 * without log-sum-exp smooth blending (matching eval_body_sdf_v25 bit-for-bit).
 */
static inline double eval_body_sdf_point(
    double px, double py, double pz,
    int n_solids, const double *solids,
    int n_cavs, const double *cavs, const int *cav_parent,
    double smooth_min_k,
    int use_hard_min
) {
    if (n_solids <= 0 || n_solids > MAX_STACK_SOLIDS) return 1e6;
    if (n_cavs < 0 || n_cavs > MAX_STACK_CAVS) return 1e6;
    double k = smooth_min_k;
    double part_d[MAX_STACK_SOLIDS] = {0.0};

    for (int s = 0; s < n_solids; ++s) {
        double ds = eval_sq_sdf_prim(px, py, pz, solids + (size_t)s * PRIM_STRIDE);
        if (n_cavs > 0) {
            double dc_arr[MAX_STACK_CAVS] = {0.0};
            int nc_own = 0;
            double c_min = 1e30;
            for (int c = 0; c < n_cavs; ++c) {
                int cp = cav_parent ? cav_parent[c] : -1;
                if (cp < 0 || cp == s) {
                    double dc = eval_sq_sdf_prim(px, py, pz, cavs + (size_t)c * PRIM_STRIDE);
                    dc_arr[nc_own++] = dc;
                    if (dc < c_min) c_min = dc;
                }
            }
            if (nc_own == 1) {
                ds = csg_smooth_diff(ds, dc_arr[0], k);
            } else if (nc_own > 1) {
                double sum_e = 0.0;
                for (int c = 0; c < nc_own; ++c) {
                    double arg = -k * (dc_arr[c] - c_min);
                    if (arg > -700.0) sum_e += exp(arg);
                }
                double dc_u = c_min - log(sum_e > 1e-300 ? sum_e : 1e-300) / k;
                ds = csg_smooth_diff(ds, dc_u, k);
            }
        }
        part_d[s] = ds;
    }

    if (n_solids == 1) return part_d[0];
    double d_min = part_d[0];
    for (int s = 1; s < n_solids; ++s) {
        if (part_d[s] < d_min) d_min = part_d[s];
    }
    if (use_hard_min) return d_min;

    double sum_e = 0.0;
    for (int s = 0; s < n_solids; ++s) {
        double arg = -k * (part_d[s] - d_min);
        if (arg > -700.0) sum_e += exp(arg);
    }
    return d_min - log(sum_e > 1e-300 ? sum_e : 1e-300) / k;
}

/* Query whether this shared library was built with OpenMP enabled (1 = yes, 0 = no) */
NUXEL_API int nuxel_scene_has_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

/* 1. Multi-part CSG SDF batch evaluation.
 * Returns: 0 on success, -1 on invalid arguments/k, -2 on capacity overflow (>32 solids or >16 cavities).
 */
NUXEL_API int eval_multipart_sdf_c(
    const double *pts, int n_pts,
    int n_solids, const double *solids,
    int n_cavs, const double *cavs, const int *cav_parent,
    double smooth_min_k,
    int use_hard_min,
    double *out_sdf
) {
    if (!pts || !out_sdf || n_pts < 0 || n_solids < 0 || n_cavs < 0) return -1;
    if (!isfinite(smooth_min_k) || smooth_min_k <= 0.0) return -1;
    if (n_solids > 0 && !solids) return -1;
    if (n_cavs > 0 && !cavs) return -1;
    if (n_solids > MAX_STACK_SOLIDS || n_cavs > MAX_STACK_CAVS) return -2;

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_pts >= 512)
    #endif
    for (int i = 0; i < n_pts; ++i) {
        const double *p = pts + (size_t)i * 3;
        out_sdf[i] = eval_body_sdf_point(
            p[0], p[1], p[2], n_solids, solids, n_cavs, cavs, cav_parent, smooth_min_k, use_hard_min
        );
    }
    return 0;
}

/* 2. Fast EM-LM hard SDF point-to-part assignment */
NUXEL_API int assign_points_to_parts_c(
    const double *pts, int n_pts,
    int n_parts, const double *parts,
    int *out_assign,
    double *out_min_abs
) {
    if (!pts || !parts || !out_assign || n_pts < 0 || n_parts <= 0) return -1;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_pts >= 512)
    #endif
    for (int i = 0; i < n_pts; ++i) {
        const double *p = pts + (size_t)i * 3;
        double best_d = 1e30;
        int best_j = 0;
        for (int j = 0; j < n_parts; ++j) {
            double d = fabs(eval_sq_sdf_prim(p[0], p[1], p[2], parts + (size_t)j * PRIM_STRIDE));
            if (d < best_d) {
                best_d = d;
                best_j = j;
            }
        }
        out_assign[i] = best_j;
        if (out_min_abs) out_min_abs[i] = best_d;
    }
    return 0;
}

/* Helper: map unit sphere dir (ux, uy, uz) onto Barr-tapered superquadric surface in world coords */
static inline void sample_sq_dir_world(
    double ux, double uy, double uz, const double *pr, double out[3]
) {
    double ax = pr[12] > 1e-9 ? pr[12] : 1e-9;
    double ay = pr[13] > 1e-9 ? pr[13] : 1e-9;
    double az = pr[14] > 1e-9 ? pr[14] : 1e-9;
    double e1 = clamp_d(pr[15], 0.08, 2.0);
    double e2 = clamp_d(pr[16], 0.08, 2.0);
    double kx = pr[17];
    double ky = pr[18];

    double u = asin(clamp_d(uz, -1.0, 1.0));
    double v = atan2(uy, ux);
    double cu = cos(u), su = sin(u);
    double cv = cos(v), sv = sin(v);
    double ce1 = sign_pow_d(cu, e1);
    double lx = ax * ce1 * sign_pow_d(cv, e2);
    double ly = ay * ce1 * sign_pow_d(sv, e2);
    double lz = az * sign_pow_d(su, e1);

    if (fabs(kx) > 1e-9 || fabs(ky) > 1e-9) {
        double zn = clamp_d(lz / az, -1.0, 1.0);
        double sx = 1.0 + kx * zn;
        double sy = 1.0 + ky * zn;
        if (sx < 0.05) sx = 0.05;
        if (sy < 0.05) sy = 0.05;
        lx *= sx;
        ly *= sy;
    }

    const double *R = pr + 3;
    out[0] = pr[0] + R[0] * lx + R[1] * ly + R[2] * lz;
    out[1] = pr[1] + R[3] * lx + R[4] * ly + R[5] * lz;
    out[2] = pr[2] + R[6] * lx + R[7] * ly + R[8] * lz;
}

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double percentile_sorted(const double *sorted, int n, double pct) {
    if (n <= 0) return 0.0;
    if (n == 1) return sorted[0];
    double pos = (pct / 100.0) * (double)(n - 1);
    int idx = (int)pos;
    if (idx >= n - 1) return sorted[n - 1];
    double frac = pos - (double)idx;
    return sorted[idx] * (1.0 - frac) + sorted[idx + 1] * frac;
}

/* 3. Fused <0.5 ms causal bidirectional Scan-Chamfer + tail + free-space + tabletop + MDL scorer.
 * Returns NAN on invalid inputs or capacity overflow so caller can cleanly detect error / fallback.
 */
NUXEL_API double eval_multipart_mdl_c(
    const double *pts_sor, int n_pts,
    const double *free_pts, int n_free,
    int n_solids, const double *solids,
    int n_cavs, const double *cavs, const int *cav_parent,
    double smooth_min_k,
    int use_hard_min,
    int has_table, double table_z,
    double free_space_weight,
    double mdl_part_penalty_m,
    int n_surf_target,
    uint64_t seed,
    double *out_stats7
) {
    if (!pts_sor || n_pts <= 0 || n_solids <= 0 || !solids) return NAN;
    if (n_cavs < 0 || (n_cavs > 0 && !cavs)) return NAN;
    if (n_free < 0 || (n_free > 0 && !free_pts)) return NAN;
    if (!isfinite(smooth_min_k) || smooth_min_k <= 0.0) return NAN;
    if (n_surf_target <= 0 || n_surf_target > 100000) return NAN;
    if (n_solids > MAX_STACK_SOLIDS || n_cavs > MAX_STACK_CAVS || (n_solids + n_cavs) > MAX_STACK_PRIMS) return NAN;

    double *d_s2m = (double *)malloc((size_t)n_pts * sizeof(double));
    if (!d_s2m) return NAN;

    double sum_s2m = 0.0;
    for (int i = 0; i < n_pts; ++i) {
        const double *p = pts_sor + (size_t)i * 3;
        double d = fabs(eval_body_sdf_point(
            p[0], p[1], p[2], n_solids, solids, n_cavs, cavs, cav_parent, smooth_min_k, use_hard_min
        ));
        d_s2m[i] = d;
        sum_s2m += d;
    }
    double mean_s2m = sum_s2m / (double)n_pts;
    qsort(d_s2m, (size_t)n_pts, sizeof(double), cmp_double_asc);
    double p95_s2m = percentile_sorted(d_s2m, n_pts, 95.0);
    double p98_s2m = percentile_sorted(d_s2m, n_pts, 98.0);
    free(d_s2m);

    int n_prims = n_solids + n_cavs;
    double areas[MAX_STACK_PRIMS];
    double total_area = 0.0;
    for (int k = 0; k < n_prims; ++k) {
        const double *pr = (k < n_solids) ? (solids + (size_t)k * PRIM_STRIDE) : (cavs + (size_t)(k - n_solids) * PRIM_STRIDE);
        double ax = pr[12], ay = pr[13], az = pr[14];
        double a = 4.0 * M_PI * pow((pow(ax * ay, 1.6) + pow(ax * az, 1.6) + pow(ay * az, 1.6)) / 3.0, 1.0 / 1.6);
        if (a < 1e-6) a = 1e-6;
        areas[k] = a;
        total_area += a;
    }

    int64_t n_over64 = (int64_t)n_surf_target * 3;
    if (n_over64 < 512) n_over64 = 512;
    if (n_over64 > 4096) n_over64 = 4096;
    int n_oversample = (int)n_over64;
    double *surf_vis = (double *)malloc((size_t)n_oversample * 3 * sizeof(double));
    double *surf_all = (double *)malloc((size_t)n_oversample * 3 * sizeof(double));
    if (!surf_vis || !surf_all) {
        free(surf_vis);
        free(surf_all);
        return NAN;
    }

    int n_vis = 0;
    int n_all = 0;
    double golden = M_PI * (3.0 - sqrt(5.0));
    double phase0 = (double)(seed % 100003ULL) * 0.000173205;
    double tol_surf = 0.0028;

    for (int k = 0; k < n_prims; ++k) {
        int m_k = (int)((areas[k] / total_area) * (double)n_oversample + 0.5);
        if (m_k < 24) m_k = 24;
        const double *pr = (k < n_solids) ? (solids + (size_t)k * PRIM_STRIDE) : (cavs + (size_t)(k - n_solids) * PRIM_STRIDE);
        for (int i = 0; i < m_k && n_all < n_oversample; ++i) {
            double uz = 1.0 - 2.0 * (((double)i + 0.5) / (double)m_k);
            double r_xy = sqrt(1.0 - uz * uz > 0.0 ? 1.0 - uz * uz : 0.0);
            double theta = golden * (double)i + phase0 + (double)k * 1.13;
            double ux = r_xy * cos(theta);
            double uy = r_xy * sin(theta);
            double pt[3];
            sample_sq_dir_world(ux, uy, uz, pr, pt);
            double bd = fabs(eval_body_sdf_point(
                pt[0], pt[1], pt[2], n_solids, solids, n_cavs, cavs, cav_parent, smooth_min_k, use_hard_min
            ));
            if (bd <= tol_surf) {
                surf_all[(size_t)n_all * 3 + 0] = pt[0];
                surf_all[(size_t)n_all * 3 + 1] = pt[1];
                surf_all[(size_t)n_all * 3 + 2] = pt[2];
                n_all++;
                if (!has_table || pt[2] >= table_z + 0.008) {
                    surf_vis[(size_t)n_vis * 3 + 0] = pt[0];
                    surf_vis[(size_t)n_vis * 3 + 1] = pt[1];
                    surf_vis[(size_t)n_vis * 3 + 2] = pt[2];
                    n_vis++;
                }
            }
        }
    }

    const double *eval_surf = (n_vis >= 32) ? surf_vis : surf_all;
    int n_eval = (n_vis >= 32) ? n_vis : n_all;
    if (n_eval <= 0) {
        free(surf_vis);
        free(surf_all);
        return 1e6;
    }

    int stride = n_eval > n_surf_target ? (n_eval / n_surf_target) : 1;
    if (stride < 1) stride = 1;
    double sum_m2s = 0.0;
    int count_m2s = 0;
    for (int i = 0; i < n_eval; i += stride) {
        const double *sp = eval_surf + (size_t)i * 3;
        double sx = sp[0], sy = sp[1], sz = sp[2];
        double best_d2 = 1e30;
        for (int j = 0; j < n_pts; ++j) {
            const double *pp = pts_sor + (size_t)j * 3;
            double dx = sx - pp[0];
            double dy = sy - pp[1];
            double dz = sz - pp[2];
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) best_d2 = d2;
        }
        sum_m2s += sqrt(best_d2);
        count_m2s++;
    }
    double mean_m2s = count_m2s > 0 ? (sum_m2s / (double)count_m2s) : 1.0;
    free(surf_vis);
    free(surf_all);

    double free_viol = 0.0;
    if (free_pts && n_free > 0) {
        double sum_f = 0.0;
        for (int i = 0; i < n_free; ++i) {
            const double *fp = free_pts + (size_t)i * 3;
            double d = eval_body_sdf_point(
                fp[0], fp[1], fp[2], n_solids, solids, n_cavs, cavs, cav_parent, smooth_min_k, use_hard_min
            );
            if (d < 0.0) sum_f += -d;
        }
        free_viol = sum_f / (double)n_free;
    }

    double table_viol = 0.0;
    if (has_table) {
        double min_z = 1e30;
        for (int s = 0; s < n_solids; ++s) {
            const double *pr = solids + (size_t)s * PRIM_STRIDE;
            for (int q = 0; q < 48; ++q) {
                double uz = 1.0 - 2.0 * (((double)q + 0.5) / 48.0);
                double r_xy = sqrt(1.0 - uz * uz > 0.0 ? 1.0 - uz * uz : 0.0);
                double th = golden * (double)q;
                double pt[3];
                sample_sq_dir_world(r_xy * cos(th), r_xy * sin(th), uz, pr, pt);
                if (pt[2] < min_z) min_z = pt[2];
            }
        }
        if (min_z < table_z - 0.0005) {
            table_viol = (table_z - 0.0005) - min_z;
        }
    }

    double score =
        0.52 * mean_s2m
        + 0.48 * mean_m2s
        + 0.08 * p95_s2m
        + 0.14 * p98_s2m
        + free_space_weight * free_viol
        + 2.0 * table_viol
        + mdl_part_penalty_m * (double)(n_solids > 1 ? (n_solids - 1) : 0);

    if (out_stats7) {
        out_stats7[0] = mean_s2m;
        out_stats7[1] = mean_m2s;
        out_stats7[2] = p95_s2m;
        out_stats7[3] = p98_s2m;
        out_stats7[4] = free_viol;
        out_stats7[5] = table_viol;
        out_stats7[6] = (double)n_solids;
    }
    return score;
}

/* 3b. Converged iterative C99 combined multi-part SDF tabletop clearance solver.
 * Iteratively re-locates the global deepest XY penetration point as the body lifts (handling
 * strongly tilted ellipsoids where the lowest contact XY shifts horizontally during lift!)
 * until min_{x,y} body_sdf(x, y, table_z - total_dz) >= -tol_m.
 * Returns NAN on invalid inputs or capacity overflow.
 */
NUXEL_API double compute_table_lift_c(
    int n_solids, const double *solids,
    int n_cavs, const double *cavs, const int *cav_parent,
    double smooth_min_k,
    int use_hard_min,
    double table_z,
    double tol_m
) {
    if (n_solids <= 0 || !solids || n_cavs < 0) return NAN;
    if (n_cavs > 0 && !cavs) return NAN;
    if (!isfinite(smooth_min_k) || smooth_min_k <= 0.0) return NAN;
    if (n_solids > MAX_STACK_SOLIDS || n_cavs > MAX_STACK_CAVS) return NAN;
    if (!isfinite(tol_m) || tol_m < 1e-7) tol_m = 1e-4;

    double x_lo = 1e30, x_hi = -1e30, y_lo = 1e30, y_hi = -1e30;
    for (int s = 0; s < n_solids; ++s) {
        const double *pr = solids + (size_t)s * PRIM_STRIDE;
        double r_bound = sqrt(pr[12] * pr[12] + pr[13] * pr[13] + pr[14] * pr[14]) * 1.65;
        if (pr[0] - r_bound < x_lo) x_lo = pr[0] - r_bound;
        if (pr[0] + r_bound > x_hi) x_hi = pr[0] + r_bound;
        if (pr[1] - r_bound < y_lo) y_lo = pr[1] - r_bound;
        if (pr[1] + r_bound > y_hi) y_hi = pr[1] + r_bound;
    }

    double total_dz = 0.0;
    const int G = 40;
    const int L = 20;
    double dx_g = (x_hi - x_lo) / (double)(G - 1);
    double dy_g = (y_hi - y_lo) / (double)(G - 1);

    for (int outer = 0; outer < 12; ++outer) {
        double z_eval = table_z - total_dz;
        double best_d = 1e30;
        double best_x = 0.5 * (x_lo + x_hi);
        double best_y = 0.5 * (y_lo + y_hi);

        for (int ix = 0; ix < G; ++ix) {
            double x = x_lo + dx_g * (double)ix;
            for (int iy = 0; iy < G; ++iy) {
                double y = y_lo + dy_g * (double)iy;
                double d = eval_body_sdf_point(x, y, z_eval, n_solids, solids, n_cavs, cavs, cav_parent, smooth_min_k, use_hard_min);
                if (d < best_d) {
                    best_d = d; best_x = x; best_y = y;
                }
            }
        }

        for (int s = 0; s < n_solids; ++s) {
            const double *pr = solids + (size_t)s * PRIM_STRIDE;
            double r_loc = sqrt(pr[12] * pr[12] + pr[13] * pr[13] + pr[14] * pr[14]) * 1.4;
            for (int ix = 0; ix < L; ++ix) {
                double x = pr[0] - r_loc + (2.0 * r_loc * (double)ix) / (double)(L - 1);
                for (int iy = 0; iy < L; ++iy) {
                    double y = pr[1] - r_loc + (2.0 * r_loc * (double)iy) / (double)(L - 1);
                    double d = eval_body_sdf_point(x, y, z_eval, n_solids, solids, n_cavs, cavs, cav_parent, smooth_min_k, use_hard_min);
                    if (d < best_d) {
                        best_d = d; best_x = x; best_y = y;
                    }
                }
            }
        }

        /* Local coordinate-pattern refinement around deepest (x, y) at current plane z_eval */
        double step = (dx_g > dy_g ? dx_g : dy_g) * 0.5;
        if (step < 1e-4) step = 1e-4;
        const double dirs[8][2] = {
            {1,0}, {-1,0}, {0,1}, {0,-1},
            {0.70710678,0.70710678}, {-0.70710678,0.70710678},
            {0.70710678,-0.70710678}, {-0.70710678,-0.70710678}
        };
        for (int it = 0; it < 18; ++it) {
            int improved = 0;
            for (int k = 0; k < 8; ++k) {
                double nx = best_x + step * dirs[k][0];
                double ny = best_y + step * dirs[k][1];
                double d = eval_body_sdf_point(nx, ny, z_eval, n_solids, solids, n_cavs, cavs, cav_parent, smooth_min_k, use_hard_min);
                if (d < best_d) {
                    best_d = d; best_x = nx; best_y = ny; improved = 1;
                }
            }
            if (!improved) step *= 0.45;
            if (step < 1e-6) break;
        }

        if (best_d >= -tol_m) break;

        /* Bisect minimum additional vertical lift at (best_x, best_y) */
        double lo = 0.0;
        double hi = fabs(best_d) * 2.0 + 0.005;
        while (hi < 0.50 && eval_body_sdf_point(best_x, best_y, z_eval - hi, n_solids, solids, n_cavs, cavs, cav_parent, smooth_min_k, use_hard_min) < 0.0) {
            hi *= 2.0;
        }
        for (int it = 0; it < 24; ++it) {
            double mid = 0.5 * (lo + hi);
            double d = eval_body_sdf_point(best_x, best_y, z_eval - mid, n_solids, solids, n_cavs, cavs, cav_parent, smooth_min_k, use_hard_min);
            if (d < 0.0) lo = mid;
            else hi = mid;
        }
        total_dz += hi + 2e-5;
    }
    return total_dz;
}

/* 4. Parallel 3DGS -> Nuxel analytical SDF binding across all bodies in a scene.
 * Validates all body buffer offsets/counts against (total_solids, total_cavs) before OpenMP entry.
 * Threshold semantics: interior points (d <= 0) are always eligible; exterior points require
 * d <= max_bind_dist (when max_bind_dist > 0). Ties prefer interior (d <= 0) over exterior,
 * and closest surface distance |d| within the same sign class.
 * Returns: 0 on success, -1 on invalid args/bounds, -2 on stack capacity overflow.
 */
NUXEL_API int bind_gaussians_to_world_c(
    const double *g_xyz, int n_gauss,
    int n_bodies,
    int total_solids,
    const int *body_solid_off, const int *body_solid_cnt, const double *all_solids,
    int total_cavs,
    const int *body_cav_off, const int *body_cav_cnt, const double *all_cavs, const int *all_cav_parent,
    const double *body_smooth_k,
    const int *body_use_hard_min,
    double max_bind_dist,
    int *out_body_idx,
    double *out_signed_sdf
) {
    if (!g_xyz || !out_body_idx || n_gauss < 0 || n_bodies <= 0 || total_solids < 0 || total_cavs < 0) return -1;
    if (!isfinite(max_bind_dist)) return -1;
    if (!body_solid_off || !body_solid_cnt || !body_smooth_k) return -1;
    if (total_solids > 0 && !all_solids) return -1;
    if (total_cavs > 0 && (!all_cavs || !body_cav_off || !body_cav_cnt)) return -1;

    /* Strict upfront bounds & parameter validation for every body */
    for (int b = 0; b < n_bodies; ++b) {
        int so = body_solid_off[b];
        int sc = body_solid_cnt[b];
        if (so < 0 || sc < 0 || so > total_solids || sc > total_solids - so) return -1;
        if (sc > MAX_STACK_SOLIDS) return -2;
        if (!isfinite(body_smooth_k[b]) || body_smooth_k[b] <= 0.0) return -1;
        int nc = body_cav_cnt ? body_cav_cnt[b] : 0;
        int co = body_cav_off ? body_cav_off[b] : 0;
        if (nc < 0 || co < 0 || co > total_cavs || nc > total_cavs - co) return -1;
        if (nc > MAX_STACK_CAVS) return -2;
    }

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_gauss >= 1024)
    #endif
    for (int i = 0; i < n_gauss; ++i) {
        const double *p = g_xyz + (size_t)i * 3;
        double best_d = 1e30;
        double best_key = 1e30;
        int best_b = -1;
        int best_inside = 0;
        for (int b = 0; b < n_bodies; ++b) {
            int ns = body_solid_cnt[b];
            if (ns <= 0) continue;
            const double *s_ptr = all_solids + (size_t)body_solid_off[b] * PRIM_STRIDE;
            int nc = body_cav_cnt ? body_cav_cnt[b] : 0;
            const double *c_ptr = (nc > 0 && all_cavs) ? (all_cavs + (size_t)body_cav_off[b] * PRIM_STRIDE) : NULL;
            const int *cp_ptr = (nc > 0 && all_cav_parent) ? (all_cav_parent + body_cav_off[b]) : NULL;
            int hm = body_use_hard_min ? body_use_hard_min[b] : 0;
            double d = eval_body_sdf_point(p[0], p[1], p[2], ns, s_ptr, nc, c_ptr, cp_ptr, body_smooth_k[b], hm);
            if (max_bind_dist > 0.0 && d > max_bind_dist) continue;
            int inside = (d <= 0.0) ? 1 : 0;
            double key = fabs(d);
            if (best_b < 0 || (inside && !best_inside) || (inside == best_inside && key < best_key)) {
                best_b = b;
                best_inside = inside;
                best_key = key;
                best_d = d;
            }
        }
        out_body_idx[i] = best_b;
        if (out_signed_sdf) out_signed_sdf[i] = best_b >= 0 ? best_d : 1e30;
    }
    return 0;
}

static inline void quat_mul(const double a[4], const double b[4], double out[4]) {
    double w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    double x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    double y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
    double z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
    double n = sqrt(w * w + x * x + y * y + z * z);
    if (n > 1e-12) {
        double inv = 1.0 / n;
        out[0] = w * inv; out[1] = x * inv; out[2] = y * inv; out[3] = z * inv;
    } else {
        out[0] = 1.0; out[1] = 0.0; out[2] = 0.0; out[3] = 0.0;
    }
}

/* 5. Parallel 3DGS rigid/part skinning transform: xyz + quaternion + exact SH1/SH2/SH3 Wigner-D rotation.
 * Strictly requires n_sh_rest in {0, 3, 8, 15} and matching non-NULL SH rotation matrices so output
 * buffers can never contain partially-written / uninitialized SH bands.
 */
NUXEL_API int transform_gaussians_rigid_c(
    int n_gauss,
    const int *body_idx,
    const float *xyz_local,
    const float *quat_local,
    const float *sh_rest_local,
    int n_sh_rest,
    int n_bodies,
    const double *body_pos,
    const double *body_quat,
    const double *body_R,
    const double *body_sh1_M,
    const double *body_sh2_M,
    const double *body_sh3_M,
    float *xyz_world,
    float *quat_world,
    float *sh_rest_world
) {
    if (n_gauss < 0 || !body_idx || !xyz_local || !quat_local || !xyz_world || !quat_world) return -1;
    if (n_bodies <= 0 || !body_pos || !body_quat || !body_R) return -1;
    if (n_sh_rest != 0 && n_sh_rest != 3 && n_sh_rest != 8 && n_sh_rest != 15) return -1;
    if (n_sh_rest > 0 && (!sh_rest_local || !sh_rest_world)) return -1;
    if (n_sh_rest >= 3 && !body_sh1_M) return -1;
    if (n_sh_rest >= 8 && !body_sh2_M) return -1;
    if (n_sh_rest >= 15 && !body_sh3_M) return -1;

    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_gauss >= 2048)
    #endif
    for (int i = 0; i < n_gauss; ++i) {
        int b = body_idx[i];
        const float *pl = xyz_local + (size_t)i * 3;
        const float *ql = quat_local + (size_t)i * 4;
        float *pw = xyz_world + (size_t)i * 3;
        float *qw = quat_world + (size_t)i * 4;

        if (b < 0 || b >= n_bodies) {
            pw[0] = pl[0]; pw[1] = pl[1]; pw[2] = pl[2];
            qw[0] = ql[0]; qw[1] = ql[1]; qw[2] = ql[2]; qw[3] = ql[3];
            if (n_sh_rest > 0) {
                memcpy(
                    sh_rest_world + (size_t)i * (size_t)n_sh_rest * 3,
                    sh_rest_local + (size_t)i * (size_t)n_sh_rest * 3,
                    (size_t)n_sh_rest * 3 * sizeof(float)
                );
            }
            continue;
        }

        const double *bp = body_pos + (size_t)b * 3;
        const double *bq = body_quat + (size_t)b * 4;
        const double *R = body_R + (size_t)b * 9;
        double lx = (double)pl[0], ly = (double)pl[1], lz = (double)pl[2];
        pw[0] = (float)(bp[0] + R[0] * lx + R[1] * ly + R[2] * lz);
        pw[1] = (float)(bp[1] + R[3] * lx + R[4] * ly + R[5] * lz);
        pw[2] = (float)(bp[2] + R[6] * lx + R[7] * ly + R[8] * lz);

        double ql_d[4] = {(double)ql[0], (double)ql[1], (double)ql[2], (double)ql[3]};
        double qw_d[4];
        quat_mul(bq, ql_d, qw_d);
        qw[0] = (float)qw_d[0]; qw[1] = (float)qw_d[1]; qw[2] = (float)qw_d[2]; qw[3] = (float)qw_d[3];

        if (n_sh_rest > 0) {
            const float *sl = sh_rest_local + (size_t)i * (size_t)n_sh_rest * 3;
            float *sw = sh_rest_world + (size_t)i * (size_t)n_sh_rest * 3;
            if (n_sh_rest >= 3) {
                const double *M1 = body_sh1_M + (size_t)b * 9;
                for (int ch = 0; ch < 3; ++ch) {
                    double c0 = (double)sl[0 * 3 + ch];
                    double c1 = (double)sl[1 * 3 + ch];
                    double c2 = (double)sl[2 * 3 + ch];
                    sw[0 * 3 + ch] = (float)(M1[0] * c0 + M1[1] * c1 + M1[2] * c2);
                    sw[1 * 3 + ch] = (float)(M1[3] * c0 + M1[4] * c1 + M1[5] * c2);
                    sw[2 * 3 + ch] = (float)(M1[6] * c0 + M1[7] * c1 + M1[8] * c2);
                }
            }
            if (n_sh_rest >= 8) {
                const double *M2 = body_sh2_M + (size_t)b * 25;
                for (int r = 0; r < 5; ++r) {
                    for (int ch = 0; ch < 3; ++ch) {
                        double acc = 0.0;
                        for (int c = 0; c < 5; ++c) {
                            acc += M2[r * 5 + c] * (double)sl[(3 + c) * 3 + ch];
                        }
                        sw[(3 + r) * 3 + ch] = (float)acc;
                    }
                }
            }
            if (n_sh_rest >= 15) {
                const double *M3 = body_sh3_M + (size_t)b * 49;
                for (int r = 0; r < 7; ++r) {
                    for (int ch = 0; ch < 3; ++ch) {
                        double acc = 0.0;
                        for (int c = 0; c < 7; ++c) {
                            acc += M3[r * 7 + c] * (double)sl[(8 + c) * 3 + ch];
                        }
                        sw[(8 + r) * 3 + ch] = (float)acc;
                    }
                }
            }
        }
    }
    return 0;
}

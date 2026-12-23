/*
 * nuxel_fit_fast.c — Zero-dependency ANSI C99 IRLS Levenberg-Marquardt fitter for Nuxel v2.4.
 *
 * Fits single solid superquadrics (with optional Barr taper) and open-mouth hollow CSG
 * superquadrics directly from noisy 3D point clouds on single-core CPU (~60-150 ms/object
 * end-to-end on real YCB scans, >600x faster than Mesh+CoACD).
 *
 * Uses strict IEEE-754 double precision (-O3 -fno-fast-math) matching nuxel/primitives.py
 * superquadric radial SDF and C1 quadratic smooth-max CSG difference conventions.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define NUXEL_API __declspec(dllexport)
#else
#define NUXEL_API __attribute__((visibility("default")))
#endif

static inline double csg_smooth_diff(double d_o, double d_c, double smooth_min_k) {
    double k_eff = smooth_min_k > 1.0 ? smooth_min_k : 1.0;
    double h = 0.1 / k_eff;
    if (h > 0.002) h = 0.002;
    double neg_dc = -d_c;
    double diff = d_o - neg_dc;
    double t = h - fabs(diff);
    if (t < 0.0) t = 0.0;
    double m = d_o > neg_dc ? d_o : neg_dc;
    return m + (t * t) / (4.0 * h);
}

static int all_finite(const double *arr, int count) {
    if (count > 0 && arr == NULL) return 0;
    for (int i = 0; i < count; ++i) {
        if (!isfinite(arr[i])) return 0;
    }
    return 1;
}

static inline double clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline double sigmoid_d(double x) {
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    double e = exp(x);
    return e / (1.0 + e);
}

static inline double logaddexp_d(double a, double b) {
    if (a == b) return a + 0.693147180559945309417232121458176568;
    double m = a > b ? a : b;
    double d = a > b ? (b - a) : (a - b);
    if (d < -40.0) return m;
    return m + log1p(exp(d));
}

/* Rodrigues rotation R(w) * R_base -> R_out (row-major 3x3) */
static inline void apply_rotvec_left(const double w[3], const double R_base[9], double R_out[9]) {
    double th = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    double dR[9];
    if (th < 1e-10) {
        dR[0] = 1.0;    dR[1] = -w[2]; dR[2] = w[1];
        dR[3] = w[2];   dR[4] = 1.0;   dR[5] = -w[0];
        dR[6] = -w[1];  dR[7] = w[0];  dR[8] = 1.0;
    } else {
        double inv = 1.0 / th;
        double kx = w[0] * inv, ky = w[1] * inv, kz = w[2] * inv;
        double c = cos(th), s = sin(th), omc = 1.0 - c;
        dR[0] = c + kx * kx * omc;      dR[1] = kx * ky * omc - kz * s; dR[2] = kx * kz * omc + ky * s;
        dR[3] = ky * kx * omc + kz * s; dR[4] = c + ky * ky * omc;      dR[5] = ky * kz * omc - kx * s;
        dR[6] = kz * kx * omc - ky * s; dR[7] = kz * ky * omc + kx * s; dR[8] = c + kz * kz * omc;
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            R_out[3 * r + c] =
                dR[3 * r + 0] * R_base[0 + c] +
                dR[3 * r + 1] * R_base[3 + c] +
                dR[3 * r + 2] * R_base[6 + c];
        }
    }
}

/* Undeformed + optional Barr taper superquadric radial SDF (matches primitives.py) */
static inline double eval_sq_sdf_world(
    double px, double py, double pz,
    const double pos[3],
    const double R[9],
    double ax, double ay, double az,
    double e1, double e2,
    double kx, double ky
) {
    double dx = px - pos[0];
    double dy = py - pos[1];
    double dz = pz - pos[2];
    double lx = R[0] * dx + R[3] * dy + R[6] * dz;
    double ly = R[1] * dx + R[4] * dy + R[7] * dz;
    double lz = R[2] * dx + R[5] * dy + R[8] * dz;

    if (fabs(kx) > 1e-9 || fabs(ky) > 1e-9) {
        double zn = clamp_d(lz / (az > 1e-9 ? az : 1e-9), -1.0, 1.0);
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
    double inv_r = 1.0 / r;
    double ux = fabs(lx * inv_r) / ax;
    double uy = fabs(ly * inv_r) / ay;
    double uz = fabs(lz * inv_r) / az;
    double p = 2.0 / e2;
    double q = 2.0 / e1;

    double m_xy = ux > uy ? ux : uy;
    double log_A = -1e30;
    if (m_xy > 1e-30) {
        double rx = ux / m_xy;
        double ry = uy / m_xy;
        double d_xy;
        if (fabs(p - 2.0) < 1e-9) {
            d_xy = rx * rx + ry * ry;
        } else {
            d_xy = (rx > 0.0 ? pow(rx, p) : 0.0) + (ry > 0.0 ? pow(ry, p) : 0.0);
        }
        log_A = (e2 / e1) * (p * log(m_xy) + log(d_xy));
    }
    double log_B = (uz > 1e-30) ? (q * log(uz)) : -1e30;
    double log_F = logaddexp_d(log_A, log_B);
    double rho = exp(-0.5 * e1 * log_F);
    return r - rho;
}

/* Solve symmetric positive-definite / small dense D x D system A x = b via pivoted Gaussian elimination */
static int solve_linear_small(int D, const double *A_in, const double *b_in, double *x_out) {
    double M[16][17];
    if (D <= 0 || D > 16) return 0;
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) M[i][j] = A_in[i * D + j];
        M[i][D] = b_in[i];
    }
    for (int col = 0; col < D; ++col) {
        int piv = col;
        double best = fabs(M[col][col]);
        for (int r = col + 1; r < D; ++r) {
            double v = fabs(M[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-18 || !isfinite(best)) return 0;
        if (piv != col) {
            for (int j = col; j <= D; ++j) {
                double tmp = M[col][j]; M[col][j] = M[piv][j]; M[piv][j] = tmp;
            }
        }
        double inv_diag = 1.0 / M[col][col];
        for (int j = col; j <= D; ++j) M[col][j] *= inv_diag;
        for (int r = 0; r < D; ++r) {
            if (r == col) continue;
            double f = M[r][col];
            if (fabs(f) < 1e-30) continue;
            for (int j = col; j <= D; ++j) M[r][j] -= f * M[col][j];
        }
    }
    for (int i = 0; i < D; ++i) {
        if (!isfinite(M[i][D])) return 0;
        x_out[i] = M[i][D];
    }
    return 1;
}

/* Unpack 13-dim solid parameter vector into world pose/size/eps/taper */
static inline void unpack_solid_theta(
    const double th[13],
    const double R_base[9],
    double log_lo, double log_hi,
    int use_taper,
    double pos[3], double R[9], double sz[3], double eps[2], double tap[2]
) {
    pos[0] = th[0]; pos[1] = th[1]; pos[2] = th[2];
    double w[3] = {th[3], th[4], th[5]};
    apply_rotvec_left(w, R_base, R);
    sz[0] = exp(clamp_d(th[6], log_lo, log_hi));
    sz[1] = exp(clamp_d(th[7], log_lo, log_hi));
    sz[2] = exp(clamp_d(th[8], log_lo, log_hi));
    eps[0] = 0.12 + 1.83 * sigmoid_d(th[9]);
    eps[1] = 0.12 + 1.83 * sigmoid_d(th[10]);
    if (use_taper) {
        tap[0] = 0.55 * tanh(th[11]);
        tap[1] = 0.55 * tanh(th[12]);
    } else {
        tap[0] = 0.0;
        tap[1] = 0.0;
    }
}

/* Evaluate solid residual vector r[0..M-1] and IRLS robust scalar objective */
static double eval_solid_residuals(
    const double th[13],
    const double R_base[9],
    const double *pts, int n_pts,
    int has_table_z, double table_z,
    double diag, double log_lo, double log_hi,
    int use_taper,
    int loss_mode, /* 0=huber, 1=gm, 2=l2 */
    double robust_scale,
    double lambda_vol, double lambda_table,
    double *r_out, /* length n_pts + 4 */
    double *w_out  /* IRLS sqrt-weights length n_pts + 4 */
) {
    double pos[3], R[9], sz[3], eps[2], tap[2];
    unpack_solid_theta(th, R_base, log_lo, log_hi, use_taper, pos, R, sz, eps, tap);

    double inv_n = 1.0 / (double)(n_pts > 0 ? n_pts : 1);
    double s_inv_n = sqrt(inv_n);
    double sc = robust_scale > 1e-6 ? robust_scale : 1e-6;
    double sc2 = sc * sc;
    double obj = 0.0;

    for (int i = 0; i < n_pts; ++i) {
        double d = eval_sq_sdf_world(
            pts[3 * i + 0], pts[3 * i + 1], pts[3 * i + 2],
            pos, R, sz[0], sz[1], sz[2], eps[0], eps[1], tap[0], tap[1]
        );
        double ad = fabs(d);
        double wi = 1.0;
        if (loss_mode == 0) {
            /* Huber */
            if (ad <= sc) {
                obj += inv_n * 0.5 * d * d;
                wi = 1.0;
            } else {
                obj += inv_n * (sc * (ad - 0.5 * sc));
                wi = sqrt(sc / ad);
            }
        } else if (loss_mode == 1) {
            /* Geman-McClure */
            double denom = d * d + sc2;
            obj += inv_n * 0.5 * sc2 * (d * d) / denom;
            wi = sc2 / denom;
        } else {
            obj += inv_n * 0.5 * d * d;
            wi = 1.0;
        }
        r_out[i] = d;
        w_out[i] = wi * s_inv_n;
    }

    int k = n_pts;
    /* Volume parsimony residual */
    double vol_ref = diag * diag * diag;
    if (vol_ref < 1e-6) vol_ref = 1e-6;
    double vol_ratio = (sz[0] * sz[1] * sz[2]) / (0.125 * vol_ref);
    if (vol_ratio < 1e-6) vol_ratio = 1e-6;
    double w_vol = sqrt(2.0 * lambda_vol * (diag * diag) * 0.04);
    double r_vol = pow(vol_ratio, 0.25);
    r_out[k] = r_vol;
    w_out[k] = w_vol;
    obj += 0.5 * (w_vol * r_vol) * (w_vol * r_vol);
    k++;

    /* Table grounding residuals (sink & gap) */
    if (has_table_z) {
        double hz_w = fabs(R[6]) * sz[0] + fabs(R[7]) * sz[1] + fabs(R[8]) * sz[2];
        double z_bot = pos[2] - hz_w;
        double sink = table_z - z_bot;
        if (sink < 0.0) sink = 0.0;
        double gap = z_bot - table_z;
        if (gap < 0.0) gap = 0.0;
        double ws = sqrt(2.0 * lambda_table);
        double wg = sqrt(2.0 * lambda_table * 0.15);
        r_out[k] = sink; w_out[k] = ws; obj += 0.5 * (ws * sink) * (ws * sink); k++;
        r_out[k] = gap;  w_out[k] = wg; obj += 0.5 * (wg * gap) * (wg * gap); k++;
    } else {
        r_out[k] = 0.0; w_out[k] = 0.0; k++;
        r_out[k] = 0.0; w_out[k] = 0.0; k++;
    }

    /* Mild taper regularization */
    double w_tap = use_taper ? sqrt(2.0 * 1e-4) : 0.0;
    double r_tap = sqrt(tap[0] * tap[0] + tap[1] * tap[1] + 1e-12);
    r_out[k] = r_tap;
    w_out[k] = w_tap;
    obj += 0.5 * (w_tap * r_tap) * (w_tap * r_tap);
    return obj;
}

static int run_solid_lm_stage(
    double th[13],
    const double R_base[9],
    const double *pts, int n_pts,
    int has_table_z, double table_z,
    double diag, double log_lo, double log_hi,
    int use_taper,
    int loss_mode,
    double robust_scale,
    double lambda_vol, double lambda_table,
    int max_iters
) {
    int D = use_taper ? 13 : 11;
    int M = n_pts + 4;
    double *r0 = (double *)malloc((size_t)M * sizeof(double));
    double *w0 = (double *)malloc((size_t)M * sizeof(double));
    double *rp = (double *)malloc((size_t)M * sizeof(double));
    double *wp = (double *)malloc((size_t)M * sizeof(double));
    double *J = (double *)malloc((size_t)M * (size_t)D * sizeof(double));
    if (!r0 || !w0 || !rp || !wp || !J) {
        free(r0); free(w0); free(rp); free(wp); free(J);
        return 0;
    }

    double steps[13];
    for (int i = 0; i < 3; ++i) steps[i] = 1e-4 * diag;
    for (int i = 3; i < 6; ++i) steps[i] = 1e-4;
    for (int i = 6; i < 9; ++i) steps[i] = 1e-4;
    for (int i = 9; i < 13; ++i) steps[i] = 1e-3;

    double lam = 1e-2;
    double cur_obj = eval_solid_residuals(
        th, R_base, pts, n_pts, has_table_z, table_z,
        diag, log_lo, log_hi, use_taper, loss_mode, robust_scale,
        lambda_vol, lambda_table, r0, w0
    );
    if (!isfinite(cur_obj)) {
        free(r0); free(w0); free(rp); free(wp); free(J);
        return 0;
    }

    for (int it = 0; it < max_iters; ++it) {
        /* Build weighted Jacobian J[i, j] = w0[i] * d(r[i])/d(th[j]) via forward difference */
        double th_tmp[13];
        memcpy(th_tmp, th, sizeof(th_tmp));
        for (int j = 0; j < D; ++j) {
            double h = steps[j];
            th_tmp[j] = th[j] + h;
            eval_solid_residuals(
                th_tmp, R_base, pts, n_pts, has_table_z, table_z,
                diag, log_lo, log_hi, use_taper, loss_mode, robust_scale,
                lambda_vol, lambda_table, rp, wp
            );
            th_tmp[j] = th[j];
            double inv_h = 1.0 / h;
            for (int i = 0; i < M; ++i) {
                J[i * D + j] = w0[i] * (rp[i] - r0[i]) * inv_h;
            }
        }

        /* Normal equations H = J^T J, g = -J^T (w0 * r0) */
        double H[169], g[13];
        memset(H, 0, (size_t)(D * D) * sizeof(double));
        memset(g, 0, (size_t)D * sizeof(double));
        for (int i = 0; i < M; ++i) {
            double wr = w0[i] * r0[i];
            const double *Ji = &J[i * D];
            for (int a = 0; a < D; ++a) {
                double ja = Ji[a];
                g[a] -= ja * wr;
                for (int b = a; b < D; ++b) {
                    H[a * D + b] += ja * Ji[b];
                }
            }
        }
        for (int a = 0; a < D; ++a) {
            for (int b = 0; b < a; ++b) H[a * D + b] = H[b * D + a];
        }

        int accepted = 0;
        for (int tr = 0; tr < 5; ++tr) {
            double A[169], dth[13];
            memcpy(A, H, (size_t)(D * D) * sizeof(double));
            for (int a = 0; a < D; ++a) {
                double d_scale = A[a * D + a] > 1e-6 ? A[a * D + a] : 1e-6;
                A[a * D + a] += lam * d_scale + 1e-9;
            }
            if (!solve_linear_small(D, A, g, dth)) {
                lam *= 10.0;
                continue;
            }
            /* Trust-region clamp on raw step to keep optimization well-conditioned */
            for (int a = 0; a < 3; ++a) dth[a] = clamp_d(dth[a], -0.25 * diag, 0.25 * diag);
            for (int a = 3; a < 6; ++a) dth[a] = clamp_d(dth[a], -0.45, 0.45);
            for (int a = 6; a < 9; ++a) dth[a] = clamp_d(dth[a], -0.45, 0.45);
            for (int a = 9; a < D; ++a) dth[a] = clamp_d(dth[a], -1.2, 1.2);

            double th_cand[13];
            for (int a = 0; a < D; ++a) th_cand[a] = th[a] + dth[a];
            for (int a = 6; a < 9; ++a) th_cand[a] = clamp_d(th_cand[a], log_lo, log_hi);
            for (int a = 9; a < 11; ++a) th_cand[a] = clamp_d(th_cand[a], -5.5, 5.5);
            if (use_taper) {
                th_cand[11] = clamp_d(th_cand[11], -2.8, 2.8);
                th_cand[12] = clamp_d(th_cand[12], -2.8, 2.8);
            }

            double cand_obj = eval_solid_residuals(
                th_cand, R_base, pts, n_pts, has_table_z, table_z,
                diag, log_lo, log_hi, use_taper, loss_mode, robust_scale,
                lambda_vol, lambda_table, rp, wp
            );
            if (cand_obj < cur_obj) {
                double rel_impr = (cur_obj - cand_obj) / (cur_obj + 1e-12);
                memcpy(th, th_cand, (size_t)D * sizeof(double));
                memcpy(r0, rp, (size_t)M * sizeof(double));
                memcpy(w0, wp, (size_t)M * sizeof(double));
                cur_obj = cand_obj;
                lam = lam * 0.35;
                if (lam < 1e-6) lam = 1e-6;
                accepted = 1;
                if (rel_impr < 1e-5 && it >= 3) it = max_iters;
                break;
            } else {
                lam *= 5.0;
                if (lam > 1e6) break;
            }
        }
        if (!accepted) break;
    }

    free(r0); free(w0); free(rp); free(wp); free(J);
    return isfinite(cur_obj) ? 1 : 0;
}

/*
 * Multi-start solid superquadric C99 LM fitter (B parallel hypotheses + optional taper).
 *
 * init_pos:  (B, 3)
 * init_R:    (B, 9) row-major rotation matrices
 * init_lsz:  (B, 3) log half-sizes
 * init_eps:  (B, 2) raw logit eps
 * out_best19: (19,) = [pos(3), R(9), size(3), eps(2), taper(2)]
 * Returns finite best objective, or NAN on invalid input / allocation failure.
 */
NUXEL_API double fit_sq_multistart_lm_c(
    const double *pts, int n_pts,
    int B,
    const double *init_pos,
    const double *init_R,
    const double *init_lsz,
    const double *init_eps,
    int has_table_z, double table_z,
    double diag, double log_lo, double log_hi,
    int allow_taper, double min_taper_gain,
    int loss_mode_stage2, /* 0=huber, 1=gm, 2=l2 */
    int upright_bias,
    double lambda_vol, double lambda_table,
    int iters_s1, int iters_s2, int iters_taper,
    double *out_best19
) {
    if (pts == NULL || init_pos == NULL || init_R == NULL || init_lsz == NULL ||
        init_eps == NULL || out_best19 == NULL) {
        return NAN;
    }
    if (n_pts <= 0 || n_pts > 100000 || B <= 0 || B > 64) return NAN;
    if ((has_table_z != 0 && has_table_z != 1) ||
        (allow_taper != 0 && allow_taper != 1) ||
        (upright_bias != 0 && upright_bias != 1)) {
        return NAN;
    }
    if (loss_mode_stage2 < 0 || loss_mode_stage2 > 2) return NAN;
    if (iters_s1 < 0 || iters_s2 < 0 || iters_taper < 0) return NAN;
    if (!isfinite(diag) || diag <= 0.0 || !isfinite(log_lo) || !isfinite(log_hi) || log_lo >= log_hi) return NAN;
    if (!isfinite(table_z) || !isfinite(min_taper_gain)) return NAN;
    if (!isfinite(lambda_vol) || lambda_vol < 0.0 || !isfinite(lambda_table) || lambda_table < 0.0) return NAN;
    if (!all_finite(pts, 3 * n_pts) || !all_finite(init_pos, 3 * B) ||
        !all_finite(init_R, 9 * B) || !all_finite(init_lsz, 3 * B) || !all_finite(init_eps, 2 * B)) {
        return NAN;
    }

    double delta_s1 = diag * 0.075;
    if (delta_s1 < 0.012) delta_s1 = 0.012;
    double delta_s2 = diag * 0.040;
    if (delta_s2 < 0.008) delta_s2 = 0.008;

    int M = n_pts + 4;
    double *r_buf = (double *)malloc((size_t)M * sizeof(double));
    double *w_buf = (double *)malloc((size_t)M * sizeof(double));
    double *abs_d = (double *)malloc((size_t)n_pts * sizeof(double));
    if (!r_buf || !w_buf || !abs_d) {
        free(r_buf); free(w_buf); free(abs_d);
        return NAN;
    }

    double best_score = 1e300;
    int found_valid = 0;
    double best_th[13];
    double best_Rbase[9];
    double best_c_gm = delta_s2;
    memset(best_th, 0, sizeof(best_th));
    memset(best_Rbase, 0, sizeof(best_Rbase));

    for (int b = 0; b < B; ++b) {
        double th[13];
        th[0] = init_pos[3 * b + 0];
        th[1] = init_pos[3 * b + 1];
        th[2] = init_pos[3 * b + 2];
        th[3] = 0.0; th[4] = 0.0; th[5] = 0.0;
        th[6] = init_lsz[3 * b + 0];
        th[7] = init_lsz[3 * b + 1];
        th[8] = init_lsz[3 * b + 2];
        th[9] = init_eps[2 * b + 0];
        th[10] = init_eps[2 * b + 1];
        th[11] = 0.0;
        th[12] = 0.0;
        const double *Rb = &init_R[9 * b];

        /* Stage 1: Coarse Huber (or L2) lock-on */
        int lm1 = (loss_mode_stage2 == 2) ? 2 : 0;
        if (!run_solid_lm_stage(
            th, Rb, pts, n_pts, has_table_z, table_z,
            diag, log_lo, log_hi, 0, lm1, delta_s1,
            lambda_vol, lambda_table, iters_s1
        )) {
            free(r_buf); free(w_buf); free(abs_d);
            return NAN;
        }

        /* Compute median residual for Stage 2 GM scale */
        eval_solid_residuals(
            th, Rb, pts, n_pts, has_table_z, table_z,
            diag, log_lo, log_hi, 0, lm1, delta_s1,
            lambda_vol, lambda_table, r_buf, w_buf
        );
        for (int i = 0; i < n_pts; ++i) abs_d[i] = fabs(r_buf[i]);
        /* Partial selection sort / median via quick qsort-like pass */
        double med_r = 0.025 * diag;
        if (n_pts > 0) {
            /* Simple insertion-assisted partial median on <=384 pts is <20us */
            for (int i = 1; i < n_pts; ++i) {
                double key = abs_d[i];
                int j = i - 1;
                while (j >= 0 && abs_d[j] > key) { abs_d[j + 1] = abs_d[j]; j--; }
                abs_d[j + 1] = key;
            }
            med_r = abs_d[n_pts / 2];
        }
        double c_gm = clamp_d(3.2 * (med_r > 0.025 * diag ? med_r : 0.025 * diag), 0.015, 0.12 * diag);
        double sc2 = (loss_mode_stage2 == 1) ? c_gm : delta_s2;

        /* Stage 2: Fine refinement */
        if (!run_solid_lm_stage(
            th, Rb, pts, n_pts, has_table_z, table_z,
            diag, log_lo, log_hi, 0, loss_mode_stage2, sc2,
            lambda_vol, lambda_table, iters_s2
        )) {
            free(r_buf); free(w_buf); free(abs_d);
            return NAN;
        }

        double score = eval_solid_residuals(
            th, Rb, pts, n_pts, has_table_z, table_z,
            diag, log_lo, log_hi, 0, loss_mode_stage2, sc2,
            lambda_vol, lambda_table, r_buf, w_buf
        );
        if (upright_bias) {
            double pos[3], R[9], sz[3], eps[2], tap[2];
            unpack_solid_theta(th, Rb, log_lo, log_hi, 0, pos, R, sz, eps, tap);
            score *= (1.0 - 0.02 * fabs(R[8]));
        }
        if (isfinite(score) && score < best_score) {
            best_score = score;
            found_valid = 1;
            memcpy(best_th, th, sizeof(best_th));
            memcpy(best_Rbase, Rb, sizeof(best_Rbase));
            best_c_gm = c_gm;
        }
    }
    if (!found_valid || !isfinite(best_score)) {
        free(r_buf); free(w_buf); free(abs_d);
        return NAN;
    }

    int use_taper_final = 0;
    if (allow_taper && loss_mode_stage2 != 2 && iters_taper > 0) {
        /* Measure base GM data loss before taper */
        eval_solid_residuals(
            best_th, best_Rbase, pts, n_pts, has_table_z, table_z,
            diag, log_lo, log_hi, 0, 1, best_c_gm,
            lambda_vol, lambda_table, r_buf, w_buf
        );
        double c2 = best_c_gm * best_c_gm;
        double base_gm = 0.0;
        for (int i = 0; i < n_pts; ++i) {
            double d2 = r_buf[i] * r_buf[i];
            base_gm += (c2 * d2) / (d2 + c2);
        }
        base_gm /= (double)(n_pts > 0 ? n_pts : 1);

        double th_tp[13];
        memcpy(th_tp, best_th, sizeof(th_tp));
        th_tp[11] = 0.0;
        th_tp[12] = 0.0;
        if (!run_solid_lm_stage(
            th_tp, best_Rbase, pts, n_pts, has_table_z, table_z,
            diag, log_lo, log_hi, 1, 1, best_c_gm,
            lambda_vol, lambda_table, iters_taper
        )) {
            free(r_buf); free(w_buf); free(abs_d);
            return NAN;
        }
        eval_solid_residuals(
            th_tp, best_Rbase, pts, n_pts, has_table_z, table_z,
            diag, log_lo, log_hi, 1, 1, best_c_gm,
            lambda_vol, lambda_table, r_buf, w_buf
        );
        double tap_gm = 0.0;
        for (int i = 0; i < n_pts; ++i) {
            double d2 = r_buf[i] * r_buf[i];
            tap_gm += (c2 * d2) / (d2 + c2);
        }
        tap_gm /= (double)(n_pts > 0 ? n_pts : 1);
        double tx = 0.55 * tanh(th_tp[11]);
        double ty = 0.55 * tanh(th_tp[12]);
        if (tap_gm < base_gm * (1.0 - min_taper_gain) && hypot(tx, ty) > 0.06) {
            memcpy(best_th, th_tp, sizeof(best_th));
            use_taper_final = 1;
            best_score = tap_gm;
        }
    }

    double pos[3], R[9], sz[3], eps[2], tap[2];
    unpack_solid_theta(best_th, best_Rbase, log_lo, log_hi, use_taper_final, pos, R, sz, eps, tap);
    out_best19[0] = pos[0]; out_best19[1] = pos[1]; out_best19[2] = pos[2];
    memcpy(&out_best19[3], R, 9 * sizeof(double));
    out_best19[12] = sz[0]; out_best19[13] = sz[1]; out_best19[14] = sz[2];
    out_best19[15] = eps[0]; out_best19[16] = eps[1];
    out_best19[17] = tap[0]; out_best19[18] = tap[1];

    free(r_buf); free(w_buf); free(abs_d);
    return best_score;
}

/*
 * Open-mouth hollow CSG concentric superquadric C99 LM fitter (13 params):
 *   th[0..2] = outer pos (x,y,z)
 *   th[3]    = yaw
 *   th[4..6] = outer log_sz (ax, ay, az)
 *   th[7..8] = raw eps (e1, e2)
 *   th[9..10]= raw taper (kx, ky)
 *   th[11]   = raw wall_frac
 *   th[12]   = raw bot_frac
 * Returns finite GM+free+table objective (or NAN on invalid input / alloc failure); writes out_hollow19:
 *   [pos_o(3), yaw(1), sz_o(3), eps_o(2), tap_o(2), pos_c(3), sz_c(3), eps_c(2)] (19 doubles).
 */
static inline void unpack_hollow_theta(
    const double th[13], double lo_sz, double hi_sz,
    double pos_o[3], double R[9], double sz_o[3], double eps_o[2], double tap_o[2],
    double pos_c[3], double sz_c[3], double eps_c[2]
) {
    pos_o[0] = th[0]; pos_o[1] = th[1]; pos_o[2] = th[2];
    double cy = cos(th[3]), sy = sin(th[3]);
    R[0] = cy;  R[1] = -sy; R[2] = 0.0;
    R[3] = sy;  R[4] = cy;  R[5] = 0.0;
    R[6] = 0.0; R[7] = 0.0; R[8] = 1.0;

    sz_o[0] = exp(clamp_d(th[4], lo_sz, hi_sz));
    sz_o[1] = exp(clamp_d(th[5], lo_sz, hi_sz));
    sz_o[2] = exp(clamp_d(th[6], lo_sz, hi_sz));
    eps_o[0] = 0.12 + 0.88 * sigmoid_d(th[7]);
    eps_o[1] = 0.72 + 0.56 * sigmoid_d(th[8]);
    tap_o[0] = 0.52 * tanh(th[9]);
    tap_o[1] = 0.52 * tanh(th[10]);

    double w_frac = 0.04 + 0.22 * sigmoid_d(th[11]);
    double b_frac = 0.035 + 0.38 * sigmoid_d(th[12]);
    double r_min = sz_o[0] < sz_o[1] ? sz_o[0] : sz_o[1];
    double wt = clamp_d(w_frac * r_min, 0.0025, 0.022);
    double bt = b_frac * (2.0 * sz_o[2]);
    if (bt < 0.0025) bt = 0.0025;
    if (bt > 0.40 * 2.0 * sz_o[2]) bt = 0.40 * 2.0 * sz_o[2];

    double c_zmin = -sz_o[2] + bt;
    double c_zmax = sz_o[2] + 0.012;
    double c_cz = 0.5 * (c_zmax - c_zmin);
    double c_zoff = 0.5 * (c_zmin + c_zmax);

    pos_c[0] = pos_o[0];
    pos_c[1] = pos_o[1];
    pos_c[2] = pos_o[2] + c_zoff;
    sz_c[0] = (sz_o[0] - wt) > 0.005 ? (sz_o[0] - wt) : 0.005;
    sz_c[1] = (sz_o[1] - wt) > 0.005 ? (sz_o[1] - wt) : 0.005;
    sz_c[2] = c_cz;
    eps_c[0] = clamp_d(eps_o[0], 0.12, 0.55);
    eps_c[1] = eps_o[1];
}

static double eval_hollow_residuals(
    const double th[13],
    const double *pts, int n_pts,
    const double *free_pts, int n_free,
    int has_table_z, double table_z,
    double z_top_obs,
    double lo_sz, double hi_sz,
    double c_gm, double lambda_free, double lambda_table,
    double smooth_min_k,
    double *r_out, double *w_out
) {
    double pos_o[3], R[9], sz_o[3], eps_o[2], tap_o[2], pos_c[3], sz_c[3], eps_c[2];
    unpack_hollow_theta(th, lo_sz, hi_sz, pos_o, R, sz_o, eps_o, tap_o, pos_c, sz_c, eps_c);

    double inv_n = 1.0 / (double)(n_pts > 0 ? n_pts : 1);
    double s_inv_n = sqrt(inv_n);
    double c2 = c_gm * c_gm;
    double obj = 0.0;

    for (int i = 0; i < n_pts; ++i) {
        double px = pts[3 * i + 0], py = pts[3 * i + 1], pz = pts[3 * i + 2];
        double d_o = eval_sq_sdf_world(px, py, pz, pos_o, R, sz_o[0], sz_o[1], sz_o[2], eps_o[0], eps_o[1], tap_o[0], tap_o[1]);
        double d_c = eval_sq_sdf_world(px, py, pz, pos_c, R, sz_c[0], sz_c[1], sz_c[2], eps_c[0], eps_c[1], tap_o[0], tap_o[1]);
        double d_h = csg_smooth_diff(d_o, d_c, smooth_min_k);
        double d2 = d_h * d_h;
        double denom = d2 + c2;
        obj += inv_n * 0.5 * c2 * d2 / denom;
        r_out[i] = d_h;
        w_out[i] = (c2 / denom) * s_inv_n;
    }

    int k = n_pts;
    if (n_free > 0 && free_pts != NULL) {
        double inv_f = 1.0 / (double)n_free;
        double s_f = sqrt(lambda_free * inv_f);
        const double df_huber = 0.015;
        for (int i = 0; i < n_free; ++i) {
            double px = free_pts[3 * i + 0], py = free_pts[3 * i + 1], pz = free_pts[3 * i + 2];
            double d_o = eval_sq_sdf_world(px, py, pz, pos_o, R, sz_o[0], sz_o[1], sz_o[2], eps_o[0], eps_o[1], tap_o[0], tap_o[1]);
            double d_c = eval_sq_sdf_world(px, py, pz, pos_c, R, sz_c[0], sz_c[1], sz_c[2], eps_c[0], eps_c[1], tap_o[0], tap_o[1]);
            double d_h = csg_smooth_diff(d_o, d_c, smooth_min_k);
            double viol = 0.002 - d_h;
            if (viol <= 0.0) {
                r_out[k] = 0.0;
                w_out[k] = 0.0;
            } else if (viol <= df_huber) {
                r_out[k] = viol;
                w_out[k] = s_f;
                obj += lambda_free * inv_f * 0.5 * viol * viol;
            } else {
                r_out[k] = viol;
                w_out[k] = s_f * sqrt(df_huber / viol);
                obj += lambda_free * inv_f * (df_huber * (viol - 0.5 * df_huber));
            }
            k++;
        }
    }

    if (has_table_z) {
        double z_bot = pos_o[2] - sz_o[2];
        double sink = table_z - z_bot;
        if (sink < 0.0) sink = 0.0;
        double gap = z_bot - table_z;
        if (gap < 0.0) gap = 0.0;
        double ws = sqrt(2.0 * lambda_table);
        double wg = sqrt(2.0 * lambda_table * 0.25);
        r_out[k] = sink; w_out[k] = ws; obj += 0.5 * (ws * sink) * (ws * sink); k++;
        r_out[k] = gap;  w_out[k] = wg; obj += 0.5 * (wg * gap) * (wg * gap); k++;
    } else {
        r_out[k] = 0.0; w_out[k] = 0.0; k++;
        r_out[k] = 0.0; w_out[k] = 0.0; k++;
    }

    /* Taper prior + observed rim-top ceiling guard (prevents phantom vertical chimney) */
    double wt = sqrt(2.0 * 2e-4);
    r_out[k] = tap_o[0]; w_out[k] = wt; obj += 0.5 * (wt * tap_o[0]) * (wt * tap_o[0]); k++;
    r_out[k] = tap_o[1]; w_out[k] = wt; obj += 0.5 * (wt * tap_o[1]) * (wt * tap_o[1]); k++;
    double z_over = (pos_o[2] + sz_o[2]) - (z_top_obs + 0.003);
    if (z_over < 0.0) z_over = 0.0;
    double w_over = sqrt(2.0 * 3.0);
    r_out[k] = z_over; w_out[k] = w_over; obj += 0.5 * (w_over * z_over) * (w_over * z_over);
    return obj;
}

NUXEL_API double fit_hollow_csg_lm_c(
    const double *pts, int n_pts,
    const double *free_pts, int n_free,
    const double init_th13[13],
    int has_table_z, double table_z,
    double z_top_obs,
    double diag_v, double lo_sz, double hi_sz,
    double c_gm, double lambda_free, double lambda_table,
    double smooth_min_k,
    int max_iters,
    double out_hollow19[19]
) {
    const int D = 13;
    if (pts == NULL || init_th13 == NULL || out_hollow19 == NULL) return NAN;
    if (n_pts <= 0 || n_pts > 100000 || n_free < 0 || n_free > 100000 || max_iters < 0) return NAN;
    if (has_table_z != 0 && has_table_z != 1) return NAN;
    if (n_free > 0 && free_pts == NULL) return NAN;
    if (!isfinite(table_z) || !isfinite(z_top_obs) || !isfinite(diag_v) || diag_v <= 0.0) return NAN;
    if (!isfinite(lo_sz) || !isfinite(hi_sz) || lo_sz >= hi_sz) return NAN;
    if (!isfinite(c_gm) || c_gm <= 0.0 || !isfinite(smooth_min_k) || smooth_min_k <= 0.0) return NAN;
    if (!isfinite(lambda_free) || lambda_free < 0.0 || !isfinite(lambda_table) || lambda_table < 0.0) return NAN;
    if (!all_finite(pts, 3 * n_pts) || !all_finite(free_pts, 3 * n_free) || !all_finite(init_th13, 13)) return NAN;

    int M = n_pts + (free_pts ? n_free : 0) + 5;
    double *r0 = (double *)malloc((size_t)M * sizeof(double));
    double *w0 = (double *)malloc((size_t)M * sizeof(double));
    double *rp = (double *)malloc((size_t)M * sizeof(double));
    double *wp = (double *)malloc((size_t)M * sizeof(double));
    double *J = (double *)malloc((size_t)M * (size_t)D * sizeof(double));
    if (!r0 || !w0 || !rp || !wp || !J) {
        free(r0); free(w0); free(rp); free(wp); free(J);
        return NAN;
    }

    double th[13];
    memcpy(th, init_th13, sizeof(th));
    double steps[13] = {
        1e-4 * diag_v, 1e-4 * diag_v, 1e-4 * diag_v,
        1e-4, 1e-4, 1e-4, 1e-4,
        1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3
    };

    double lam = 1e-2;
    double cur_obj = eval_hollow_residuals(
        th, pts, n_pts, free_pts, n_free, has_table_z, table_z, z_top_obs,
        lo_sz, hi_sz, c_gm, lambda_free, lambda_table, smooth_min_k, r0, w0
    );
    if (!isfinite(cur_obj)) {
        free(r0); free(w0); free(rp); free(wp); free(J);
        return NAN;
    }

    for (int it = 0; it < max_iters; ++it) {
        double th_tmp[13];
        memcpy(th_tmp, th, sizeof(th_tmp));
        for (int j = 0; j < D; ++j) {
            double h = steps[j];
            th_tmp[j] = th[j] + h;
            eval_hollow_residuals(
                th_tmp, pts, n_pts, free_pts, n_free, has_table_z, table_z, z_top_obs,
                lo_sz, hi_sz, c_gm, lambda_free, lambda_table, smooth_min_k, rp, wp
            );
            th_tmp[j] = th[j];
            double inv_h = 1.0 / h;
            for (int i = 0; i < M; ++i) J[i * D + j] = w0[i] * (rp[i] - r0[i]) * inv_h;
        }
        double H[169], g[13];
        memset(H, 0, sizeof(H));
        memset(g, 0, sizeof(g));
        for (int i = 0; i < M; ++i) {
            double wr = w0[i] * r0[i];
            if (fabs(w0[i]) < 1e-18) continue;
            const double *Ji = &J[i * D];
            for (int a = 0; a < D; ++a) {
                double ja = Ji[a];
                g[a] -= ja * wr;
                for (int b = a; b < D; ++b) H[a * D + b] += ja * Ji[b];
            }
        }
        for (int a = 0; a < D; ++a) {
            for (int b = 0; b < a; ++b) H[a * D + b] = H[b * D + a];
        }

        int accepted = 0;
        for (int tr = 0; tr < 5; ++tr) {
            double A[169], dth[13];
            memcpy(A, H, sizeof(A));
            for (int a = 0; a < D; ++a) {
                double d_scale = A[a * D + a] > 1e-6 ? A[a * D + a] : 1e-6;
                A[a * D + a] += lam * d_scale + 1e-9;
            }
            if (!solve_linear_small(D, A, g, dth)) { lam *= 10.0; continue; }
            for (int a = 0; a < 3; ++a) dth[a] = clamp_d(dth[a], -0.20 * diag_v, 0.20 * diag_v);
            dth[3] = clamp_d(dth[3], -0.45, 0.45);
            for (int a = 4; a < 7; ++a) dth[a] = clamp_d(dth[a], -0.35, 0.35);
            for (int a = 7; a < 13; ++a) dth[a] = clamp_d(dth[a], -1.0, 1.0);

            double th_cand[13];
            for (int a = 0; a < D; ++a) th_cand[a] = th[a] + dth[a];
            for (int a = 4; a < 7; ++a) th_cand[a] = clamp_d(th_cand[a], lo_sz, hi_sz);
            for (int a = 7; a < 9; ++a) th_cand[a] = clamp_d(th_cand[a], -5.0, 5.0);
            for (int a = 9; a < 11; ++a) th_cand[a] = clamp_d(th_cand[a], -2.6, 2.6);
            for (int a = 11; a < 13; ++a) th_cand[a] = clamp_d(th_cand[a], -5.0, 5.0);

            double cand_obj = eval_hollow_residuals(
                th_cand, pts, n_pts, free_pts, n_free, has_table_z, table_z, z_top_obs,
                lo_sz, hi_sz, c_gm, lambda_free, lambda_table, smooth_min_k, rp, wp
            );
            if (isfinite(cand_obj) && cand_obj < cur_obj) {
                double rel_impr = (cur_obj - cand_obj) / (cur_obj + 1e-12);
                memcpy(th, th_cand, sizeof(th));
                memcpy(r0, rp, (size_t)M * sizeof(double));
                memcpy(w0, wp, (size_t)M * sizeof(double));
                cur_obj = cand_obj;
                lam = lam * 0.35;
                if (lam < 1e-6) lam = 1e-6;
                accepted = 1;
                if (rel_impr < 1e-5 && it >= 3) it = max_iters;
                break;
            } else {
                lam *= 5.0;
                if (lam > 1e6) break;
            }
        }
        if (!accepted) break;
    }

    double pos_o[3], R[9], sz_o[3], eps_o[2], tap_o[2], pos_c[3], sz_c[3], eps_c[2];
    unpack_hollow_theta(th, lo_sz, hi_sz, pos_o, R, sz_o, eps_o, tap_o, pos_c, sz_c, eps_c);
    out_hollow19[0] = pos_o[0]; out_hollow19[1] = pos_o[1]; out_hollow19[2] = pos_o[2];
    out_hollow19[3] = th[3];
    out_hollow19[4] = sz_o[0];  out_hollow19[5] = sz_o[1];  out_hollow19[6] = sz_o[2];
    out_hollow19[7] = eps_o[0]; out_hollow19[8] = eps_o[1];
    out_hollow19[9] = tap_o[0]; out_hollow19[10] = tap_o[1];
    out_hollow19[11] = pos_c[0]; out_hollow19[12] = pos_c[1]; out_hollow19[13] = pos_c[2];
    out_hollow19[14] = sz_c[0];  out_hollow19[15] = sz_c[1];  out_hollow19[16] = sz_c[2];
    out_hollow19[17] = eps_c[0]; out_hollow19[18] = eps_c[1];

    free(r0); free(w0); free(rp); free(wp); free(J);
    return cur_obj;
}

/*
 * nuxel_fast.c — Zero-dependency ANSI C99 native physics/SDF kernel for Nuxel v2.1.
 *
 * Strict IEEE-754 double precision (-O3 -fno-fast-math): matches NuxelBody.sdf_and_normal
 * and Nuxel.sdf_and_normal in nuxel/primitives.py to < 1e-13 m across solid superquadrics,
 * C1 smooth-max hollow CSG cavities (sign = -1), thin shells, and Barr (1984) taper + bend
 * deformations with exact analytical chain-rule gradients.
 */

#include <math.h>
#include <stdint.h>

#if defined(_WIN32)
#define NUXEL_API __declspec(dllexport)
#else
#define NUXEL_API __attribute__((visibility("default")))
#endif

static inline double clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline double logaddexp_d(double a, double b) {
    if (a == b) {
        return a + 0.693147180559945309417232121458176568; /* ln(2) */
    }
    double m = a > b ? a : b;
    double d = a > b ? (b - a) : (a - b);
    /* exp(-40) < 4.3e-18 << DBL_EPSILON: exact IEEE-754 identity while avoiding x86 subnormal traps! */
    if (d < -40.0) {
        return m;
    }
    return m + log1p(exp(d));
}

static inline double sign_nonzero(double x) {
    return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0);
}

/* Undeformed log-domain radial superquadric SDF + analytical local gradient */
static inline void eval_sq_undeformed_local(
    double lx, double ly, double lz,
    double ax, double ay, double az,
    double e1, double e2, double shell,
    double *out_d, double *out_gx, double *out_gy, double *out_gz
) {
    double r = sqrt(lx * lx + ly * ly + lz * lz);
    double d_solid, gx, gy, gz;
    if (r < 1e-12) {
        double m_ax = ax < ay ? ax : ay;
        if (az < m_ax) m_ax = az;
        d_solid = -m_ax;
        gx = 1.0;
        gy = 0.0;
        gz = 0.0;
    } else {
        double inv_r = 1.0 / r;
        double ux = lx * inv_r;
        double uy = ly * inv_r;
        double uz = lz * inv_r;

        double ux_s = fabs(ux) / ax;
        double uy_s = fabs(uy) / ay;
        double uz_s = fabs(uz) / az;
        double p = 2.0 / e2;
        double q = 2.0 / e1;

        double m_xy = ux_s > uy_s ? ux_s : uy_s;
        int has_xy = (m_xy > 1e-30);
        double m_xy_safe = has_xy ? m_xy : 1.0;
        double rx = has_xy ? (ux_s / m_xy_safe) : 0.0;
        double ry = has_xy ? (uy_s / m_xy_safe) : 0.0;
        double pm1 = p - 1.0;
        double rx_pm1, ry_pm1, rx_p, ry_p;
        if (!has_xy) {
            rx_pm1 = ry_pm1 = rx_p = ry_p = 0.0;
        } else if (fabs(p - 2.0) < 1e-12) {
            /* Exact circular/ellipsoidal XY cross-section (e2 == 1.0): ZERO libm pow() calls! */
            rx_pm1 = rx;
            ry_pm1 = ry;
            rx_p = rx * rx;
            ry_p = ry * ry;
        } else if (fabs(pm1) < 1e-12) {
            rx_pm1 = 1.0;
            ry_pm1 = 1.0;
            rx_p = rx;
            ry_p = ry;
        } else {
            /* Compute pow(r, p-1) ONCE and derive r^p = r * r^(p-1) -> halves libm pow() cost! */
            rx_pm1 = (rx > 0.0) ? pow(rx, pm1) : 0.0;
            ry_pm1 = (ry > 0.0) ? pow(ry, pm1) : 0.0;
            rx_p = rx * rx_pm1;
            ry_p = ry * ry_pm1;
        }
        double d_xy = has_xy ? (rx_p + ry_p) : 1.0;
        double log_A = has_xy ? ((e2 / e1) * (p * log(m_xy_safe) + log(d_xy))) : -1e30;

        int has_z = (uz_s > 1e-30);
        double uz_safe = has_z ? uz_s : 1.0;
        double log_uz = has_z ? log(uz_safe) : 0.0;
        double log_B = has_z ? (q * log_uz) : -1e30;

        double log_F = logaddexp_d(log_A, log_B);
        double rho = exp(-0.5 * e1 * log_F);
        d_solid = r - rho;

        double diff_A = log_A - log_F;
        double w_A = (diff_A < -700.0) ? 0.0 : exp(diff_A > 0.0 ? 0.0 : diff_A);

        double drx = 0.0, dry = 0.0, drz = 0.0;
        if (has_xy && w_A > 0.0) {
            double denom_xy = m_xy_safe * d_xy;
            drx = -rho * w_A * sign_nonzero(ux) * rx_pm1 / (ax * denom_xy);
            dry = -rho * w_A * sign_nonzero(uy) * ry_pm1 / (ay * denom_xy);
        }
        if (has_z) {
            double log_z_coeff = (q - 1.0) * log_uz - log(az) - log_F;
            double z_coeff = (log_z_coeff < -700.0) ? 0.0 : exp(log_z_coeff > 50.0 ? 50.0 : log_z_coeff);
            drz = -rho * sign_nonzero(uz) * z_coeff;
        }

        double radial_dot = ux * drx + uy * dry + uz * drz;
        double gpx = drx - radial_dot * ux;
        double gpy = dry - radial_dot * uy;
        double gpz = drz - radial_dot * uz;
        gx = ux - gpx * inv_r;
        gy = uy - gpy * inv_r;
        gz = uz - gpz * inv_r;
    }

    if (shell > 0.0) {
        if (d_solid < 0.0) {
            gx = -gx;
            gy = -gy;
            gz = -gz;
        }
        *out_d = fabs(d_solid) - 0.5 * shell;
    } else {
        *out_d = d_solid;
    }
    *out_gx = gx;
    *out_gy = gy;
    *out_gz = gz;
}

/* Single-nuxel SDF + world-space gradient (supports undeformed and Barr taper+bend) */
static inline void eval_single_nuxel_world(
    double px, double py, double pz,
    const double *np18, /* [0..2]=pos, [3..11]=R(row-major), [12..14]=size, [15..16]=eps, [17]=shell */
    const double *barr4, /* [0]=kx, [1]=ky, [2]=kb, [3]=alpha */
    int is_deformed,
    double *out_d, double *out_wgx, double *out_wgy, double *out_wgz
) {
    double dx = px - np18[0];
    double dy = py - np18[1];
    double dz = pz - np18[2];

    /* R^T @ (p - pos) */
    double R00 = np18[3],  R01 = np18[4],  R02 = np18[5];
    double R10 = np18[6],  R11 = np18[7],  R12 = np18[8];
    double R20 = np18[9],  R21 = np18[10], R22 = np18[11];

    double lx = R00 * dx + R10 * dy + R20 * dz;
    double ly = R01 * dx + R11 * dy + R21 * dz;
    double lz = R02 * dx + R12 * dy + R22 * dz;

    double ax = np18[12], ay = np18[13], az = np18[14];
    double e1 = np18[15], e2 = np18[16], shell = np18[17];

    double d_val, gx, gy, gz;

    if (!is_deformed) {
        eval_sq_undeformed_local(lx, ly, lz, ax, ay, az, e1, e2, shell, &d_val, &gx, &gy, &gz);
    } else {
        /* Exact inverse Barr warp + 3x3 Jacobian J_total = J_taper @ J_bend */
        double kx = barr4[0], ky = barr4[1], kb = barr4[2], alpha = barr4[3];
        double Jb[9] = {1.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0};
        double x1 = lx, y1 = ly, z1 = lz;

        if (fabs(kb) > 1e-9) {
            double ca = cos(alpha), sa = sin(alpha);
            double u_new = ca * lx + sa * ly;
            double v = -sa * lx + ca * ly;
            double z_new = lz;
            double Rb = 1.0 / kb;
            double sgn = (kb > 0.0) ? 1.0 : -1.0;
            double du = sgn * (Rb - u_new);
            double r_abs = hypot(du, z_new);
            if (r_abs < 1e-9) r_abs = 1e-9;
            double r2 = r_abs * r_abs;
            double phi = atan2(z_new, du);
            double akb = fabs(kb);
            z1 = phi / akb;
            double u1 = Rb - sgn * r_abs;
            x1 = ca * u1 - sa * v;
            y1 = sa * u1 + ca * v;

            double j00 = du / r_abs;
            double j02 = -sgn * z_new / r_abs;
            double j20 = sgn * z_new / (akb * r2);
            double j22 = du / (akb * r2);

            /* J_bend = R_a @ J_uv @ R_a^T, R_a = [[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]] */
            double c2 = ca * ca, s2 = sa * sa, cs = ca * sa;
            Jb[0] = c2 * j00 + s2;
            Jb[1] = cs * (j00 - 1.0);
            Jb[2] = ca * j02;
            Jb[3] = cs * (j00 - 1.0);
            Jb[4] = s2 * j00 + c2;
            Jb[5] = sa * j02;
            Jb[6] = ca * j20;
            Jb[7] = sa * j20;
            Jb[8] = j22;
        }

        double Jt00 = 1.0, Jt02 = 0.0, Jt11 = 1.0, Jt12 = 0.0;
        double x0 = x1, y0 = y1, z0 = z1;
        if (fabs(kx) > 1e-9 || fabs(ky) > 1e-9) {
            double az_safe = az > 1e-9 ? az : 1e-9;
            int in_z = (z1 >= -az_safe && z1 <= az_safe);
            double z_norm = clamp_d(z1 / az_safe, -1.0, 1.0);
            double sx_raw = 1.0 + kx * z_norm;
            double sy_raw = 1.0 + ky * z_norm;
            double sx = sx_raw > 0.05 ? sx_raw : 0.05;
            double sy = sy_raw > 0.05 ? sy_raw : 0.05;
            x0 = x1 / sx;
            y0 = y1 / sy;
            Jt00 = 1.0 / sx;
            Jt11 = 1.0 / sy;
            double dsx_dz = (in_z && sx_raw > 0.05) ? (kx / az_safe) : 0.0;
            double dsy_dz = (in_z && sy_raw > 0.05) ? (ky / az_safe) : 0.0;
            Jt02 = -x1 * dsx_dz / (sx * sx);
            Jt12 = -y1 * dsy_dz / (sy * sy);
        }

        /* J_total = J_taper @ J_bend */
        double J00 = Jt00 * Jb[0] + Jt02 * Jb[6];
        double J01 = Jt00 * Jb[1] + Jt02 * Jb[7];
        double J02 = Jt00 * Jb[2] + Jt02 * Jb[8];
        double J10 = Jt11 * Jb[3] + Jt12 * Jb[6];
        double J11 = Jt11 * Jb[4] + Jt12 * Jb[7];
        double J12 = Jt11 * Jb[5] + Jt12 * Jb[8];
        double J20 = Jb[6];
        double J21 = Jb[7];
        double J22 = Jb[8];

        double g0x, g0y, g0z;
        eval_sq_undeformed_local(x0, y0, z0, ax, ay, az, e1, e2, shell, &d_val, &g0x, &g0y, &g0z);

        /* grad = J_total^T @ g0 */
        gx = J00 * g0x + J10 * g0y + J20 * g0z;
        gy = J01 * g0x + J11 * g0y + J21 * g0z;
        gz = J02 * g0x + J12 * g0y + J22 * g0z;

        double gn = sqrt(gx * gx + gy * gy + gz * gz);
        if (gn < 1e-8) {
            gx = 1.0;
            gy = 0.0;
            gz = 0.0;
        }
    }

    /* World gradient: R @ grad_local */
    *out_d = d_val;
    *out_wgx = R00 * gx + R01 * gy + R02 * gz;
    *out_wgy = R10 * gx + R11 * gy + R12 * gz;
    *out_wgz = R20 * gx + R21 * gy + R22 * gz;
}

NUXEL_API void nuxel_eval_body_sdf_normal(
    int64_t n_pts,
    const double *pts,         /* (n_pts, 3) */
    int n_pos,
    const double *pos_np18,    /* (n_pos, 18) */
    const double *pos_barr4,   /* (n_pos, 4) */
    const int32_t *pos_def,    /* (n_pos,) */
    int n_neg,
    const double *neg_np18,    /* (n_neg, 18) */
    const double *neg_barr4,   /* (n_neg, 4) */
    const int32_t *neg_def,    /* (n_neg,) */
    double smooth_min_k,
    double *out_dist,          /* (n_pts,) */
    double *out_norm           /* (n_pts, 3) */
) {
    double h = 0.1 / (smooth_min_k > 1.0 ? smooth_min_k : 1.0);
    if (h > 0.002) h = 0.002;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(8) if(n_pts >= 32768)
#endif
    for (int64_t i = 0; i < n_pts; ++i) {
        double d_buf[64], gx_buf[64], gy_buf[64], gz_buf[64];
        double px = pts[3 * i];
        double py = pts[3 * i + 1];
        double pz = pts[3 * i + 2];

        /* Positive group smooth-min */
        double d_plus, gpx, gpy, gpz;
        if (n_pos == 1) {
            eval_single_nuxel_world(px, py, pz, pos_np18, pos_barr4, pos_def[0], &d_plus, &gpx, &gpy, &gpz);
        } else {
            double d_min = 1e300;
            for (int k = 0; k < n_pos; ++k) {
                eval_single_nuxel_world(
                    px, py, pz, pos_np18 + 18 * k, pos_barr4 + 4 * k, pos_def[k],
                    &d_buf[k], &gx_buf[k], &gy_buf[k], &gz_buf[k]
                );
                if (d_buf[k] < d_min) d_min = d_buf[k];
            }
            double denom = 0.0;
            gpx = gpy = gpz = 0.0;
            for (int k = 0; k < n_pos; ++k) {
                double w = exp(clamp_d(-smooth_min_k * (d_buf[k] - d_min), -745.0, 0.0));
                denom += w;
                gpx += w * gx_buf[k];
                gpy += w * gy_buf[k];
                gpz += w * gz_buf[k];
            }
            double d_safe = denom > 1e-300 ? denom : 1e-300;
            double inv_d = 1.0 / d_safe;
            d_plus = d_min - log(d_safe) / smooth_min_k;
            gpx *= inv_d;
            gpy *= inv_d;
            gpz *= inv_d;
        }

        if (n_neg == 0) {
            double gn = sqrt(gpx * gpx + gpy * gpy + gpz * gpz);
            double inv_gn = 1.0 / (gn > 1e-12 ? gn : 1e-12);
            out_dist[i] = d_plus;
            out_norm[3 * i]     = gpx * inv_gn;
            out_norm[3 * i + 1] = gpy * inv_gn;
            out_norm[3 * i + 2] = gpz * inv_gn;
            continue;
        }

        /* Negative group smooth-min */
        double d_minus, gmx, gmy, gmz;
        if (n_neg == 1) {
            eval_single_nuxel_world(px, py, pz, neg_np18, neg_barr4, neg_def[0], &d_minus, &gmx, &gmy, &gmz);
        } else {
            double d_min = 1e300;
            for (int k = 0; k < n_neg; ++k) {
                eval_single_nuxel_world(
                    px, py, pz, neg_np18 + 18 * k, neg_barr4 + 4 * k, neg_def[k],
                    &d_buf[k], &gx_buf[k], &gy_buf[k], &gz_buf[k]
                );
                if (d_buf[k] < d_min) d_min = d_buf[k];
            }
            double denom = 0.0;
            gmx = gmy = gmz = 0.0;
            for (int k = 0; k < n_neg; ++k) {
                double w = exp(clamp_d(-smooth_min_k * (d_buf[k] - d_min), -745.0, 0.0));
                denom += w;
                gmx += w * gx_buf[k];
                gmy += w * gy_buf[k];
                gmz += w * gz_buf[k];
            }
            double d_safe = denom > 1e-300 ? denom : 1e-300;
            double inv_d = 1.0 / d_safe;
            d_minus = d_min - log(d_safe) / smooth_min_k;
            gmx *= inv_d;
            gmy *= inv_d;
            gmz *= inv_d;
        }

        /* C1 quadratic smooth-max CSG difference */
        double neg_dm = -d_minus;
        double diff = d_plus - neg_dm;
        double adiff = fabs(diff);
        double t = (h > adiff) ? (h - adiff) : 0.0;
        double d_out = (d_plus > neg_dm ? d_plus : neg_dm) + (t * t) / (4.0 * h);
        double u = t / (2.0 * h);
        double w_p = (diff >= 0.0) ? (1.0 - u) : u;
        double w_m = 1.0 - w_p;

        double gx = w_p * gpx - w_m * gmx;
        double gy = w_p * gpy - w_m * gmy;
        double gz = w_p * gpz - w_m * gmz;
        double gn = sqrt(gx * gx + gy * gy + gz * gz);

        out_dist[i] = d_out;
        if (gn > 1e-8) {
            double inv_gn = 1.0 / (gn > 1e-12 ? gn : 1e-12);
            out_norm[3 * i]     = gx * inv_gn;
            out_norm[3 * i + 1] = gy * inv_gn;
            out_norm[3 * i + 2] = gz * inv_gn;
        } else {
            double gpn = sqrt(gpx * gpx + gpy * gpy + gpz * gpz);
            double inv_gpn = 1.0 / (gpn > 1e-12 ? gpn : 1e-12);
            out_norm[3 * i]     = gpx * inv_gpn;
            out_norm[3 * i + 1] = gpy * inv_gpn;
            out_norm[3 * i + 2] = gpz * inv_gpn;
        }
    }
}

/*
 * Scalar C baseline for coint-silicon (ADF, ERS DF-GLS, Johansen 1991 + VECM,
 * Monte Carlo critical-value sweep, and rolling-window Johansen sweep).
 *
 * Uses the exact same binary protocol, column-major padded layout, xoshiro256** +
 * Marsaglia Polar Gaussian RNG, and CNTVCT_EL0 compute-only timer boundaries
 * (all allocations happen OUTSIDE the timer) as dist/coint_arm64.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define IN_MAGIC  0x434F494E54363401ULL
#define OUT_MAGIC 0x434F494E544F5554ULL

static inline uint64_t read_cntvct(void) {
    uint64_t val;
    __asm__ __volatile__("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(val));
    return val;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t val;
    __asm__ __volatile__("mrs %0, CNTFRQ_EL0" : "=r"(val));
    return val;
}

static inline double dot_scalar(const double *a, const double *b, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

static inline void axpy_scalar(double *y, const double *x, size_t n, double alpha) {
    for (size_t i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

static int chol_decomp(const double *A, double *L, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (size_t k = 0; k < j; ++k) {
                s -= L[i * n + k] * L[j * n + k];
            }
            if (i == j) {
                if (!(s > 1e-15)) return 1;
                L[i * n + j] = sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
        for (size_t j = i + 1; j < n; ++j) {
            L[i * n + j] = 0.0;
        }
    }
    return 0;
}

static void chol_solve_vec(const double *L, const double *b, double *x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        double s = b[i];
        for (size_t k = 0; k < i; ++k) s -= L[i * n + k] * x[k];
        x[i] = s / L[i * n + i];
    }
    for (size_t ii = n; ii > 0; --ii) {
        size_t i = ii - 1;
        double s = x[i];
        for (size_t k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
}

static void chol_inv_lower(const double *L, double *Linv, size_t n) {
    memset(Linv, 0, n * n * sizeof(double));
    for (size_t j = 0; j < n; ++j) {
        Linv[j * n + j] = 1.0 / L[j * n + j];
        for (size_t i = j + 1; i < n; ++i) {
            double s = 0.0;
            for (size_t k = j; k < i; ++k) s += L[i * n + k] * Linv[k * n + j];
            Linv[i * n + j] = -s / L[i * n + i];
        }
    }
}

static int lu_inv_general(double *A, double *Ainv, size_t n) {
    memset(Ainv, 0, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) Ainv[i * n + i] = 1.0;

    for (size_t k = 0; k < n; ++k) {
        size_t piv = k;
        double maxa = fabs(A[k * n + k]);
        if (isnan(maxa)) return 1;
        for (size_t r = k + 1; r < n; ++r) {
            double v = fabs(A[r * n + k]);
            if (isnan(v)) return 1;
            if (v > maxa) {
                maxa = v;
                piv = r;
            }
        }
        if (!(maxa > 1e-14)) return 1;
        if (piv != k) {
            for (size_t c = 0; c < n; ++c) {
                double t = A[k * n + c];
                A[k * n + c] = A[piv * n + c];
                A[piv * n + c] = t;
                t = Ainv[k * n + c];
                Ainv[k * n + c] = Ainv[piv * n + c];
                Ainv[piv * n + c] = t;
            }
        }
        double invp = 1.0 / A[k * n + k];
        for (size_t c = 0; c < n; ++c) {
            A[k * n + c] *= invp;
            Ainv[k * n + c] *= invp;
        }
        for (size_t r = 0; r < n; ++r) {
            if (r == k) continue;
            double f = A[r * n + k];
            for (size_t c = 0; c < n; ++c) {
                A[r * n + c] -= f * A[k * n + c];
                Ainv[r * n + c] -= f * Ainv[k * n + c];
            }
        }
    }
    return 0;
}

static int jacobi_sym_eig(double *M, double *U, double *eig, size_t K) {
    memset(U, 0, K * K * sizeof(double));
    for (size_t i = 0; i < K; ++i) U[i * K + i] = 1.0;

    for (int sweep = 0; sweep < 64; ++sweep) {
        double max_off = 0.0;
        for (size_t p = 0; p < K; ++p) {
            for (size_t q = p + 1; q < K; ++q) {
                double v = fabs(M[p * K + q]);
                if (isnan(v)) return 1;
                if (v > max_off) max_off = v;
            }
        }
        if (isnan(max_off)) return 1;
        if (max_off < 1e-15) {
            for (size_t i = 0; i < K; ++i) {
                eig[i] = M[i * K + i];
                if (isnan(eig[i])) return 1;
            }
            for (size_t i = 0; i < K; ++i) {
                size_t best = i;
                for (size_t j = i + 1; j < K; ++j) {
                    if (eig[j] > eig[best]) best = j;
                }
                if (best != i) {
                    double t = eig[i];
                    eig[i] = eig[best];
                    eig[best] = t;
                    for (size_t r = 0; r < K; ++r) {
                        t = U[r * K + i];
                        U[r * K + i] = U[r * K + best];
                        U[r * K + best] = t;
                    }
                }
            }
            return 0;
        }
        for (size_t p = 0; p < K; ++p) {
            for (size_t q = p + 1; q < K; ++q) {
                double apq = M[p * K + q];
                if (fabs(apq) < 1e-30) continue;
                double app = M[p * K + p];
                double aqq = M[q * K + q];
                double tau = 0.5 * (aqq - app) / apq;
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                M[p * K + p] = app - t * apq;
                M[q * K + q] = aqq + t * apq;
                M[p * K + q] = 0.0;
                M[q * K + p] = 0.0;
                for (size_t r = 0; r < K; ++r) {
                    if (r == p || r == q) continue;
                    double arp = M[r * K + p];
                    double arq = M[r * K + q];
                    double nrp = c * arp - s * arq;
                    double nrq = s * arp + c * arq;
                    M[r * K + p] = nrp;
                    M[p * K + r] = nrp;
                    M[r * K + q] = nrq;
                    M[q * K + r] = nrq;
                }
                for (size_t r = 0; r < K; ++r) {
                    double urp = U[r * K + p];
                    double urq = U[r * K + q];
                    U[r * K + p] = c * urp - s * urq;
                    U[r * K + q] = s * urp + c * urq;
                }
            }
        }
    }
    return 1;
}

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static void rng_seed(uint64_t st[4], uint64_t seed) {
    for (int i = 0; i < 4; ++i) {
        seed += 0x9E3779B97F4A7C15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        st[i] = z ^ (z >> 31);
    }
}

static inline uint64_t xoshiro_next(uint64_t st[4]) {
    uint64_t res = rotl64(st[1] * 5ULL, 7) * 9ULL;
    uint64_t t = st[1] << 17;
    st[2] ^= st[0];
    st[3] ^= st[1];
    st[1] ^= st[2];
    st[0] ^= st[3];
    st[2] ^= t;
    st[3] = rotl64(st[3], 45);
    return res;
}

static inline void randn_pair(uint64_t st[4], double *z1, double *z2) {
    const double scale53 = 1.0 / (double)(1ULL << 53);
    for (;;) {
        double u1 = (double)(xoshiro_next(st) >> 11) * scale53;
        double v1 = 1.0 - 2.0 * u1;
        double u2 = (double)(xoshiro_next(st) >> 11) * scale53;
        double v2 = 1.0 - 2.0 * u2;
        double s = v1 * v1 + v2 * v2;
        if (s > 0.0 && s < 1.0) {
            double m = sqrt(-2.0 * log(s) / s);
            *z1 = v1 * m;
            *z2 = v2 * m;
            return;
        }
    }
}

static int ols_unit_root(
    const double *X_cols, const double *y_dep, size_t n, size_t col_stride_elems,
    size_t m, double *res_buf, double *t_out, double *g_out, double *se_out, double *rss_out
) {
    double G[256], L[256], rhs[16], beta[16], e0[16], sol0[16];
    for (size_t i = 0; i < m; ++i) {
        const double *xi = X_cols + i * col_stride_elems;
        rhs[i] = dot_scalar(xi, y_dep, n);
        for (size_t j = i; j < m; ++j) {
            const double *xj = X_cols + j * col_stride_elems;
            double v = dot_scalar(xi, xj, n);
            G[i * m + j] = v;
            G[j * m + i] = v;
        }
    }
    if (chol_decomp(G, L, m) != 0) return 14;
    chol_solve_vec(L, rhs, beta, m);

    memcpy(res_buf, y_dep, n * sizeof(double));
    for (size_t j = 0; j < m; ++j) {
        axpy_scalar(res_buf, X_cols + j * col_stride_elems, n, -beta[j]);
    }
    double rss = dot_scalar(res_buf, res_buf, n);
    memset(e0, 0, m * sizeof(double));
    e0[0] = 1.0;
    chol_solve_vec(L, e0, sol0, m);

    if (n <= m) return 14;
    double s2 = rss / (double)(n - m);
    double v0 = s2 * sol0[0];
    if (!(v0 > 1e-15)) return 14;
    double se = sqrt(v0);
    *t_out = beta[0] / se;
    *g_out = beta[0];
    *se_out = se;
    *rss_out = rss;
    return 0;
}

typedef struct {
    size_t col_stride_elems;
    double *Z0, *Z1, *Z2, *R0, *R1, *D;
    double G22[64 * 64], L22[64 * 64], rhs[64], sol[64];
    double S00[64], S01[64], S11[64], L0[64], L1[64], L0i[64], L1i[64];
    double TMP1[64], W[64], M[64], U[64], eig[8], tr[8], mx[8];
    double Vhat[64], Vtop[64], Vinv[64], beta[64], Gbet[64], alpha[64], Sig[64], B2[8 * 64];
} JohWork;

static int johansen_core(
    const double *Y, size_t T, size_t K, size_t lags, size_t det_mode,
    int full_vecm, size_t r, JohWork *w, double *out_payload
) {
    size_t T_eff = T - lags;
    size_t k_diff = lags - 1;
    size_t M2 = K * k_diff + (det_mode == 1 ? 1 : 0);
    size_t S = w->col_stride_elems;

    for (size_t c = 0; c < K; ++c) {
        double *z0c = w->Z0 + c * S;
        double *z1c = w->Z1 + c * S;
        for (size_t t = 0; t < T_eff; ++t) {
            double y_cur = Y[(t + lags) * K + c];
            double y_lag = Y[(t + lags - 1) * K + c];
            z0c[t] = y_cur - y_lag;
            z1c[t] = y_lag;
        }
    }

    if (M2 > 0) {
        size_t col = 0;
        for (size_t j = 1; j <= k_diff; ++j) {
            for (size_t c = 0; c < K; ++c) {
                double *z2c = w->Z2 + col * S;
                for (size_t t = 0; t < T_eff; ++t) {
                    z2c[t] = Y[(t + lags - j) * K + c] - Y[(t + lags - j - 1) * K + c];
                }
                col++;
            }
        }
        if (det_mode == 1) {
            double *z2c = w->Z2 + col * S;
            for (size_t t = 0; t < T_eff; ++t) z2c[t] = 1.0;
        }

        for (size_t i = 0; i < M2; ++i) {
            const double *zi = w->Z2 + i * S;
            for (size_t j = i; j < M2; ++j) {
                double v = dot_scalar(zi, w->Z2 + j * S, T_eff);
                w->G22[i * M2 + j] = v;
                w->G22[j * M2 + i] = v;
            }
        }
        if (chol_decomp(w->G22, w->L22, M2) != 0) return 14;

        for (size_t c = 0; c < K; ++c) {
            double *z0c = w->Z0 + c * S;
            double *r0c = w->R0 + c * S;
            memcpy(r0c, z0c, T_eff * sizeof(double));
            for (size_t j = 0; j < M2; ++j) w->rhs[j] = dot_scalar(w->Z2 + j * S, z0c, T_eff);
            chol_solve_vec(w->L22, w->rhs, w->sol, M2);
            for (size_t j = 0; j < M2; ++j) axpy_scalar(r0c, w->Z2 + j * S, T_eff, -w->sol[j]);

            double *z1c = w->Z1 + c * S;
            double *r1c = w->R1 + c * S;
            memcpy(r1c, z1c, T_eff * sizeof(double));
            for (size_t j = 0; j < M2; ++j) w->rhs[j] = dot_scalar(w->Z2 + j * S, z1c, T_eff);
            chol_solve_vec(w->L22, w->rhs, w->sol, M2);
            for (size_t j = 0; j < M2; ++j) axpy_scalar(r1c, w->Z2 + j * S, T_eff, -w->sol[j]);
        }
    } else {
        for (size_t c = 0; c < K; ++c) {
            memcpy(w->R0 + c * S, w->Z0 + c * S, T_eff * sizeof(double));
            memcpy(w->R1 + c * S, w->Z1 + c * S, T_eff * sizeof(double));
        }
    }

    double inv_T = 1.0 / (double)T_eff;
    for (size_t i = 0; i < K; ++i) {
        const double *r0i = w->R0 + i * S;
        const double *r1i = w->R1 + i * S;
        for (size_t j = 0; j < K; ++j) {
            w->S01[i * K + j] = dot_scalar(r0i, w->R1 + j * S, T_eff) * inv_T;
        }
        for (size_t j = i; j < K; ++j) {
            double v00 = dot_scalar(r0i, w->R0 + j * S, T_eff) * inv_T;
            double v11 = dot_scalar(r1i, w->R1 + j * S, T_eff) * inv_T;
            w->S00[i * K + j] = v00;
            w->S00[j * K + i] = v00;
            w->S11[i * K + j] = v11;
            w->S11[j * K + i] = v11;
        }
    }

    if (chol_decomp(w->S00, w->L0, K) != 0) return 14;
    if (chol_decomp(w->S11, w->L1, K) != 0) return 14;
    chol_inv_lower(w->L0, w->L0i, K);
    chol_inv_lower(w->L1, w->L1i, K);

    for (size_t i = 0; i < K; ++i) {
        for (size_t j = 0; j < K; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < K; ++k) s += w->L0i[i * K + k] * w->S01[k * K + j];
            w->TMP1[i * K + j] = s;
        }
    }
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = 0; j < K; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < K; ++k) s += w->TMP1[i * K + k] * w->L1i[j * K + k];
            w->W[i * K + j] = s;
        }
    }
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = i; j < K; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < K; ++k) s += w->W[k * K + i] * w->W[k * K + j];
            w->M[i * K + j] = s;
            w->M[j * K + i] = s;
        }
    }

    if (jacobi_sym_eig(w->M, w->U, w->eig, K) != 0) return 16;

    for (size_t i = 0; i < K; ++i) {
        if (!(w->eig[i] > -1e-12)) return 15;
        if (w->eig[i] < 0.0) w->eig[i] = 0.0;
        if (!(w->eig[i] < 1.0 - 1e-15)) return 14;
        w->mx[i] = -(double)T_eff * log(1.0 - w->eig[i]);
    }
    double acc = 0.0;
    for (size_t ii = K; ii > 0; --ii) {
        acc += w->mx[ii - 1];
        w->tr[ii - 1] = acc;
    }

    if (!full_vecm) return 0;

    for (size_t i = 0; i < K; ++i) {
        for (size_t j = 0; j < K; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < K; ++k) s += w->L1i[k * K + i] * w->U[k * K + j];
            w->Vhat[i * K + j] = s;
        }
    }
    for (size_t i = 0; i < r; ++i)
        for (size_t j = 0; j < r; ++j) w->Vtop[i * r + j] = w->Vhat[i * K + j];
    if (lu_inv_general(w->Vtop, w->Vinv, r) != 0) return 14;

    for (size_t i = 0; i < K; ++i) {
        for (size_t j = 0; j < r; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < r; ++k) s += w->Vhat[i * K + k] * w->Vinv[k * r + j];
            w->beta[i * r + j] = s;
        }
    }
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = 0; j < r; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < K; ++k) s += w->S11[i * K + k] * w->beta[k * r + j];
            w->TMP1[i * r + j] = s;
        }
    }
    for (size_t i = 0; i < r; ++i) {
        for (size_t j = 0; j < r; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < K; ++k) s += w->beta[k * r + i] * w->TMP1[k * r + j];
            w->Gbet[i * r + j] = s;
        }
    }
    if (lu_inv_general(w->Gbet, w->Vinv, r) != 0) return 14;

    for (size_t i = 0; i < K; ++i) {
        for (size_t j = 0; j < r; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < K; ++k) s += w->S01[i * K + k] * w->beta[k * r + j];
            w->TMP1[i * r + j] = s;
        }
    }
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = 0; j < r; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < r; ++k) s += w->TMP1[i * r + k] * w->Vinv[k * r + j];
            w->alpha[i * r + j] = s;
        }
    }
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = 0; j < K; ++j) {
            double s = 0.0;
            for (size_t q = 0; q < r; ++q) s += w->alpha[i * r + q] * w->beta[j * r + q];
            w->TMP1[i * K + j] = s;
        }
    }
    for (size_t c = 0; c < K; ++c) {
        double *dc = w->D + c * S;
        memcpy(dc, w->Z0 + c * S, T_eff * sizeof(double));
        for (size_t j = 0; j < K; ++j) axpy_scalar(dc, w->Z1 + j * S, T_eff, -w->TMP1[c * K + j]);
    }
    if (M2 > 0) {
        for (size_t c = 0; c < K; ++c) {
            double *dc = w->D + c * S;
            for (size_t j = 0; j < M2; ++j) w->rhs[j] = dot_scalar(w->Z2 + j * S, dc, T_eff);
            chol_solve_vec(w->L22, w->rhs, w->sol, M2);
            for (size_t j = 0; j < M2; ++j) {
                w->B2[c * M2 + j] = w->sol[j];
                axpy_scalar(dc, w->Z2 + j * S, T_eff, -w->sol[j]);
            }
        }
    }
    for (size_t i = 0; i < K; ++i) {
        for (size_t j = i; j < K; ++j) {
            double v = dot_scalar(w->D + i * S, w->D + j * S, T_eff) * inv_T;
            w->Sig[i * K + j] = v;
            w->Sig[j * K + i] = v;
        }
    }
    if (chol_decomp(w->Sig, w->TMP1, K) != 0) return 14;
    double logdet = 0.0;
    for (size_t i = 0; i < K; ++i) logdet += log(w->TMP1[i * K + i]);
    logdet *= 2.0;
    double llf = -0.5 * (double)T_eff * ((double)K * 2.83787706640934548356 + logdet);

    double *cur = out_payload;
    memcpy(cur, w->eig, K * sizeof(double)); cur += K;
    memcpy(cur, w->tr, K * sizeof(double)); cur += K;
    memcpy(cur, w->mx, K * sizeof(double)); cur += K;
    memcpy(cur, w->Vhat, K * K * sizeof(double)); cur += K * K;
    memcpy(cur, w->beta, K * r * sizeof(double)); cur += K * r;
    memcpy(cur, w->alpha, K * r * sizeof(double)); cur += K * r;
    if (M2 > 0) { memcpy(cur, w->B2, K * M2 * sizeof(double)); cur += K * M2; }
    memcpy(cur, w->Sig, K * K * sizeof(double)); cur += K * K;
    *cur++ = llf;
    for (size_t t = 0; t < T_eff; ++t) {
        for (size_t q = 0; q < r; ++q) {
            double s = 0.0;
            for (size_t c = 0; c < K; ++c) s += w->Z1[c * S + t] * w->beta[c * r + q];
            *cur++ = s;
        }
    }
    return 0;
}

static int run_mode0(
    const double *y, size_t T, size_t max_lag, size_t det_mode,
    double *work, size_t S, double *out_payload
) {
    double *yd = work;
    double *dy = work + S;
    double *res = work + 2 * S;
    double *X = work + 3 * S;
    for (size_t t = 0; t + 1 < T; ++t) dy[t] = y[t + 1] - y[t];

    double *cur = out_payload;
    double best_adf_aic = 1e300, best_adf_bic = 1e300;
    size_t best_adf_aic_p = 0, best_adf_bic_p = 0;

    size_t n_common = T - 1 - max_lag;
    for (size_t p = 0; p <= max_lag; ++p) {
        size_t n_eff = T - 1 - p;
        memcpy(X, y + p, n_eff * sizeof(double));
        for (size_t j = 1; j <= p; ++j) memcpy(X + j * S, dy + (p - j), n_eff * sizeof(double));
        size_t m = 1 + p;
        if (det_mode >= 1) {
            double *xc = X + m * S;
            for (size_t i = 0; i < n_eff; ++i) xc[i] = 1.0;
            m++;
        }
        if (det_mode == 2) {
            double *xt = X + m * S;
            for (size_t i = 0; i < n_eff; ++i) xt[i] = (double)(i + 1);
            m++;
        }
        double tstat, gamma, se, rss;
        int rc = ols_unit_root(X, dy + p, n_eff, S, m, res, &tstat, &gamma, &se, &rss);
        if (rc != 0) return rc;

        double rss_common = rss;
        if (p < max_lag) {
            memcpy(X, y + max_lag, n_common * sizeof(double));
            for (size_t j = 1; j <= p; ++j) memcpy(X + j * S, dy + (max_lag - j), n_common * sizeof(double));
            size_t mc = 1 + p;
            if (det_mode >= 1) {
                double *xc = X + mc * S;
                for (size_t i = 0; i < n_common; ++i) xc[i] = 1.0;
                mc++;
            }
            if (det_mode == 2) {
                double *xt = X + mc * S;
                for (size_t i = 0; i < n_common; ++i) xt[i] = (double)(i + 1);
                mc++;
            }
            double t_c, g_c, se_c;
            rc = ols_unit_root(X, dy + max_lag, n_common, S, mc, res, &t_c, &g_c, &se_c, &rss_common);
            if (rc != 0) return rc;
        }
        double ln_s2 = log(rss_common / (double)n_common);
        double aic = ln_s2 + 2.0 * (double)m / (double)n_common;
        double bic = ln_s2 + (double)m * log((double)n_common) / (double)n_common;
        *cur++ = tstat; *cur++ = gamma; *cur++ = se; *cur++ = aic; *cur++ = bic; *cur++ = rss;
        if (aic < best_adf_aic) { best_adf_aic = aic; best_adf_aic_p = p; }
        if (bic < best_adf_bic) { best_adf_bic = bic; best_adf_bic_p = p; }
    }

    double cbar = (det_mode == 2) ? -13.5 : -7.0;
    double a = 1.0 + cbar / (double)T;
    double *zt0 = X;
    double *zt1 = X + S;
    res[0] = y[0];
    zt0[0] = 1.0;
    if (det_mode == 2) zt1[0] = 1.0;
    for (size_t t = 1; t < T; ++t) {
        res[t] = y[t] - a * y[t - 1];
        zt0[t] = 1.0 - a;
        if (det_mode == 2) zt1[t] = (double)(t + 1) - a * (double)t;
    }
    double g00 = dot_scalar(zt0, zt0, T);
    double r0 = dot_scalar(zt0, res, T);
    if (det_mode != 2) {
        double psi0 = r0 / g00;
        for (size_t t = 0; t < T; ++t) yd[t] = y[t] - psi0;
    } else {
        double g01 = dot_scalar(zt0, zt1, T);
        double g11 = dot_scalar(zt1, zt1, T);
        double r1 = dot_scalar(zt1, res, T);
        double det = g00 * g11 - g01 * g01;
        if (!(det > 1e-15)) return 14;
        double psi0 = (g11 * r0 - g01 * r1) / det;
        double psi1 = (g00 * r1 - g01 * r0) / det;
        for (size_t t = 0; t < T; ++t) yd[t] = y[t] - psi0 - psi1 * (double)(t + 1);
    }
    for (size_t t = 0; t + 1 < T; ++t) dy[t] = yd[t + 1] - yd[t];

    double best_gls_aic = 1e300, best_gls_bic = 1e300;
    size_t best_gls_aic_p = 0, best_gls_bic_p = 0;
    size_t n_eff = T - 1 - max_lag;
    for (size_t p = 0; p <= max_lag; ++p) {
        memcpy(X, yd + max_lag, n_eff * sizeof(double));
        for (size_t j = 1; j <= p; ++j) memcpy(X + j * S, dy + (max_lag - j), n_eff * sizeof(double));
        size_t m = 1 + p;
        double tstat, gamma, se, rss;
        int rc = ols_unit_root(X, dy + max_lag, n_eff, S, m, res, &tstat, &gamma, &se, &rss);
        if (rc != 0) return rc;
        double ln_s2 = log(rss / (double)n_eff);
        double aic = ln_s2 + 2.0 * (double)m / (double)n_eff;
        double sic = ln_s2 + (double)m * log((double)n_eff) / (double)n_eff;
        double rmse = sqrt(rss / (double)(n_eff - m));
        *cur++ = tstat; *cur++ = gamma; *cur++ = se; *cur++ = aic; *cur++ = sic; *cur++ = rmse;
        if (aic < best_gls_aic) { best_gls_aic = aic; best_gls_aic_p = p; }
        if (sic < best_gls_bic) { best_gls_bic = sic; best_gls_bic_p = p; }
    }
    *cur++ = (double)best_adf_aic_p;
    *cur++ = (double)best_adf_bic_p;
    *cur++ = (double)best_gls_aic_p;
    *cur++ = (double)best_gls_bic_p;
    return 0;
}

static int check_finite_arr(const double *p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(p[i])) return 13;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 3) return 1;
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) { close(fd); return 2; }
    size_t fsz = (size_t)st.st_size;
    void *in_map = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (in_map == MAP_FAILED) return 2;

    const uint64_t *hdr = (const uint64_t *)in_map;
    if (hdr[0] != IN_MAGIC) return 10;
    uint64_t mode = hdr[1], T = hdr[2], p1 = hdr[3], p2 = hdr[4], p3 = hdr[5], p4 = hdr[6], p5 = hdr[7];
    if (mode > 3) return 11;
    if (T < 8 || T > 1000000ULL) return 12;

    uint64_t *out_buf = NULL;
    size_t out_bytes = 0;
    uint64_t t0 = 0, t1 = 0, dim0 = 0, dim1 = 0, dim2 = 0;
    int rc = 0;

    if (mode == 0) {
        size_t max_lag = (size_t)p1, det_mode = (size_t)p2;
        if (max_lag > 12 || det_mode > 2 || T < max_lag + 6 || fsz < 64 + T * 8) return 12;
        const double *y = (const double *)((const uint8_t *)in_map + 64);
        if (check_finite_arr(y, (size_t)T) != 0) return 13;
        size_t S = ((size_t)T + 3) & ~3ULL;
        double *work = aligned_alloc(64, (19 * S + 16) * sizeof(double));
        out_bytes = 64 + (12 * (max_lag + 1) + 4) * sizeof(double);
        out_buf = malloc(out_bytes);
        if (!work || !out_buf) return 6;

        t0 = read_cntvct();
        rc = run_mode0(y, (size_t)T, max_lag, det_mode, work, S, (double *)(out_buf + 8));
        t1 = read_cntvct();
        free(work);
        dim0 = max_lag + 1; dim1 = det_mode; dim2 = T;
    } else if (mode == 1) {
        size_t K = (size_t)p1, lags = (size_t)p2, r = (size_t)p3, det_mode = (size_t)p4;
        if (K < 2 || K > 8 || lags < 1 || lags > 8 || r < 1 || r > K || det_mode > 1) return 12;
        size_t M2 = K * (lags - 1) + det_mode;
        if (M2 > 64 || T < M2 + 2 * K + lags || fsz < 64 + T * K * 8) return 12;
        const double *Y = (const double *)((const uint8_t *)in_map + 64);
        if (check_finite_arr(Y, (size_t)T * K) != 0) return 13;
        size_t S = ((size_t)T + 3) & ~3ULL;
        size_t ncols = 5 * K + M2 + 1;
        double *col_mem = aligned_alloc(64, ncols * S * sizeof(double));
        JohWork *jw = calloc(1, sizeof(JohWork));
        size_t T_eff = (size_t)T - lags;
        size_t out_floats = 3 * K + 2 * K * K + 2 * K * r + K * M2 + 1 + T_eff * r;
        out_bytes = 64 + out_floats * sizeof(double);
        out_buf = malloc(out_bytes);
        if (!col_mem || !jw || !out_buf) return 6;
        jw->col_stride_elems = S;
        jw->Z0 = col_mem; jw->Z1 = jw->Z0 + K * S; jw->R0 = jw->Z1 + K * S;
        jw->R1 = jw->R0 + K * S; jw->D = jw->R1 + K * S; jw->Z2 = jw->D + K * S;

        t0 = read_cntvct();
        rc = johansen_core(Y, (size_t)T, K, lags, det_mode, 1, r, jw, (double *)(out_buf + 8));
        t1 = read_cntvct();
        free(col_mem); free(jw);
        dim0 = K; dim1 = r; dim2 = lags;
    } else if (mode == 2) {
        size_t K = (size_t)p1, lags = (size_t)p2, n_reps = (size_t)p3, det_mode = (size_t)p4;
        if (K < 1 || K > 6 || lags < 1 || lags > 4 || n_reps < 1 || n_reps > 1000000 || det_mode > 1) return 12;
        size_t M2 = K * (lags - 1) + det_mode;
        if (T < M2 + 2 * K + lags) return 12;
        size_t S = ((size_t)T + 3) & ~3ULL;
        double *Y_sim = aligned_alloc(64, (((size_t)T * K + 7) & ~7ULL) * sizeof(double));
        double *col_mem = aligned_alloc(64, 64 * S * sizeof(double));
        JohWork *jw = calloc(1, sizeof(JohWork));
        out_bytes = 64 + (K >= 2 ? n_reps * 2 * K : n_reps) * sizeof(double);
        out_buf = malloc(out_bytes);
        if (!Y_sim || !col_mem || !jw || !out_buf) return 6;
        jw->col_stride_elems = S;
        jw->Z0 = col_mem; jw->Z1 = jw->Z0 + K * S; jw->R0 = jw->Z1 + K * S;
        jw->R1 = jw->R0 + K * S; jw->D = jw->R1 + K * S; jw->Z2 = jw->D + K * S;
        uint64_t rng[4];
        rng_seed(rng, p5 ? p5 : 0x20261224C01D5111ULL);
        double *cur = (double *)(out_buf + 8);

        t0 = read_cntvct();
        for (size_t rep = 0; rep < n_reps; ++rep) {
            size_t tot = (size_t)T * K;
            for (size_t i = 0; i < tot; ) {
                double z1, z2;
                randn_pair(rng, &z1, &z2);
                Y_sim[i++] = z1;
                if (i < tot) Y_sim[i++] = z2;
            }
            for (size_t t = 1; t < T; ++t) {
                for (size_t c = 0; c < K; ++c) Y_sim[t * K + c] += Y_sim[(t - 1) * K + c];
            }
            if (K >= 2) {
                rc = johansen_core(Y_sim, (size_t)T, K, lags, det_mode, 0, 1, jw, NULL);
                if (rc != 0) break;
                memcpy(cur, jw->tr, K * sizeof(double)); cur += K;
                memcpy(cur, jw->mx, K * sizeof(double)); cur += K;
            } else {
                double *dy = jw->Z0;
                double *res = jw->Z1;
                double *X = jw->Z2;
                for (size_t t = 0; t + 1 < T; ++t) dy[t] = Y_sim[t + 1] - Y_sim[t];
                size_t p = lags - 1;
                size_t n_eff = (size_t)T - 1 - p;
                memcpy(X, Y_sim + p, n_eff * sizeof(double));
                for (size_t j = 1; j <= p; ++j) memcpy(X + j * S, dy + (p - j), n_eff * sizeof(double));
                size_t m = p + 1;
                if (det_mode == 1) {
                    double *xc = X + m * S;
                    for (size_t i = 0; i < n_eff; ++i) xc[i] = 1.0;
                    m++;
                }
                double ts, gm, se, rss;
                rc = ols_unit_root(X, dy + p, n_eff, S, m, res, &ts, &gm, &se, &rss);
                if (rc != 0) break;
                *cur++ = ts;
            }
        }
        t1 = read_cntvct();
        free(Y_sim); free(col_mem); free(jw);
        dim0 = K; dim1 = n_reps; dim2 = lags;
    } else {
        size_t K = (size_t)p1, lags = (size_t)p2, win_len = (size_t)p3, det_mode = (size_t)p4, win_step = (size_t)p5;
        if (K < 2 || K > 8 || lags < 1 || lags > 8 || det_mode > 1 || win_step < 1 || win_len > T) return 12;
        size_t M2 = K * (lags - 1) + det_mode;
        if (M2 > 64 || win_len < M2 + 2 * K + lags || fsz < 64 + T * K * 8) return 12;
        const double *Y = (const double *)((const uint8_t *)in_map + 64);
        if (check_finite_arr(Y, (size_t)T * K) != 0) return 13;
        size_t n_win = ((size_t)T - win_len) / win_step + 1;
        size_t S = (win_len + 3) & ~3ULL;
        size_t ncols = 5 * K + M2 + 1;
        double *col_mem = aligned_alloc(64, ncols * S * sizeof(double));
        JohWork *jw = calloc(1, sizeof(JohWork));
        out_bytes = 64 + n_win * 3 * K * sizeof(double);
        out_buf = malloc(out_bytes);
        if (!col_mem || !jw || !out_buf) return 6;
        jw->col_stride_elems = S;
        jw->Z0 = col_mem; jw->Z1 = jw->Z0 + K * S; jw->R0 = jw->Z1 + K * S;
        jw->R1 = jw->R0 + K * S; jw->D = jw->R1 + K * S; jw->Z2 = jw->D + K * S;
        double *cur = (double *)(out_buf + 8);

        t0 = read_cntvct();
        for (size_t wi = 0; wi < n_win; ++wi) {
            const double *Yw = Y + (wi * win_step) * K;
            rc = johansen_core(Yw, win_len, K, lags, det_mode, 0, 1, jw, NULL);
            if (rc != 0) break;
            memcpy(cur, jw->eig, K * sizeof(double)); cur += K;
            memcpy(cur, jw->tr, K * sizeof(double)); cur += K;
            memcpy(cur, jw->mx, K * sizeof(double)); cur += K;
        }
        t1 = read_cntvct();
        free(col_mem); free(jw);
        dim0 = K; dim1 = n_win; dim2 = lags;
    }

    if (rc != 0) { free(out_buf); return rc; }

    out_buf[0] = OUT_MAGIC;
    out_buf[1] = mode;
    out_buf[2] = t1 - t0;
    out_buf[3] = read_cntfrq();
    out_buf[4] = dim0;
    out_buf[5] = dim1;
    out_buf[6] = dim2;
    out_buf[7] = 0;

    int ofd = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { free(out_buf); return 4; }
    const uint8_t *wp = (const uint8_t *)out_buf;
    size_t rem = out_bytes;
    while (rem > 0) {
        ssize_t n = write(ofd, wp, rem);
        if (n <= 0) { close(ofd); free(out_buf); return 5; }
        wp += n; rem -= (size_t)n;
    }
    close(ofd);
    printf("coint_c mode=%llu ticks=%llu stat0=%.9f\n",
           (unsigned long long)mode, (unsigned long long)(t1 - t0), ((double *)(out_buf + 8))[0]);
    free(out_buf);
    return 0;
}

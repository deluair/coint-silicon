#!/usr/bin/env python3
"""Parity verification (vs live StataNow SE + Python statsmodels) and interleaved benchmarks.

Runs:
  1. Multi-oracle FP64 parity on Johansen & Juselius (1990) Danish Money Demand AND
     live FRED US KPSW (1991) Balanced-Growth (1947Q1-2026Q3) across ADF, ERS DF-GLS,
     Johansen eigenvalues/Trace/Max-Eig, full VECM (beta, alpha, Gamma, const, Sigma,
     log-likelihood), rolling-window Johansen, and 10,000-rep Monte Carlo sweeps.
  2. Interleaved equal-rep compute-only benchmarks (CNTVCT_EL0/CNTFRQ_EL0 for native
     engines; perf_counter for statsmodels) across ARM64 NEON, NEON-C, Scalar-C,
     and statsmodels on matched workloads.
  3. Writes structured results (zero local paths, LF endings) to `data/benchmark_results.json`.
"""

from __future__ import annotations

import ctypes
import datetime as dt
import json
import math
import pathlib
import platform
import re
import statistics
import struct
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BIN_ARM64 = ROOT / "dist" / "coint_arm64"
BIN_C_SIMD = ROOT / "build" / "coint_c_simd"
BIN_C_SCALAR = ROOT / "build" / "coint_c"
STATA_BIN = pathlib.Path("/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se")

IN_MAGIC = 0x434F494E54363401
OUT_MAGIC = 0x434F494E544F5554


def _sysctl(key: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _compiler_version() -> str:
    try:
        return subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _run_native(bin_path: pathlib.Path, payload: bytes, td: pathlib.Path, tag: str) -> tuple[tuple[int, ...], np.ndarray, float]:
    inp = td / f"{tag}.in"
    outp = td / f"{tag}.out"
    inp.write_bytes(payload)
    t0 = time.perf_counter()
    subprocess.run([str(bin_path), str(inp), str(outp)], capture_output=True, check=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    raw = outp.read_bytes()
    hdr = struct.unpack("<QQQQQQQQ", raw[:64])
    if hdr[0] != OUT_MAGIC or hdr[7] != 0:
        raise RuntimeError(f"Bad output header from {bin_path.name}: {hdr}")
    arr = np.frombuffer(raw[64:], dtype=np.float64).copy()
    return hdr, arr, wall_ms


def _unpack_mode1(arr: np.ndarray, T: int, K: int, lags: int, r: int, det_mode: int) -> dict[str, np.ndarray | float]:
    M2 = K * (lags - 1) + det_mode
    T_eff = T - lags
    off = 0
    eig = arr[off : off + K]; off += K
    tr = arr[off : off + K]; off += K
    mx = arr[off : off + K]; off += K
    vhat = arr[off : off + K * K].reshape(K, K); off += K * K
    beta = arr[off : off + K * r].reshape(K, r); off += K * r
    alpha = arr[off : off + K * r].reshape(K, r); off += K * r
    b2 = arr[off : off + K * M2].reshape(K, M2) if M2 > 0 else np.empty((K, 0)); off += K * M2
    sig = arr[off : off + K * K].reshape(K, K); off += K * K
    llf = float(arr[off]); off += 1
    ect = arr[off : off + T_eff * r].reshape(T_eff, r)
    return {
        "eig": eig, "trace": tr, "maxeig": mx, "vhat": vhat,
        "beta": beta, "alpha": alpha, "b2": b2, "sigma": sig, "llf": llf, "ect": ect,
    }


def _max_mixed_err(got: np.ndarray | float, ref: np.ndarray | float) -> float:
    """Mixed (bounded) error: |got - ref| / max(1, |ref|) (absolute for |ref|<1, relative for |ref|>=1)."""
    g = np.asarray(got, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    denom = np.maximum(1.0, np.abs(r))
    return float(np.max(np.abs(g - r) / denom))


def _max_true_rel_err(got: np.ndarray | float, ref: np.ndarray | float) -> float:
    """True elementwise relative error: max(|got - ref| / |ref|) over nonzero |ref|."""
    g = np.asarray(got, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    mask = np.abs(r) > 0.0
    if not np.any(mask):
        return 0.0
    return float(np.max(np.abs(g[mask] - r[mask]) / np.abs(r[mask])))


def _dfgls_numpy_oracle(y: np.ndarray, max_lag: int, trend: bool) -> np.ndarray:
    """Independent NumPy ERS (1996) DF-GLS oracle matching Stata `dfgls` fixed sample."""
    T = len(y)
    cbar = -13.5 if trend else -7.0
    a = 1.0 + cbar / T
    yt = np.empty(T, dtype=np.float64)
    yt[0] = y[0]
    yt[1:] = y[1:] - a * y[:-1]
    Z = np.column_stack([np.ones(T), np.arange(1, T + 1, dtype=np.float64)]) if trend else np.ones((T, 1))
    Zt = np.empty_like(Z)
    Zt[0] = Z[0]
    Zt[1:] = Z[1:] - a * Z[:-1]
    psi, *_ = np.linalg.lstsq(Zt, yt, rcond=None)
    yd = y - np.einsum("ij,j->i", Z, psi)
    dy = np.diff(yd)
    dep = dy[max_lag:]
    n_eff = len(dep)
    out = np.zeros(max_lag + 1, dtype=np.float64)
    for p in range(max_lag + 1):
        cols = [yd[max_lag : T - 1]]
        for j in range(1, p + 1):
            cols.append(dy[max_lag - j : T - 1 - j])
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, dep, rcond=None)
        res = dep - np.einsum("ij,j->i", X, beta)
        s2 = float(np.dot(res, res)) / (n_eff - X.shape[1])
        xtx = np.einsum("ki,kj->ij", X, X)
        inv00 = float(np.linalg.inv(xtx)[0, 0])
        out[p] = beta[0] / math.sqrt(s2 * inv00)
    return out


def _run_stata_oracle(den_csv: pathlib.Path, fred_csv: pathlib.Path) -> dict | None:
    """Run live StataNow SE (`dfuller`, `dfgls`, `vecrank`, `vec`) on both datasets."""
    if not STATA_BIN.exists():
        return None
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        do_file = td_p / "oracle.do"
        do_file.write_text(
            f"""
version 19.5
display "STATA_VER=" c(stata_version)

// --- 1. Denmark JJ (1990) ---
import delimited using "{den_csv.resolve()}", clear asdouble
gen t = _n
tsset t
forvalues p = 0/4 {{
    qui dfuller lrm, lags(`p')
    display "DEN_ADF_C_" `p' "=" %22.16f r(Zt)
    qui dfuller lrm, lags(`p') trend
    display "DEN_ADF_CT_" `p' "=" %22.16f r(Zt)
}}
qui dfgls lrm, maxlag(4)
matrix r = r(results)
forvalues row = 1/4 {{
    local lag = r[`row', 1]
    display "DEN_DFGLS_T_" `lag' "=" %22.16f r[`row', 5]
}}
qui dfgls lrm, maxlag(4) notrend
matrix r0 = r(results)
forvalues row = 1/4 {{
    local lag = r0[`row', 1]
    display "DEN_DFGLS_C_" `lag' "=" %22.16f r0[`row', 5]
}}
qui vecrank lrm lry ibo ide, lags(2) trend(constant) max
matrix ev = e(lambda)
matrix tr = e(trace)
matrix mx = e(max)
forvalues i = 1/4 {{
    display "DEN_EIG_" `i' "=" %22.16f ev[1, `i']
    display "DEN_TR_" `i' "=" %22.16f tr[1, `i']
    display "DEN_MX_" `i' "=" %22.16f mx[1, `i']
}}
qui vec lrm lry ibo ide, lags(2) rank(1) trend(constant)
matrix B = e(beta)
matrix A = e(alpha)
display "DEN_LLF=" %22.16f e(ll)
forvalues i = 1/4 {{
    display "DEN_BETA_" `i' "=" %22.16f B[1, `i']
    display "DEN_ALPHA_" `i' "=" %22.16f A[1, `i']
}}

// --- 2. US FRED KPSW (1991) ---
import delimited using "{fred_csv.resolve()}", clear asdouble
gen t = _n
tsset t
forvalues p = 0/8 {{
    qui dfuller log_y, lags(`p') trend
    display "FRED_ADF_CT_" `p' "=" %22.16f r(Zt)
}}
qui dfgls log_y, maxlag(8)
matrix rf = r(results)
forvalues row = 1/8 {{
    local lag = rf[`row', 1]
    display "FRED_DFGLS_T_" `lag' "=" %22.16f rf[`row', 5]
}}
qui vecrank log_y log_c log_i, lags(2) trend(constant) max
matrix evf = e(lambda)
matrix trf = e(trace)
matrix mxf = e(max)
forvalues i = 1/3 {{
    display "FRED_EIG_" `i' "=" %22.16f evf[1, `i']
    display "FRED_TR_" `i' "=" %22.16f trf[1, `i']
    display "FRED_MX_" `i' "=" %22.16f mxf[1, `i']
}}
qui vec log_y log_c log_i, lags(2) rank(2) trend(constant)
matrix Bf = e(beta)
matrix Af = e(alpha)
display "FRED_LLF=" %22.16f e(ll)
forvalues i = 1/3 {{
    display "FRED_BETA1_" `i' "=" %22.16f Bf[1, `i']
    display "FRED_BETA2_" `i' "=" %22.16f Bf[1, `i'+4]
    display "FRED_ALPHA1_" `i' "=" %22.16f Af[1, `i'*2-1]
    display "FRED_ALPHA2_" `i' "=" %22.16f Af[1, `i'*2]
}}
""",
            encoding="utf-8",
            newline="\n",
        )
        subprocess.run([str(STATA_BIN), "-b", "do", str(do_file)], cwd=td, check=True)
        log_text = (td_p / "oracle.log").read_text(encoding="utf-8", errors="replace")

    vals: dict[str, float] = {}
    ver = "unknown"
    for line in log_text.splitlines():
        m_v = re.match(r"^STATA_VER=(\S+)", line.strip())
        if m_v:
            ver = m_v.group(1)
            continue
        m = re.match(r"^([A-Z0-9_]+)=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)$", line.strip())
        if m:
            vals[m.group(1)] = float(m.group(2))
    return {"version": f"StataNow {ver} SE", "values": vals}


def _classify_parity(err: float) -> str:
    if not math.isfinite(err):
        return "FAIL"
    if err < 1e-11:
        return "A"
    if err < 1e-8:
        return "B"
    if err < 1e-5:
        return "C"
    return "FAIL"


def _measure_log_ulp_fused() -> dict:
    """Measure exact max ULP bound of `_log_f64` using hardware IEEE-754 fused `fma`.

    Calls macOS libSystem `fma(a, b, c)` (emits hardware ARM64 `fmadd`) for every fused
    multiply-add emitted in `silicon/build_coint.py:emit_log_f64` so rounding matches the
    native ARM64 routine bit-for-bit.
    """
    libm = ctypes.CDLL(None)
    c_fma = libm.fma
    c_fma.argtypes = (ctypes.c_double, ctypes.c_double, ctypes.c_double)
    c_fma.restype = ctypes.c_double

    LN2_HI = 0.693147180369123816490
    LN2_LO = 1.90821492927058770002e-10
    SQRT2 = 1.4142135623730950488016887242097
    COEFFS = tuple(1.0 / float(k) for k in (17, 15, 13, 11, 9, 7, 5, 3))

    def _log_fused(x: float) -> float:
        bits = struct.unpack("<Q", struct.pack("<d", x))[0]
        e = ((bits >> 52) & 0x7FF) - 1023
        m = struct.unpack("<d", struct.pack("<Q", (bits & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000))[0]
        if m >= SQRT2:
            m *= 0.5
            e += 1
        u = (m - 1.0) / (m + 1.0)
        w = u * u
        p = 1.0 / 19.0
        for ck in COEFFS:
            p = c_fma(w, p, ck)
        two_u = u * 2.0
        two_u_w = two_u * w
        ln_m = c_fma(two_u_w, p, two_u)
        ef = float(e)
        d3 = c_fma(ef, LN2_LO, ln_m)
        return float(c_fma(ef, LN2_HI, d3))

    rng = np.random.default_rng(20261224)
    xs = np.concatenate([
        np.exp(rng.uniform(-50.0, 50.0, 40000)),
        np.linspace(1e-12, 1.0, 30000),
        np.linspace(0.5, 2.0, 30000),
    ])
    max_ulp = 0
    max_rel = 0.0
    for x in xs:
        fx = float(x)
        got = _log_fused(fx)
        ref = math.log(fx)
        b1 = struct.unpack("<q", struct.pack("<d", got))[0]
        b2 = struct.unpack("<q", struct.pack("<d", ref))[0]
        ulp = abs(b1 - b2)
        max_ulp = max(max_ulp, ulp)
        if ref != 0.0:
            max_rel = max(max_rel, abs(got - ref) / abs(ref))
    return {
        "arithmetic_model": "hardware IEEE-754 fused multiply-add (libSystem fma matching ARM64 fmadd_d bit-for-bit)",
        "samples_tested": len(xs),
        "max_ulp": int(max_ulp),
        "max_rel_err": float(max_rel),
    }


def _interleaved_native_bench(payload: bytes, trials: int, td: pathlib.Path, tag: str) -> dict:
    """Run interleaved equal-rep trials across ARM64, NEON-C, and Scalar-C."""
    engines = [("arm64_neon", BIN_ARM64), ("c_neon", BIN_C_SIMD), ("c_scalar", BIN_C_SCALAR)]
    inp = td / f"{tag}.in"
    inp.write_bytes(payload)

    # Warmup (1 rep each)
    for name, bp in engines:
        outp = td / f"{tag}_{name}_w.out"
        subprocess.run([str(bp), str(inp), str(outp)], capture_output=True, check=True)

    compute_ms: dict[str, list[float]] = {k: [] for k, _ in engines}
    wall_ms: dict[str, list[float]] = {k: [] for k, _ in engines}
    cntfrq_seen: dict[str, int] = {}

    for t in range(trials):
        # Rotate order every trial to eliminate thermal/drift bias
        order = engines[t % 3 :] + engines[: t % 3]
        for name, bp in order:
            outp = td / f"{tag}_{name}.out"
            t0 = time.perf_counter()
            subprocess.run([str(bp), str(inp), str(outp)], capture_output=True, check=True)
            w_ms = (time.perf_counter() - t0) * 1000.0
            hdr = struct.unpack("<QQQQQQQQ", outp.read_bytes()[:64])
            c_ms = (hdr[2] / hdr[3]) * 1000.0
            compute_ms[name].append(c_ms)
            wall_ms[name].append(w_ms)
            cntfrq_seen[name] = int(hdr[3])

    out = {}
    for name, _ in engines:
        vals = sorted(compute_ms[name])
        wvals = sorted(wall_ms[name])
        q25 = float(np.quantile(vals, 0.25))
        q75 = float(np.quantile(vals, 0.75))
        out[name] = {
            "median_ms": float(statistics.median(vals)),
            "mean_ms": float(statistics.mean(vals)),
            "min_ms": float(vals[0]),
            "max_ms": float(vals[-1]),
            "iqr_ms": float(q75 - q25),
            "wall_median_ms": float(statistics.median(wvals)),
            "cntfrq_hz": cntfrq_seen[name],
            "trials": trials,
        }
    return out


def _bench_statsmodels_mc_johansen(T: int, K: int, lags: int, n_reps: int, trials: int = 3) -> dict:
    """Matched Python/statsmodels Johansen Monte Carlo timing (exact same n_reps!)."""
    rng = np.random.default_rng(20261224)
    # Pre-generate all draws? No: include RNG + cumsum + coint_johansen inside compute timer (exact match to native!).
    times = []
    for _ in range(trials):
        t0 = time.perf_counter()
        for _r in range(n_reps):
            Y = np.cumsum(rng.standard_normal((T, K)), axis=0)
            coint_johansen(Y, det_order=0, k_ar_diff=lags - 1)
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": float(statistics.median(times)),
        "min_ms": float(min(times)),
        "max_ms": float(max(times)),
        "trials": trials,
        "matched_reps": n_reps,
    }


def _bench_statsmodels_mc_adf(T: int, p: int, n_reps: int, trials: int = 3) -> dict:
    """Matched Python/statsmodels ADF Monte Carlo timing (exact same n_reps!)."""
    rng = np.random.default_rng(20261224)
    times = []
    for _ in range(trials):
        t0 = time.perf_counter()
        for _r in range(n_reps):
            y = np.cumsum(rng.standard_normal(T))
            adfuller(y, maxlag=p, regression="c", autolag=None)
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": float(statistics.median(times)),
        "min_ms": float(min(times)),
        "max_ms": float(max(times)),
        "trials": trials,
        "matched_reps": n_reps,
    }


def _bench_statsmodels_rolling(Y: np.ndarray, win_len: int, lags: int, trials: int = 5) -> dict:
    n_win = len(Y) - win_len + 1
    times = []
    for _ in range(trials):
        t0 = time.perf_counter()
        for w in range(n_win):
            coint_johansen(Y[w : w + win_len], det_order=0, k_ar_diff=lags - 1)
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": float(statistics.median(times)),
        "min_ms": float(min(times)),
        "max_ms": float(max(times)),
        "trials": trials,
        "n_windows": n_win,
    }


def main() -> int:
    den_csv = DATA_DIR / "denmark_jj1990.csv"
    fred_csv = DATA_DIR / "fred_kpsw1991.csv"
    den = pd.read_csv(den_csv)
    fred = pd.read_csv(fred_csv)

    Y_den = den[["LRM", "LRY", "IBO", "IDE"]].to_numpy(dtype=np.float64)
    Y_fred = fred[["log_y", "log_c", "log_i"]].to_numpy(dtype=np.float64)

    stata = _run_stata_oracle(den_csv, fred_csv)

    with tempfile.TemporaryDirectory() as td_s:
        td = pathlib.Path(td_s)
        parity_checks: dict[str, dict] = {}
        all_abs_errors: list[float] = []
        all_mixed_errors_cholesky: list[float] = []
        all_mixed_errors_all_oracles: list[float] = []
        denmark_abs_errors: list[float] = []
        oracle_spread_fred_abs: float | None = None

        # === 1. Denmark ADF + DF-GLS (det=1 const & det=2 const+trend, max_lag=4) ===
        y_lrm = Y_den[:, 0]
        for det_mode, label, sm_reg, st_adf_pfx, st_gls_pfx, trend_flag in (
            (1, "denmark_lrm_const", "c", "DEN_ADF_C_", "DEN_DFGLS_C_", False),
            (2, "denmark_lrm_trend", "ct", "DEN_ADF_CT_", "DEN_DFGLS_T_", True),
        ):
            payload = struct.pack("<QQQQQQQQ", IN_MAGIC, 0, len(y_lrm), 4, det_mode, 0, 0, 0) + y_lrm.tobytes()
            _, arr_a, _ = _run_native(BIN_ARM64, payload, td, f"m0_{label}_a")
            _, arr_cs, _ = _run_native(BIN_C_SIMD, payload, td, f"m0_{label}_cs")
            adf_a = arr_a[: 5 * 6].reshape(5, 6)
            gls_a = arr_a[5 * 6 : 10 * 6].reshape(5, 6)
            summary_a = arr_a[10 * 6 : 10 * 6 + 4]
            sm_adf = np.array([adfuller(y_lrm, maxlag=p, regression=sm_reg, autolag=None)[0] for p in range(5)])
            sm_aic_lag = int(adfuller(y_lrm, maxlag=4, regression=sm_reg, autolag="AIC")[2])
            sm_bic_lag = int(adfuller(y_lrm, maxlag=4, regression=sm_reg, autolag="BIC")[2])
            np_gls = _dfgls_numpy_oracle(y_lrm, 4, trend=trend_flag)

            err_sm_adf = float(np.max(np.abs(adf_a[:, 0] - sm_adf)))
            err_np_gls = float(np.max(np.abs(gls_a[:, 0] - np_gls)))
            err_c_simd = float(np.max(np.abs(arr_a - arr_cs)))
            entry = {
                "adf_t_arm64": [float(x) for x in adf_a[:, 0]],
                "dfgls_t_arm64": [float(x) for x in gls_a[:, 0]],
                "adf_aic_lag_arm64": int(summary_a[0]),
                "adf_aic_lag_statsmodels": sm_aic_lag,
                "adf_bic_lag_arm64": int(summary_a[1]),
                "adf_bic_lag_statsmodels": sm_bic_lag,
                "max_err_adf_vs_statsmodels": err_sm_adf,
                "max_err_dfgls_vs_numpy_oracle": err_np_gls,
                "max_err_vs_c_simd": err_c_simd,
            }
            all_abs_errors.extend([err_sm_adf, err_np_gls, err_c_simd])
            denmark_abs_errors.extend([err_sm_adf, err_np_gls, err_c_simd])
            m_list = [
                _max_mixed_err(adf_a[:, 0], sm_adf),
                _max_mixed_err(gls_a[:, 0], np_gls),
                _max_mixed_err(arr_a, arr_cs),
            ]
            all_mixed_errors_cholesky.extend(m_list)
            all_mixed_errors_all_oracles.extend(m_list)
            if stata is not None:
                sv = stata["values"]
                st_adf = np.array([sv[f"{st_adf_pfx}{p}"] for p in range(5)])
                st_gls = np.array([sv[f"{st_gls_pfx}{p}"] for p in range(1, 5)])
                err_st_adf = float(np.max(np.abs(adf_a[:, 0] - st_adf)))
                err_st_gls = float(np.max(np.abs(gls_a[1:, 0] - st_gls)))
                entry["max_err_adf_vs_stata"] = err_st_adf
                entry["max_err_dfgls_vs_stata"] = err_st_gls
                all_abs_errors.extend([err_st_adf, err_st_gls])
                denmark_abs_errors.extend([err_st_adf, err_st_gls])
                st_m = [_max_mixed_err(adf_a[:, 0], st_adf), _max_mixed_err(gls_a[1:, 0], st_gls)]
                all_mixed_errors_cholesky.extend(st_m)
                all_mixed_errors_all_oracles.extend(st_m)
            parity_checks[label] = entry

        # === 2. Denmark Johansen + Full VECM (K=4, lags=2, r=1, det=1) ===
        T_d, K_d = Y_den.shape
        p_den = struct.pack("<QQQQQQQQ", IN_MAGIC, 1, T_d, K_d, 2, 1, 1, 0) + Y_den.tobytes()
        _, arr_da, _ = _run_native(BIN_ARM64, p_den, td, "m1_den_a")
        _, arr_dcs, _ = _run_native(BIN_C_SIMD, p_den, td, "m1_den_cs")
        _, arr_dc, _ = _run_native(BIN_C_SCALAR, p_den, td, "m1_den_c")
        da = _unpack_mode1(arr_da, T_d, K_d, 2, 1, 1)
        joh_d = coint_johansen(Y_den, det_order=0, k_ar_diff=1)
        vecm_d = VECM(Y_den, k_ar_diff=1, coint_rank=1, deterministic="co").fit()

        den_errs = {
            "eig_vs_statsmodels": float(np.max(np.abs(da["eig"] - joh_d.eig))),
            "trace_vs_statsmodels": float(np.max(np.abs(da["trace"] - joh_d.lr1))),
            "maxeig_vs_statsmodels": float(np.max(np.abs(da["maxeig"] - joh_d.lr2))),
            "beta_vs_statsmodels": float(np.max(np.abs(da["beta"] - vecm_d.beta))),
            "alpha_vs_statsmodels": float(np.max(np.abs(da["alpha"] - vecm_d.alpha))),
            "gamma_vs_statsmodels": float(np.max(np.abs(da["b2"][:, :K_d] - vecm_d.gamma))),
            "const_vs_statsmodels": float(np.max(np.abs(da["b2"][:, K_d:] - vecm_d.det_coef))),
            "sigma_vs_statsmodels": float(np.max(np.abs(da["sigma"] - vecm_d.sigma_u))),
            "llf_vs_statsmodels": float(abs(da["llf"] - vecm_d.llf)),
            "arm64_vs_c_simd": float(np.max(np.abs(arr_da - arr_dcs))),
            "arm64_vs_c_scalar": float(np.max(np.abs(arr_da - arr_dc))),
        }
        den_true_rel = {
            "eig_true_rel_vs_statsmodels": _max_true_rel_err(da["eig"], joh_d.eig),
            "alpha_true_rel_vs_statsmodels": _max_true_rel_err(da["alpha"], vecm_d.alpha),
            "sigma_true_rel_vs_statsmodels": _max_true_rel_err(da["sigma"], vecm_d.sigma_u),
            "beta_free_true_rel_vs_statsmodels": _max_true_rel_err(da["beta"][1:, :], vecm_d.beta[1:, :]),
        }
        den_m = [
            _max_mixed_err(da["eig"], joh_d.eig),
            _max_mixed_err(da["trace"], joh_d.lr1),
            _max_mixed_err(da["maxeig"], joh_d.lr2),
            _max_mixed_err(da["beta"], vecm_d.beta),
            _max_mixed_err(da["alpha"], vecm_d.alpha),
            _max_mixed_err(da["b2"][:, :K_d], vecm_d.gamma),
            _max_mixed_err(da["b2"][:, K_d:], vecm_d.det_coef),
            _max_mixed_err(da["sigma"], vecm_d.sigma_u),
            _max_mixed_err(da["llf"], vecm_d.llf),
            _max_mixed_err(arr_da, arr_dcs),
            _max_mixed_err(arr_da, arr_dc),
        ]
        all_mixed_errors_cholesky.extend(den_m)
        all_mixed_errors_all_oracles.extend(den_m)
        if stata is not None:
            sv = stata["values"]
            st_de = np.array([sv[f"DEN_EIG_{i}"] for i in range(1, 5)])
            st_dt = np.array([sv[f"DEN_TR_{i}"] for i in range(1, 5)])
            st_dm = np.array([sv[f"DEN_MX_{i}"] for i in range(1, 5)])
            st_db = np.array([sv[f"DEN_BETA_{i}"] for i in range(1, 5)])
            st_da = np.array([sv[f"DEN_ALPHA_{i}"] for i in range(1, 5)])
            den_errs["eig_vs_stata"] = float(np.max(np.abs(da["eig"] - st_de)))
            den_errs["trace_vs_stata"] = float(np.max(np.abs(da["trace"] - st_dt)))
            den_errs["maxeig_vs_stata"] = float(np.max(np.abs(da["maxeig"] - st_dm)))
            den_errs["beta_vs_stata"] = float(np.max(np.abs(da["beta"][:, 0] - st_db)))
            den_errs["alpha_vs_stata"] = float(np.max(np.abs(da["alpha"][:, 0] - st_da)))
            den_errs["llf_vs_stata"] = float(abs(da["llf"] - sv["DEN_LLF"]))
            den_true_rel["eig_true_rel_vs_stata"] = _max_true_rel_err(da["eig"], st_de)
            den_true_rel["alpha_true_rel_vs_stata"] = _max_true_rel_err(da["alpha"][:, 0], st_da)
            st_dm_list = [
                _max_mixed_err(da["eig"], st_de), _max_mixed_err(da["trace"], st_dt),
                _max_mixed_err(da["maxeig"], st_dm), _max_mixed_err(da["beta"][:, 0], st_db),
                _max_mixed_err(da["alpha"][:, 0], st_da), _max_mixed_err(da["llf"], sv["DEN_LLF"]),
            ]
            all_mixed_errors_cholesky.extend(st_dm_list)
            all_mixed_errors_all_oracles.extend(st_dm_list)
        all_abs_errors.extend(den_errs.values())
        denmark_abs_errors.extend(den_errs.values())
        parity_checks["denmark_johansen_vecm"] = {
            "T": T_d, "K": K_d, "lags": 2, "coint_rank": 1,
            "eig": [float(x) for x in da["eig"]],
            "trace": [float(x) for x in da["trace"]],
            "maxeig": [float(x) for x in da["maxeig"]],
            "beta": [float(x) for x in da["beta"][:, 0]],
            "alpha": [float(x) for x in da["alpha"][:, 0]],
            "loglik": float(da["llf"]),
            "errors": den_errs,
            "true_relative_errors": den_true_rel,
        }

        # === 3. US FRED KPSW (1991) ADF + DF-GLS + Johansen + Full VECM (K=3, lags=2, r=2, det=1) ===
        y_us = Y_fred[:, 0]
        p_fm0 = struct.pack("<QQQQQQQQ", IN_MAGIC, 0, len(y_us), 8, 2, 0, 0, 0) + y_us.tobytes()
        _, arr_fm0, _ = _run_native(BIN_ARM64, p_fm0, td, "m0_fred_a")
        adf_f = arr_fm0[: 9 * 6].reshape(9, 6)
        gls_f = arr_fm0[9 * 6 : 18 * 6].reshape(9, 6)
        sm_adf_f = np.array([adfuller(y_us, maxlag=p, regression="ct", autolag=None)[0] for p in range(9)])
        np_gls_f = _dfgls_numpy_oracle(y_us, 8, trend=True)
        fred_ur_errs = {
            "adf_vs_statsmodels": float(np.max(np.abs(adf_f[:, 0] - sm_adf_f))),
            "dfgls_vs_numpy_oracle": float(np.max(np.abs(gls_f[:, 0] - np_gls_f))),
        }
        fm_ur = [_max_mixed_err(adf_f[:, 0], sm_adf_f), _max_mixed_err(gls_f[:, 0], np_gls_f)]
        all_mixed_errors_cholesky.extend(fm_ur)
        all_mixed_errors_all_oracles.extend(fm_ur)
        if stata is not None:
            sv = stata["values"]
            st_fa = np.array([sv[f"FRED_ADF_CT_{p}"] for p in range(9)])
            st_fg = np.array([sv[f"FRED_DFGLS_T_{p}"] for p in range(1, 9)])
            fred_ur_errs["adf_vs_stata"] = float(np.max(np.abs(adf_f[:, 0] - st_fa)))
            fred_ur_errs["dfgls_vs_stata"] = float(np.max(np.abs(gls_f[1:, 0] - st_fg)))
            st_fm_ur = [_max_mixed_err(adf_f[:, 0], st_fa), _max_mixed_err(gls_f[1:, 0], st_fg)]
            all_mixed_errors_cholesky.extend(st_fm_ur)
            all_mixed_errors_all_oracles.extend(st_fm_ur)
        all_abs_errors.extend(fred_ur_errs.values())
        parity_checks["fred_log_y_unit_root"] = {
            "adf_t_lags0_8": [float(x) for x in adf_f[:, 0]],
            "dfgls_t_lags1_8": [float(x) for x in gls_f[1:, 0]],
            "errors": fred_ur_errs,
        }

        T_f, K_f = Y_fred.shape
        p_fr = struct.pack("<QQQQQQQQ", IN_MAGIC, 1, T_f, K_f, 2, 2, 1, 0) + Y_fred.tobytes()
        _, arr_fa, _ = _run_native(BIN_ARM64, p_fr, td, "m1_fred_a")
        _, arr_fcs, _ = _run_native(BIN_C_SIMD, p_fr, td, "m1_fred_cs")
        fa = _unpack_mode1(arr_fa, T_f, K_f, 2, 2, 1)
        joh_f = coint_johansen(Y_fred, det_order=0, k_ar_diff=1)
        vecm_f = VECM(Y_fred, k_ar_diff=1, coint_rank=2, deterministic="co").fit()
        fred_errs = {
            "eig_vs_statsmodels": float(np.max(np.abs(fa["eig"] - joh_f.eig))),
            "trace_vs_statsmodels": float(np.max(np.abs(fa["trace"] - joh_f.lr1))),
            "maxeig_vs_statsmodels": float(np.max(np.abs(fa["maxeig"] - joh_f.lr2))),
            "beta_vs_statsmodels": float(np.max(np.abs(fa["beta"] - vecm_f.beta))),
            "alpha_vs_statsmodels": float(np.max(np.abs(fa["alpha"] - vecm_f.alpha))),
            "sigma_vs_statsmodels": float(np.max(np.abs(fa["sigma"] - vecm_f.sigma_u))),
            "llf_vs_statsmodels": float(abs(fa["llf"] - vecm_f.llf)),
            "arm64_vs_c_simd": float(np.max(np.abs(arr_fa - arr_fcs))),
        }
        fred_true_rel = {
            "eig_true_rel_vs_statsmodels": _max_true_rel_err(fa["eig"], joh_f.eig),
            "alpha_true_rel_vs_statsmodels": _max_true_rel_err(fa["alpha"], vecm_f.alpha),
            "sigma_true_rel_vs_statsmodels": _max_true_rel_err(fa["sigma"], vecm_f.sigma_u),
            "beta_free_true_rel_vs_statsmodels": _max_true_rel_err(fa["beta"][2:, :], vecm_f.beta[2:, :]),
        }
        fr_m = [
            _max_mixed_err(fa["eig"], joh_f.eig),
            _max_mixed_err(fa["trace"], joh_f.lr1),
            _max_mixed_err(fa["maxeig"], joh_f.lr2),
            _max_mixed_err(fa["beta"], vecm_f.beta),
            _max_mixed_err(fa["alpha"], vecm_f.alpha),
            _max_mixed_err(fa["sigma"], vecm_f.sigma_u),
            _max_mixed_err(fa["llf"], vecm_f.llf),
            _max_mixed_err(arr_fa, arr_fcs),
        ]
        all_mixed_errors_cholesky.extend(fr_m)
        all_mixed_errors_all_oracles.extend(fr_m)
        if stata is not None:
            sv = stata["values"]
            st_fe = np.array([sv[f"FRED_EIG_{i}"] for i in range(1, 4)])
            st_ft = np.array([sv[f"FRED_TR_{i}"] for i in range(1, 4)])
            st_fm = np.array([sv[f"FRED_MX_{i}"] for i in range(1, 4)])
            oracle_spread_fred_abs = float(max(np.max(np.abs(st_ft - joh_f.lr1)), np.max(np.abs(st_fm - joh_f.lr2))))
            fred_errs["eig_vs_stata"] = float(np.max(np.abs(fa["eig"] - st_fe)))
            fred_errs["trace_vs_stata"] = float(np.max(np.abs(fa["trace"] - st_ft)))
            fred_errs["maxeig_vs_stata"] = float(np.max(np.abs(fa["maxeig"] - st_fm)))
            st_b = np.column_stack([
                [sv[f"FRED_BETA1_{i}"] for i in range(1, 4)],
                [sv[f"FRED_BETA2_{i}"] for i in range(1, 4)],
            ])
            st_a = np.column_stack([
                [sv[f"FRED_ALPHA1_{i}"] for i in range(1, 4)],
                [sv[f"FRED_ALPHA2_{i}"] for i in range(1, 4)],
            ])
            fred_errs["beta_vs_stata"] = float(np.max(np.abs(fa["beta"] - st_b)))
            fred_errs["alpha_vs_stata"] = float(np.max(np.abs(fa["alpha"] - st_a)))
            fred_errs["llf_vs_stata"] = float(abs(fa["llf"] - sv["FRED_LLF"]))
            fred_true_rel["eig_true_rel_vs_stata"] = _max_true_rel_err(fa["eig"], st_fe)
            fred_true_rel["alpha_true_rel_vs_stata"] = _max_true_rel_err(fa["alpha"], st_a)
            st_fr_m = [
                _max_mixed_err(fa["eig"], st_fe), _max_mixed_err(fa["trace"], st_ft),
                _max_mixed_err(fa["maxeig"], st_fm), _max_mixed_err(fa["beta"], st_b),
                _max_mixed_err(fa["alpha"], st_a), _max_mixed_err(fa["llf"], sv["FRED_LLF"]),
            ]
            all_mixed_errors_cholesky.extend(st_fr_m)
            all_mixed_errors_all_oracles.extend(st_fr_m)
        all_abs_errors.extend(fred_errs.values())
        parity_checks["fred_kpsw_johansen_vecm"] = {
            "T": T_f, "K": K_f, "lags": 2, "coint_rank": 2,
            "eig": [float(x) for x in fa["eig"]],
            "trace": [float(x) for x in fa["trace"]],
            "maxeig": [float(x) for x in fa["maxeig"]],
            "asymptotic_cv95_trace_statsmodels": [float(x) for x in joh_f.cvt[:, 1]],
            "beta": fa["beta"].tolist(),
            "alpha": fa["alpha"].tolist(),
            "loglik": float(fa["llf"]),
            "errors": fred_errs,
            "true_relative_errors": fred_true_rel,
        }

        # === 4. Rolling-Window Johansen Parity across ALL 240 FRED windows ===
        win_len = 80
        p_roll = struct.pack("<QQQQQQQQ", IN_MAGIC, 3, T_f, K_f, 2, win_len, 1, 1) + Y_fred.tobytes()
        oh_r, arr_ra, _ = _run_native(BIN_ARM64, p_roll, td, "m3_fred_a")
        _, arr_rcs, _ = _run_native(BIN_C_SIMD, p_roll, td, "m3_fred_cs")
        n_win = int(oh_r[5])
        roll_a = arr_ra.reshape(n_win, 3 * K_f)
        max_roll_sm_err = 0.0
        max_roll_sm_mixed = 0.0
        max_roll_sm_win = -1
        max_roll_lapack_mixed = 0.0
        max_lapack_vs_sm_mixed = 0.0
        for wi in range(n_win):
            Yw = Y_fred[wi : wi + win_len]
            jw = coint_johansen(Yw, det_order=0, k_ar_diff=1)
            # Independent LAPACK Cholesky-whitened reference (avoids explicit inv(S11))
            dYw = np.diff(Yw, axis=0)
            Z0w, Z1w, Z2w = dYw[1:].copy(), Yw[1:-1].copy(), dYw[:-1].copy()
            Z0w -= Z0w.mean(0)
            Z1w -= Z1w.mean(0)
            Z2w -= Z2w.mean(0)
            R0w = Z0w - Z2w @ np.linalg.solve(Z2w.T @ Z2w, Z2w.T @ Z0w)
            R1w = Z1w - Z2w @ np.linalg.solve(Z2w.T @ Z2w, Z2w.T @ Z1w)
            T_w = len(Z0w)
            S00w, S01w, S11w = (R0w.T @ R0w) / T_w, (R0w.T @ R1w) / T_w, (R1w.T @ R1w) / T_w
            L0w, L1w = np.linalg.cholesky(S00w), np.linalg.cholesky(S11w)
            Ww = np.linalg.solve(L0w, S01w) @ np.linalg.inv(L1w).T
            evw = np.sort(np.linalg.eigvalsh(Ww.T @ Ww))[::-1]
            tr_lap = np.cumsum((-T_w * np.log(1.0 - evw))[::-1])[::-1]

            e = float(np.max(np.abs(roll_a[wi, K_f : 2 * K_f] - jw.lr1)))
            er = _max_mixed_err(roll_a[wi, K_f : 2 * K_f], jw.lr1)
            el = _max_mixed_err(roll_a[wi, K_f : 2 * K_f], tr_lap)
            ls = _max_mixed_err(tr_lap, jw.lr1)
            max_roll_sm_err = max(max_roll_sm_err, e)
            if er > max_roll_sm_mixed:
                max_roll_sm_mixed = er
                max_roll_sm_win = wi
            max_roll_lapack_mixed = max(max_roll_lapack_mixed, el)
            max_lapack_vs_sm_mixed = max(max_lapack_vs_sm_mixed, ls)
        err_roll_cs = float(np.max(np.abs(arr_ra - arr_rcs)))
        all_abs_errors.extend([max_roll_sm_err, err_roll_cs])
        all_mixed_errors_cholesky.extend([max_roll_lapack_mixed, _max_mixed_err(arr_ra, arr_rcs)])
        all_mixed_errors_all_oracles.extend([max_roll_lapack_mixed, max_roll_sm_mixed, _max_mixed_err(arr_ra, arr_rcs)])
        parity_checks["fred_rolling_240w"] = {
            "n_windows": n_win,
            "win_len": win_len,
            "max_trace_mixed_err_vs_lapack_chol": max_roll_lapack_mixed,
            "max_trace_abs_err_vs_statsmodels": max_roll_sm_err,
            "max_trace_mixed_err_vs_statsmodels": max_roll_sm_mixed,
            "worst_statsmodels_window_index": max_roll_sm_win,
            "worst_statsmodels_window_end_date": str(fred["observation_date"].iloc[max_roll_sm_win + win_len - 1]),
            "lapack_vs_statsmodels_spread_mixed": max_lapack_vs_sm_mixed,
            "max_err_vs_c_simd": err_roll_cs,
        }

        # === 5. Monte Carlo 10,000-rep Cross-Engine Parity + Empirical H0: r=0 Critical Values ===
        p_mc_den = struct.pack("<QQQQQQQQ", IN_MAGIC, 2, 55, 4, 2, 10000, 1, 20261224)
        _, mc_den_a, _ = _run_native(BIN_ARM64, p_mc_den, td, "m2_den_a")
        _, mc_den_cs, _ = _run_native(BIN_C_SIMD, p_mc_den, td, "m2_den_cs")
        err_mc_den = float(np.max(np.abs(mc_den_a - mc_den_cs)))
        all_abs_errors.append(err_mc_den)
        mc_m = _max_mixed_err(mc_den_a, mc_den_cs)
        all_mixed_errors_cholesky.append(mc_m)
        all_mixed_errors_all_oracles.append(mc_m)
        mc_den_mat = mc_den_a.reshape(10000, 8)

        # Also 10,000-rep finite-sample H0: r=0 CV for FRED rolling window (T=80, K=3, lags=2, det=1)
        # Retain exact compute-only timing receipt (CNTVCT_EL0 / CNTFRQ_EL0) from this run!
        p_mc_roll = struct.pack("<QQQQQQQQ", IN_MAGIC, 2, 80, 3, 2, 10000, 1, 20261225)
        oh_mc_roll, mc_roll_a, _ = _run_native(BIN_ARM64, p_mc_roll, td, "m2_roll_a")
        roll_mc_compute_ms = float((oh_mc_roll[2] / oh_mc_roll[3]) * 1000.0)
        mc_roll_mat = mc_roll_a.reshape(10000, 6)
        roll_cv95_tr0 = float(np.quantile(mc_roll_mat[:, 0], 0.95))

        parity_checks["mc_10k_denmark_T55_K4"] = {
            "n_reps": 10000,
            "simulated_null_dgp": "driftless Gaussian random walks under H0: r = 0 (K independent I(1) series, no drift, unrestricted constant in VECM)",
            "max_err_arm64_vs_c_simd": err_mc_den,
            "finite_sample_r0_trace_cv90": float(np.quantile(mc_den_mat[:, 0], 0.90)),
            "finite_sample_r0_trace_cv95": float(np.quantile(mc_den_mat[:, 0], 0.95)),
            "finite_sample_r0_trace_cv99": float(np.quantile(mc_den_mat[:, 0], 0.99)),
            "finite_sample_r0_maxeig_cv95": float(np.quantile(mc_den_mat[:, 4], 0.95)),
        }

        overall_max_abs_err = float(max(all_abs_errors))
        overall_max_mixed_err_cholesky = float(max(all_mixed_errors_cholesky))
        overall_max_mixed_err_all = float(max(all_mixed_errors_all_oracles))
        denmark_max_abs_err = float(max(denmark_abs_errors))
        parity_class_all = _classify_parity(overall_max_mixed_err_all)
        parity_class_cholesky = _classify_parity(overall_max_mixed_err_cholesky)

        # === 6. Interleaved Matched Benchmarks ===
        print("Running interleaved benchmarks (15 trials per native engine)...")
        p_mc_200 = struct.pack("<QQQQQQQQ", IN_MAGIC, 2, 200, 4, 2, 10000, 1, 20261224)
        p_mc_adf = struct.pack("<QQQQQQQQ", IN_MAGIC, 2, 200, 1, 4, 10000, 1, 20261224)

        b_mc55 = _interleaved_native_bench(p_mc_den, trials=15, td=td, tag="bench_mc55")
        b_mc55["statsmodels"] = _bench_statsmodels_mc_johansen(55, 4, 2, 10000, trials=3)

        b_mc200 = _interleaved_native_bench(p_mc_200, trials=15, td=td, tag="bench_mc200")
        b_mc200["statsmodels"] = _bench_statsmodels_mc_johansen(200, 4, 2, 10000, trials=3)

        b_mcadf = _interleaved_native_bench(p_mc_adf, trials=15, td=td, tag="bench_mcadf")
        b_mcadf["statsmodels"] = _bench_statsmodels_mc_adf(200, 3, 10000, trials=3)

        b_roll = _interleaved_native_bench(p_roll, trials=15, td=td, tag="bench_roll")
        b_roll["statsmodels"] = _bench_statsmodels_rolling(Y_fred, win_len, 2, trials=5)

    # Extract plotting series (1:1 backed by benchmark_results.json!)
    den_ect_raw = da["ect"][:, 0]
    den_ect_centered = den_ect_raw - float(np.mean(den_ect_raw))
    fred_ect0 = fa["ect"][:, 0] - float(np.mean(fa["ect"][:, 0]))
    fred_ect1 = fa["ect"][:, 1] - float(np.mean(fa["ect"][:, 1]))
    roll_dates = list(fred["observation_date"].iloc[win_len - 1 :])

    results = {
        "generated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "cpu": _sysctl("machdep.cpu.brand_string"),
            "cores": int(_sysctl("hw.ncpu") or 0),
            "ram_gb": round(int(_sysctl("hw.memsize") or 0) / (1024**3), 1),
            "machine": platform.machine(),
            "os": platform.platform(),
            "compiler": _compiler_version(),
            "c_scalar_flags": "-O3 -mcpu=native -fno-vectorize -fno-slp-vectorize -lm",
            "c_neon_flags": "-O3 -mcpu=native -lm",
            "stata_oracle": stata["version"] if stata else "unavailable",
        },
        "transcendental_log_f64_accuracy": _measure_log_ulp_fused(),
        "parity": {
            "overall_max_mixed_err": overall_max_mixed_err_all,
            "overall_max_mixed_err_cholesky_oracles": overall_max_mixed_err_cholesky,
            "overall_max_abs_err": overall_max_abs_err,
            "denmark_max_abs_err": denmark_max_abs_err,
            "oracle_spread_stata_vs_statsmodels_fred_abs": oracle_spread_fred_abs,
            "parity_class": parity_class_all,
            "parity_class_cholesky_oracles": parity_class_cholesky,
            "parity_metric": "mixed (bounded) error: max(|got - ref| / max(1, |ref|)); true relative errors reported separately for small quantities",
            "class_threshold_A": 1e-11,
            "class_threshold_B": 1e-8,
            "checks": parity_checks,
        },
        "benchmarks": {
            "mc_johansen_10k_T55_K4": b_mc55,
            "mc_johansen_10k_T200_K4": b_mc200,
            "mc_adf_10k_T200_p3": b_mcadf,
            "rolling_fred_240w_K3": b_roll,
        },
        "figure_series": {
            "denmark_periods": list(den["period"].iloc[2:]),
            "denmark_ect_centered": [float(x) for x in den_ect_centered],
            "fred_periods": list(fred["observation_date"].iloc[2:]),
            "fred_ect0_centered": [float(x) for x in fred_ect0],
            "fred_ect1_centered": [float(x) for x in fred_ect1],
            "fred_rolling_end_dates": roll_dates,
            "fred_rolling_trace_r0": [float(x) for x in roll_a[:, K_f]],
            "fred_rolling_trace_r1": [float(x) for x in roll_a[:, K_f + 1]],
            "fred_rolling_cv95_r0_finite_sample_driftless_mc": roll_cv95_tr0,
            "fred_rolling_cv95_r0_mc_compute_ms": roll_mc_compute_ms,
            "fred_rolling_cv95_r0_asymptotic": float(joh_f.cvt[0, 1]),
        },
    }

    out_json = DATA_DIR / "benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== PARITY SUMMARY ===")
    print(
        f"All-oracle max mixed err: {overall_max_mixed_err_all:.3e} (Class {parity_class_all}, incl. statsmodels rolling w{max_roll_sm_win}) | "
        f"Cholesky/Stata/C max mixed err: {overall_max_mixed_err_cholesky:.3e} (Class {parity_class_cholesky}) | "
        f"Denmark max abs: {denmark_max_abs_err:.3e}"
    )
    print(f"Stata oracle: {results['environment']['stata_oracle']}")
    print("\n=== INTERLEAVED BENCHMARK SUMMARY (compute-only median ms) ===")
    for k, b in results["benchmarks"].items():
        a_ms = b["arm64_neon"]["median_ms"]
        cs_ms = b["c_neon"]["median_ms"]
        sc_ms = b["c_scalar"]["median_ms"]
        sm_ms = b["statsmodels"]["median_ms"]
        print(
            f"  {k:26s} | ARM64: {a_ms:7.3f} ms | NEON-C: {cs_ms:7.3f} ms ({cs_ms/a_ms:4.2f}x) "
            f"| Scalar-C: {sc_ms:7.3f} ms ({sc_ms/a_ms:4.2f}x) | statsmodels: {sm_ms:8.2f} ms ({sm_ms/a_ms:6.1f}x)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Strict numerical parity, common-sample ADF lag selection, and adversarial safety-guard tests."""

from __future__ import annotations

import json
import math
import pathlib
import struct
import subprocess
import tempfile

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_ARM64 = ROOT / "dist" / "coint_arm64"
BIN_C_SIMD = ROOT / "build" / "coint_c_simd"
BIN_C_SCALAR = ROOT / "build" / "coint_c"
DATA_DIR = ROOT / "data"

IN_MAGIC = 0x434F494E54363401
OUT_MAGIC = 0x434F494E544F5554


def _run_bin(bin_path: pathlib.Path, payload: bytes, td: pathlib.Path, tag: str) -> tuple[subprocess.CompletedProcess, bytes]:
    inp = td / f"{tag}.in"
    outp = td / f"{tag}.out"
    inp.write_bytes(payload)
    proc = subprocess.run([str(bin_path), str(inp), str(outp)], capture_output=True, text=True, timeout=5, check=False)
    raw = outp.read_bytes() if outp.exists() else b""
    return proc, raw


def _dfgls_oracle(y: np.ndarray, max_lag: int, trend: bool) -> np.ndarray:
    T = len(y)
    cbar = -13.5 if trend else -7.0
    a = 1.0 + cbar / T
    yt = np.empty(T)
    yt[0] = y[0]
    yt[1:] = y[1:] - a * y[:-1]
    Z = np.column_stack([np.ones(T), np.arange(1, T + 1, dtype=np.float64)]) if trend else np.ones((T, 1))
    Zt = np.empty_like(Z)
    Zt[0] = Z[0]
    Zt[1:] = Z[1:] - a * Z[:-1]
    psi, *_ = np.linalg.lstsq(Zt, yt, rcond=None)
    yd = y - Z @ psi
    dy = np.diff(yd)
    dep = dy[max_lag:]
    n_eff = len(dep)
    out = np.zeros(max_lag + 1)
    for p in range(max_lag + 1):
        cols = [yd[max_lag : T - 1]] + [dy[max_lag - j : T - 1 - j] for j in range(1, p + 1)]
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, dep, rcond=None)
        res = dep - X @ beta
        s2 = float(res @ res) / (n_eff - X.shape[1])
        inv00 = float(np.linalg.inv(X.T @ X)[0, 0])
        out[p] = beta[0] / math.sqrt(s2 * inv00)
    return out


def _adf_common_sample_oracle(y: np.ndarray, max_lag: int, det_mode: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Independent common-sample (t = max_lag+1 .. T-1) AIC/BIC lag selection oracle."""
    T = len(y)
    dy = np.diff(y)
    n_c = T - 1 - max_lag
    dep = dy[max_lag:]
    aics = np.empty(max_lag + 1, dtype=np.float64)
    bics = np.empty(max_lag + 1, dtype=np.float64)
    for p in range(max_lag + 1):
        cols = [y[max_lag : T - 1]] + [dy[max_lag - j : T - 1 - j] for j in range(1, p + 1)]
        if det_mode >= 1:
            cols.append(np.ones(n_c, dtype=np.float64))
        if det_mode == 2:
            cols.append(np.arange(1, n_c + 1, dtype=np.float64))
        X = np.column_stack(cols)
        beta, *_ = np.linalg.lstsq(X, dep, rcond=None)
        res = dep - X @ beta
        rss_c = float(res @ res)
        m = X.shape[1]
        ln_s2 = math.log(rss_c / n_c)
        aics[p] = ln_s2 + 2.0 * m / n_c
        bics[p] = ln_s2 + m * math.log(n_c) / n_c
    return aics, bics, int(np.argmin(aics)), int(np.argmin(bics))


def test_denmark_adf_dfgls_parity() -> None:
    den = pd.read_csv(DATA_DIR / "denmark_jj1990.csv")
    y = den["LRM"].to_numpy(dtype=np.float64)
    with tempfile.TemporaryDirectory() as td_s:
        td = pathlib.Path(td_s)
        for det_mode, sm_reg, trend_flag in ((1, "c", False), (2, "ct", True)):
            payload = struct.pack("<QQQQQQQQ", IN_MAGIC, 0, len(y), 4, det_mode, 0, 0, 0) + y.tobytes()
            sm_adf = np.array([adfuller(y, maxlag=p, regression=sm_reg, autolag=None)[0] for p in range(5)])
            sm_aic_lag = int(adfuller(y, maxlag=4, regression=sm_reg, autolag="AIC")[2])
            sm_bic_lag = int(adfuller(y, maxlag=4, regression=sm_reg, autolag="BIC")[2])
            ref_aic, ref_bic, ref_aic_p, ref_bic_p = _adf_common_sample_oracle(y, 4, det_mode)
            assert sm_aic_lag == ref_aic_p == 4
            assert sm_bic_lag == ref_bic_p == 2
            np_gls = _dfgls_oracle(y, 4, trend=trend_flag)

            for tag, bin_path in (("arm64", BIN_ARM64), ("c_simd", BIN_C_SIMD), ("c_scalar", BIN_C_SCALAR)):
                proc, raw = _run_bin(bin_path, payload, td, f"adf_{det_mode}_{tag}")
                assert proc.returncode == 0
                hdr = struct.unpack("<QQQQQQQQ", raw[:64])
                assert hdr[0] == OUT_MAGIC and hdr[1] == 0 and hdr[7] == 0
                arr = np.frombuffer(raw[64:], dtype=np.float64)
                adf = arr[: 5 * 6].reshape(5, 6)
                gls = arr[5 * 6 : 10 * 6].reshape(5, 6)
                summary = arr[10 * 6 : 10 * 6 + 4]
                assert np.max(np.abs(adf[:, 0] - sm_adf)) < 1e-11
                assert np.max(np.abs(adf[:, 3] - ref_aic)) < 1e-11
                assert np.max(np.abs(adf[:, 4] - ref_bic)) < 1e-11
                assert int(summary[0]) == 4, f"{tag} det={det_mode} selected AIC lag {summary[0]}, expected 4"
                assert int(summary[1]) == 2, f"{tag} det={det_mode} selected BIC lag {summary[1]}, expected 2"
                assert np.max(np.abs(gls[:, 0] - np_gls)) < 1e-11


def test_denmark_johansen_vecm_parity() -> None:
    den = pd.read_csv(DATA_DIR / "denmark_jj1990.csv")
    Y = den[["LRM", "LRY", "IBO", "IDE"]].to_numpy(dtype=np.float64)
    T, K = Y.shape
    payload = struct.pack("<QQQQQQQQ", IN_MAGIC, 1, T, K, 2, 1, 1, 0) + Y.tobytes()
    with tempfile.TemporaryDirectory() as td_s:
        td = pathlib.Path(td_s)
        proc, raw = _run_bin(BIN_ARM64, payload, td, "den_joh")
        assert proc.returncode == 0
        hdr = struct.unpack("<QQQQQQQQ", raw[:64])
        assert hdr[0] == OUT_MAGIC and hdr[1] == 1 and hdr[7] == 0
        arr = np.frombuffer(raw[64:], dtype=np.float64)

        off = 0
        eig = arr[off : off + K]; off += K
        tr = arr[off : off + K]; off += K
        mx = arr[off : off + K]; off += K
        off += K * K  # vhat
        beta = arr[off : off + K].reshape(K, 1); off += K
        alpha = arr[off : off + K].reshape(K, 1); off += K
        M2 = K + 1
        b2 = arr[off : off + K * M2].reshape(K, M2); off += K * M2
        sig = arr[off : off + K * K].reshape(K, K); off += K * K
        llf = float(arr[off])

        joh = coint_johansen(Y, det_order=0, k_ar_diff=1)
        vecm = VECM(Y, k_ar_diff=1, coint_rank=1, deterministic="co").fit()
        assert np.max(np.abs(eig - joh.eig)) < 1e-11
        assert np.max(np.abs(tr - joh.lr1)) < 1e-11
        assert np.max(np.abs(mx - joh.lr2)) < 1e-11
        assert np.max(np.abs(beta - vecm.beta)) < 1e-11
        assert np.max(np.abs(alpha - vecm.alpha)) < 1e-11
        assert np.max(np.abs(b2[:, :K] - vecm.gamma)) < 1e-11
        assert np.max(np.abs(b2[:, K:] - vecm.det_coef)) < 1e-11
        assert np.max(np.abs(sig - vecm.sigma_u)) < 1e-11
        assert abs(llf - vecm.llf) < 1e-11


def test_fred_kpsw_vecm_and_rolling_parity() -> None:
    fred = pd.read_csv(DATA_DIR / "fred_kpsw1991.csv")
    Y = fred[["log_y", "log_c", "log_i"]].to_numpy(dtype=np.float64)
    T, K = Y.shape
    with tempfile.TemporaryDirectory() as td_s:
        td = pathlib.Path(td_s)
        # Mode 1 VECM rank=2
        p1 = struct.pack("<QQQQQQQQ", IN_MAGIC, 1, T, K, 2, 2, 1, 0) + Y.tobytes()
        proc1, raw1 = _run_bin(BIN_ARM64, p1, td, "fred_m1")
        assert proc1.returncode == 0
        arr1 = np.frombuffer(raw1[64:], dtype=np.float64)
        joh = coint_johansen(Y, det_order=0, k_ar_diff=1)
        vecm = VECM(Y, k_ar_diff=1, coint_rank=2, deterministic="co").fit()
        assert np.max(np.abs(arr1[0:K] - joh.eig)) < 1e-11
        assert np.max(np.abs(arr1[K : 2 * K] - joh.lr1) / np.maximum(1.0, np.abs(joh.lr1))) < 1e-11
        assert np.max(np.abs(arr1[2 * K : 3 * K] - joh.lr2) / np.maximum(1.0, np.abs(joh.lr2))) < 1e-11
        beta_off = 3 * K + K * K
        beta = arr1[beta_off : beta_off + K * 2].reshape(K, 2)
        alpha = arr1[beta_off + K * 2 : beta_off + K * 4].reshape(K, 2)
        assert np.max(np.abs(beta - vecm.beta)) < 1e-11
        assert np.max(np.abs(alpha - vecm.alpha)) < 1e-11

        # Mode 3 Rolling across ALL 240 windows (including poorly-conditioned window 142!)
        win_len = 80
        p3 = struct.pack("<QQQQQQQQ", IN_MAGIC, 3, T, K, 2, win_len, 1, 1) + Y.tobytes()
        proc3, raw3 = _run_bin(BIN_ARM64, p3, td, "fred_m3")
        assert proc3.returncode == 0
        hdr3 = struct.unpack("<QQQQQQQQ", raw3[:64])
        n_win = hdr3[5]
        assert n_win == T - win_len + 1
        roll = np.frombuffer(raw3[64:], dtype=np.float64).reshape(n_win, 3 * K)
        for wi in range(n_win):
            Yw = Y[wi : wi + win_len]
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
            assert np.max(np.abs(roll[wi, K : 2 * K] - tr_lap) / np.maximum(1.0, np.abs(tr_lap))) < 1e-11
            if wi in (0, 142, n_win // 2, n_win - 1):
                jw = coint_johansen(Yw, det_order=0, k_ar_diff=1)
                err_sm = np.max(np.abs(roll[wi, K : 2 * K] - jw.lr1) / np.maximum(1.0, np.abs(jw.lr1)))
                assert err_sm < (2e-11 if wi == 142 else 1e-11)


def test_mc_cross_engine_parity() -> None:
    payload = struct.pack("<QQQQQQQQ", IN_MAGIC, 2, 55, 4, 2, 500, 1, 20261224)
    with tempfile.TemporaryDirectory() as td_s:
        td = pathlib.Path(td_s)
        pa, ra = _run_bin(BIN_ARM64, payload, td, "mc_a")
        ps, rs = _run_bin(BIN_C_SIMD, payload, td, "mc_cs")
        pc, rc = _run_bin(BIN_C_SCALAR, payload, td, "mc_c")
        assert pa.returncode == 0 and ps.returncode == 0 and pc.returncode == 0
        aa = np.frombuffer(ra[64:], dtype=np.float64)
        as_ = np.frombuffer(rs[64:], dtype=np.float64)
        ac = np.frombuffer(rc[64:], dtype=np.float64)
        assert np.max(np.abs(aa - as_)) < 1e-11
        assert np.max(np.abs(aa - ac)) < 1e-11


def test_benchmark_json_parity_class_dynamic() -> None:
    bp = DATA_DIR / "benchmark_results.json"
    assert bp.exists()
    data = json.loads(bp.read_text(encoding="utf-8"))
    parity = data["parity"]
    all_err = parity["overall_max_mixed_err"]
    chol_err = parity["overall_max_mixed_err_cholesky_oracles"]
    den_err = parity["denmark_max_abs_err"]
    assert math.isfinite(all_err) and math.isfinite(chol_err)
    assert chol_err < 1e-11 and parity["parity_class_cholesky_oracles"] == "A"
    assert den_err < 1e-11
    expected_all_class = "A" if all_err < 1e-11 else ("B" if all_err < 1e-8 else "C")
    assert parity["parity_class"] == expected_all_class
    assert all_err < 1e-8
    # Verify README reflects exact shipped binary size (bytes & KiB)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    bin_bytes = BIN_ARM64.stat().st_size
    assert f"{bin_bytes:,}" in readme
    assert f"{bin_bytes / 1024:.1f} KiB" in readme


def test_safety_malformed_truncated_nan_singular() -> None:
    """Adversarial inputs must exit with exact deterministic status codes (zero signals/crashes)."""
    with tempfile.TemporaryDirectory() as td_s:
        td = pathlib.Path(td_s)

        # 1. Missing args -> exit 1
        p = subprocess.run([str(BIN_ARM64)], capture_output=True, timeout=5, check=False)
        assert p.returncode == 1

        # 2. Truncated header (< 64 bytes) -> exit 2
        p, _ = _run_bin(BIN_ARM64, b"short", td, "trunc_hdr")
        assert p.returncode == 2

        # 3. Bad magic -> exit 10
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", 0xDEADBEEF, 1, 50, 3, 2, 1, 1, 0), td, "bad_magic")
        assert p.returncode == 10

        # 4. Invalid mode -> exit 11 across all 3 binaries
        bad_mode = struct.pack("<QQQQQQQQ", IN_MAGIC, 9, 50, 3, 2, 1, 1, 0)
        for tag, bp in (("a", BIN_ARM64), ("cs", BIN_C_SIMD), ("c", BIN_C_SCALAR)):
            p, _ = _run_bin(bp, bad_mode, td, f"bad_mode_{tag}")
            assert p.returncode == 11

        # 5. Truncated payload (claims T=100, K=4, provides 16 bytes) -> exit 12
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", IN_MAGIC, 1, 100, 4, 2, 1, 1, 0) + b"\x00" * 16, td, "trunc_pay")
        assert p.returncode == 12

        # 6. Overflow dimensions (T = 1 << 60) -> exit 12
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", IN_MAGIC, 1, 1 << 60, 4, 2, 1, 1, 0), td, "ovf_dim")
        assert p.returncode == 12

        # 6b. Structurally singular dimensions: T_eff - M2 < 2*K (e.g., K=8, T=11, lags=1, det=0) -> exit 12 across all 3 engines
        rng = np.random.default_rng(7)
        Y_small = rng.standard_normal((11, 8))
        p_dim1 = struct.pack("<QQQQQQQQ", IN_MAGIC, 1, 11, 8, 1, 1, 0, 0) + Y_small.tobytes()
        p_dim2 = struct.pack("<QQQQQQQQ", IN_MAGIC, 2, 11, 6, 1, 5, 0, 12345)  # T_eff=10 < 2*6=12
        p_dim3 = struct.pack("<QQQQQQQQ", IN_MAGIC, 3, 20, 8, 1, 11, 0, 1) + rng.standard_normal((20, 8)).tobytes()
        for tag, bp in (("a", BIN_ARM64), ("cs", BIN_C_SIMD), ("c", BIN_C_SCALAR)):
            for mtag, pay in (("m1", p_dim1), ("m2", p_dim2), ("m3", p_dim3)):
                p, _ = _run_bin(bp, pay, td, f"sdim_{mtag}_{tag}")
                assert p.returncode == 12, f"{bp.name} {mtag} returned {p.returncode}, expected 12"

        # 7. NaN in input payload -> exit 13
        Y = np.cumsum(rng.standard_normal((50, 3)), axis=0)
        Y_nan = Y.copy()
        Y_nan[10, 1] = float("nan")
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", IN_MAGIC, 1, 50, 3, 2, 1, 1, 0) + Y_nan.tobytes(), td, "nan_in")
        assert p.returncode == 13

        # 8. Inf in input payload -> exit 13
        Y_inf = Y.copy()
        Y_inf[5, 2] = float("inf")
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", IN_MAGIC, 1, 50, 3, 2, 1, 1, 0) + Y_inf.tobytes(), td, "inf_in")
        assert p.returncode == 13

        # 9. Singular / perfectly collinear system (col 2 == col 0) -> exit 14
        Y_sing = Y.copy()
        Y_sing[:, 2] = Y_sing[:, 0]
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", IN_MAGIC, 1, 50, 3, 2, 1, 1, 0) + Y_sing.tobytes(), td, "sing_in")
        assert p.returncode == 14

        # 10. Constant series in Mode 0 (singular X'X) -> exit 14
        y_const = np.ones(40, dtype=np.float64) * 5.0
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", IN_MAGIC, 0, 40, 2, 1, 0, 0, 0) + y_const.tobytes(), td, "const_m0")
        assert p.returncode == 14

"""Strict numerical parity (Class A < 1e-11) and adversarial safety-guard tests."""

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


def test_denmark_adf_dfgls_parity() -> None:
    den = pd.read_csv(DATA_DIR / "denmark_jj1990.csv")
    y = den["LRM"].to_numpy(dtype=np.float64)
    with tempfile.TemporaryDirectory() as td_s:
        td = pathlib.Path(td_s)
        for det_mode, sm_reg, trend_flag in ((1, "c", False), (2, "ct", True)):
            payload = struct.pack("<QQQQQQQQ", IN_MAGIC, 0, len(y), 4, det_mode, 0, 0, 0) + y.tobytes()
            proc, raw = _run_bin(BIN_ARM64, payload, td, f"adf_{det_mode}")
            assert proc.returncode == 0
            hdr = struct.unpack("<QQQQQQQQ", raw[:64])
            assert hdr[0] == OUT_MAGIC and hdr[1] == 0 and hdr[7] == 0
            arr = np.frombuffer(raw[64:], dtype=np.float64)
            adf = arr[: 5 * 6].reshape(5, 6)
            gls = arr[5 * 6 : 10 * 6].reshape(5, 6)
            sm_adf = np.array([adfuller(y, maxlag=p, regression=sm_reg, autolag=None)[0] for p in range(5)])
            np_gls = _dfgls_oracle(y, 4, trend=trend_flag)
            assert np.max(np.abs(adf[:, 0] - sm_adf)) < 1e-11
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

        # Mode 3 Rolling 240 windows
        win_len = 80
        p3 = struct.pack("<QQQQQQQQ", IN_MAGIC, 3, T, K, 2, win_len, 1, 1) + Y.tobytes()
        proc3, raw3 = _run_bin(BIN_ARM64, p3, td, "fred_m3")
        assert proc3.returncode == 0
        hdr3 = struct.unpack("<QQQQQQQQ", raw3[:64])
        n_win = hdr3[5]
        assert n_win == T - win_len + 1
        roll = np.frombuffer(raw3[64:], dtype=np.float64).reshape(n_win, 3 * K)
        for wi in (0, n_win // 2, n_win - 1):
            jw = coint_johansen(Y[wi : wi + win_len], det_order=0, k_ar_diff=1)
            assert np.max(np.abs(roll[wi, K : 2 * K] - jw.lr1) / np.maximum(1.0, np.abs(jw.lr1))) < 1e-11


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
    rel_err = data["parity"]["overall_max_rel_err"]
    den_err = data["parity"]["denmark_max_abs_err"]
    pclass = data["parity"]["parity_class"]
    assert math.isfinite(rel_err) and rel_err < 1e-11 and den_err < 1e-11 and pclass == "A"


def test_safety_malformed_truncated_nan_singular() -> None:
    """Adversarial inputs must exit non-zero cleanly within 5s (zero hangs/crashes)."""
    with tempfile.TemporaryDirectory() as td_s:
        td = pathlib.Path(td_s)

        # 1. Missing args
        p = subprocess.run([str(BIN_ARM64)], capture_output=True, timeout=5, check=False)
        assert p.returncode != 0

        # 2. Truncated header (< 64 bytes)
        p, _ = _run_bin(BIN_ARM64, b"short", td, "trunc_hdr")
        assert p.returncode != 0

        # 3. Bad magic
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", 0xDEADBEEF, 1, 50, 3, 2, 1, 1, 0), td, "bad_magic")
        assert p.returncode == 10

        # 4. Invalid mode
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", IN_MAGIC, 9, 50, 3, 2, 1, 1, 0), td, "bad_mode")
        assert p.returncode == 11

        # 5. Truncated payload (claims T=100, K=4, provides 10 bytes)
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", IN_MAGIC, 1, 100, 4, 2, 1, 1, 0) + b"\x00" * 16, td, "trunc_pay")
        assert p.returncode == 12

        # 6. Overflow dimensions (T = 1 << 60)
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", IN_MAGIC, 1, 1 << 60, 4, 2, 1, 1, 0), td, "ovf_dim")
        assert p.returncode == 12

        # 7. NaN in input payload
        rng = np.random.default_rng(7)
        Y = np.cumsum(rng.standard_normal((50, 3)), axis=0)
        Y_nan = Y.copy()
        Y_nan[10, 1] = float("nan")
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", IN_MAGIC, 1, 50, 3, 2, 1, 1, 0) + Y_nan.tobytes(), td, "nan_in")
        assert p.returncode == 13

        # 8. Inf in input payload
        Y_inf = Y.copy()
        Y_inf[5, 2] = float("inf")
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", IN_MAGIC, 1, 50, 3, 2, 1, 1, 0) + Y_inf.tobytes(), td, "inf_in")
        assert p.returncode == 13

        # 9. Singular / perfectly collinear system (col 2 == col 0)
        Y_sing = Y.copy()
        Y_sing[:, 2] = Y_sing[:, 0]
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", IN_MAGIC, 1, 50, 3, 2, 1, 1, 0) + Y_sing.tobytes(), td, "sing_in")
        assert p.returncode == 14

        # 10. Constant series in Mode 0 (singular X'X)
        y_const = np.ones(40, dtype=np.float64) * 5.0
        p, _ = _run_bin(BIN_ARM64, struct.pack("<QQQQQQQQ", IN_MAGIC, 0, 40, 2, 1, 0, 0, 0) + y_const.tobytes(), td, "const_m0")
        assert p.returncode == 14

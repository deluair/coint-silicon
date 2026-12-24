# coint-silicon

<p align="center">
  <img src="assets/header.jpg" alt="coint-silicon — Raw ARM64 NEON Cointegration & VECM" width="100%" />
</p>

**Augmented Dickey-Fuller (ADF), Elliott-Rothenberg-Stock (1996) DF-GLS, Johansen (1991) Trace & Max-Eigenvalue Cointegration, Full VECM Estimation, Rolling-Window Trajectories, and 10,000-Replication Monte Carlo Critical-Value Sweeps in Standalone Raw ARM64 + 128-bit NEON Machine Code.**

Zero compiler, zero assembler, zero linker, zero `libc`, zero `libm` calls. `silicon/build_coint.py` emits a signed `33,144`-byte (`32.4 KiB`) macOS ARM64 Mach-O executable (`dist/coint_arm64`, `3,388` instructions, `15` genuine 128-bit `.2d` NEON FP64 opcodes) directly via pure Python stdlib and invokes XNU BSD syscalls (`open`, `lseek`, `mmap`, `write`, `close`, `exit`) through `svc #0x80`.

> **Mach-O `libSystem` qualification:** macOS `dyld` requires every Mach-O executable to carry a `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` load command so the kernel maps the binary cleanly. `dist/coint_arm64` imports **zero** symbols from `libSystem` or `libm` — verified by `nm -u dist/coint_arm64` returning exit status `0` with an empty symbol table (`no symbols`).

---

## Visual Summary: Empirical Cointegration & Interleaved Throughput

<p align="center">
  <img src="assets/coint_benchmark.png" alt="Empirical Cointegrating Residuals, Rolling Johansen Trace & Interleaved Throughput" width="100%" />
</p>

- **Panel A (Top-Left):** Standardized cointegrating equilibrium residuals ($\hat{\beta}' Y_{t-1}$) directly from `dist/coint_arm64` Mode 1 for both canonical datasets: Johansen & Juselius (1990) Danish Money Demand (`1974Q1–1987Q3`, $r = 1$) and live BEA/FRED US Balanced-Growth (`1947Q1–2026Q3`, $r = 2$).
- **Panel B (Bottom-Left):** Rolling 80-quarter Johansen Trace trajectory (`240` windows in `0.40 ms` via Mode 3) compared against both the asymptotic 95% critical value (`29.8`) and the exact 10,000-replication finite-sample Monte Carlo 95% critical value (`34.0` at $T = 80, K = 3$, computed in `~30 ms` via Mode 2).
- **Panel C (Right):** Interleaved 15-trial compute-only throughput (Apple M4, allocation outside `CNTVCT_EL0`) comparing `Raw ARM64+NEON`, `Clang NEON-C (-O3)`, `Clang Scalar-C (-O3 -fno-vectorize)`, and matched `Python statsmodels`.

---

## Primary-Source Datasets & Econometric Citations

Both datasets are downloaded from primary public sources, formatted with LF line endings (`.gitattributes`), and SHA-256 pinned in [`data/manifest.json`](data/manifest.json) (verified read-only by `scripts/fetch_data.py --verify`):

1. **Danish Money Demand (`data/denmark_jj1990.csv`, 55 quarterly obs, `1974:01–1987:03`)**
   - Variables: `LRM` (log real M2), `LRY` (log real income), `LPY` (log price deflator), `IBO` (bond rate), `IDE` (deposit rate).
   - Source: Official CRAN `urca` GitHub mirror (`denmark.rda`), originally published in **Johansen, S. & Juselius, K. (1990)**, *"Maximum Likelihood Estimation and Inference on Cointegration — With Applications to the Demand for Money"*, *Oxford Bulletin of Economics and Statistics*, 52(2), 169–210.
   - Estimated VAR(2), unrestricted constant (`r = 1`): $\text{Trace}(0) = 48.8037 > 47.21$ (asymptotic 5% CV), $\text{Trace}(1) = 17.2902 < 29.68$, $\hat{\beta}' = [1,\ -0.9757,\ 5.4086,\ -4.1624]$, $\hat{\alpha}_{\text{LRM}} = -0.2815$, $\ell = 644.7542$. Finite-sample 10,000-rep MC 95% Trace CV at $T = 55, K = 4, p = 2$ is `56.32` (Cheung & Lai finite-sample size distortion).
2. **US Balanced-Growth System (`data/fred_kpsw1991.csv`, 319 quarterly obs, `1947-01-01` to `2026-07-01`)**
   - Variables: `GDPC1` (Real GDP), `PCECC96` (Real PCE), `GPDIC1` (Real Gross Private Domestic Investment) and natural logs `log_y`, `log_c`, `log_i`.
   - Source: Live BEA/FRED series via `fred.stlouisfed.org`, extending **King, R. G., Plosser, C. I., Stock, J. H. & Watson, M. W. (1991)**, *"Stochastic Trends and Economic Fluctuations"*, *American Economic Review*, 81(4), 819–840.
   - Estimated VAR(2), unrestricted constant (`r = 2`): $\text{Trace}(0) = 65.6544$, $\text{Trace}(1) = 21.8536$, $\text{MaxEig}(0) = 43.8007$, $\ell = 2888.8159$.

**Methodological References:**
- Dickey, D. A. & Fuller, W. A. (1979), *"Distribution of the Estimators for Autoregressive Time Series with a Unit Root"*, *JASA*, 74(366), 427–431.
- Elliott, G., Rothenberg, T. J. & Stock, J. H. (1996), *"Efficient Tests for an Autoregressive Unit Root"*, *Econometrica*, 64(4), 813–836.
- Johansen, S. (1988), *"Statistical Analysis of Cointegration Vectors"*, *JEDC*, 12(2–3), 231–254; Johansen, S. (1991), *"Estimation and Hypothesis Testing of Cointegration Vectors in Gaussian Vector Autoregressive Models"*, *Econometrica*, 59(6), 1551–1580.

---

## Verified Numerical Parity (`Parity Class A`, Max Rel Error `3.29e-12`)

Every statistic emitted by `dist/coint_arm64` is cross-verified against **live StataNow 19.5 SE** (`dfuller`, `dfgls`, `vecrank`, `vec` with `asdouble`), **Python `statsmodels` 0.14.4** (`adfuller`, `coint_johansen`, `VECM`), a **LAPACK Cholesky-whitened reference**, and both compiled C baselines (`build/coint_c_simd` and `build/coint_c`). `parity_class` in [`data/benchmark_results.json`](data/benchmark_results.json) is computed dynamically from measured errors (`A` iff `< 1e-11`).

| Test Suite / Dataset | Metric | vs StataNow 19.5 SE | vs `statsmodels` 0.14.4 | vs NEON-C / LAPACK |
|---|---|---:|---:|---:|
| Denmark JJ90 (`LRM`, const) | ADF (`p = 0..4`) | `1.01e-12` | `1.02e-12` | `3.84e-13` (NEON-C) |
| Denmark JJ90 (`LRM`, const) | ERS DF-GLS (`p = 1..4`) | `9.29e-14` | `3.84e-14` (NumPy ERS) | `3.84e-13` (NEON-C) |
| Denmark JJ90 (`LRM`, trend) | ADF (`p = 0..4`) | `1.88e-12` | `1.89e-12` | `8.16e-13` (NEON-C) |
| Denmark JJ90 (`LRM`, trend) | ERS DF-GLS (`p = 1..4`) | `3.11e-14` | `2.41e-14` (NumPy ERS) | `8.16e-13` (NEON-C) |
| Denmark JJ90 (`K=4, p=2, r=1`) | Eigenvalues $\lambda_1 \dots \lambda_4$ | `1.24e-14` | `3.54e-15` | `1.28e-12` (all Mode 1) |
| Denmark JJ90 (`K=4, p=2, r=1`) | Trace / Max-Eig | `7.60e-13` / `1.19e-12` | `3.77e-13` / `3.34e-13` | `1.28e-12` (all Mode 1) |
| Denmark JJ90 (`K=4, p=2, r=1`) | VECM $\hat{\beta}$ / $\hat{\alpha}$ / $\ell$ | `1.01e-13` / `2.35e-15` / `0.00e+00` | `1.62e-13` / `7.72e-15` / `0.00e+00` | `1.28e-12` (all Mode 1) |
| US FRED KPSW (`log_y`, trend) | ADF (`0..8`) / DF-GLS (`1..8`) | `3.41e-12` / `6.18e-13` | `3.41e-12` / `1.43e-13` | — |
| US FRED KPSW (`K=3, p=2, r=2`) | Eigenvalues / $\hat{\beta}$ / $\hat{\alpha}$ | `2.06e-14` / `1.12e-14` / `5.90e-13` | `9.50e-14` / `9.44e-15` / `7.72e-15` | `2.28e-11` abs (`< 1e-12` rel) |
| US FRED KPSW (`K=3, p=2, r=2`) | Trace / Max-Eig (abs / rel)* | `1.32e-11` / `6.85e-12` | `2.03e-11` / `3.17e-11` | `7.23e-13` rel |
| US FRED Rolling (`240` win, `T=80`) | Trace across all 240 windows | — | `1.22e-11` rel* | `8.32e-13` rel (LAPACK) |
| MC Sweep (`10,000` reps, `T=55, K=4`) | 80,000 Trace + Max-Eig stats | — | — | `6.04e-13` (NEON-C) |

*\*Conditioning transparency:* On the 319-quarter US KPSW system ($\kappa(S_{11}) \approx 8{,}821$), **StataNow 19.5 SE and `statsmodels` 0.14.4 themselves disagree by `2.48e-11` absolute** (`2.04e-11` on Trace) because `statsmodels` explicitly inverts $S_{11}$ rather than Cholesky-whitening $L_0^{-1} S_{01} L_1'^{-1}$. Similarly, on rolling window 142 (`2002-04-01`, $\kappa(S_{11}) = 4{,}307$), NumPy/LAPACK Cholesky-whitened differs from `statsmodels` by `1.214e-11` rel while `dist/coint_arm64` matches LAPACK to **`8.32e-13` rel**. Across every metric on both datasets, our scale-invariant max relative error is **`3.29e-12`** (**Parity Class A**, `< 1e-11`), and our raw absolute error across all Denmark JJ (1990) tests is **`1.89e-12`**.

### Pure-ARM64 Transcendental `_log_f64` Accuracy (Zero `libm`)
- Algorithm: IEEE-754 exponent/mantissa extraction, range reduction to $m \in [\sqrt{2}/2, \sqrt{2})$, $u = (m-1)/(m+1)$, 10-term Horner polynomial in $w = u^2$ with fused `fmadd`, and Cody-Waite `LN2_HI`/`LN2_LO` reconstruction.
- Measured accuracy across `100,000` test points spanning $[e^{-50}, e^{+50}]$, $[10^{-12}, 1]$, and $[0.5, 2.0]$ vs IEEE-754 `math.log`: **`max_ulp = 2`**, **`max_rel_err = 3.41e-16`**.
- Gaussian Monte Carlo draws use **xoshiro256\*\*** + **Marsaglia Polar Method**, requiring only `_log_f64` and hardware `fsqrt` (zero `sin`/`cos` anywhere in the binary).

---

## Interleaved Benchmarks (Apple M4, Compute-Only Median)

Measured on **Apple M4** (10-core, 16 GB RAM, `Apple clang 21.0.0`), 15 interleaved trials per native engine (rotation order per trial, 1 warmup, all workspace allocations **outside** the `CNTVCT_EL0` compute timer) and 3–5 exact matched trials for `statsmodels` (zero extrapolation).

- **Scalar-C flags:** `clang -O3 -mcpu=native -fno-vectorize -fno-slp-vectorize -lm`
- **NEON-C flags:** `clang -O3 -mcpu=native -lm` (explicit 4x-unrolled `<arm_neon.h>` `vfmaq_f64`)
- **Hardware timer note (`CNTVCT_EL0`):** `dist/coint_arm64` emits `LC_BUILD_VERSION` macOS 14.0, so XNU exposes the legacy `24,000,000 Hz` (`~41.7 ns`/tick) virtual counter (`CNTFRQ_EL0 = 24 MHz`). Clang baselines built against the current macOS SDK read Apple M4's native ARMv8.6-A `1,000,000,000 Hz` (`1 ns`/tick) counter. Every binary reads `CNTFRQ_EL0` at runtime and converts `ticks / CNTFRQ_EL0` to milliseconds, cross-checked against wall-clock `time.perf_counter()`.

| Matched Workload | Raw ARM64+NEON (median / IQR) | Clang NEON-C (median / ratio) | Clang Scalar-C (median / ratio) | Python `statsmodels` (median / speedup) |
|---|---:|---:|---:|---:|
| **MC Johansen 10k** (`T=55, K=4, p=2`) | **40.31 ms** (0.34 ms) · `248k/s` | 31.11 ms (`0.77x`) | 46.72 ms (`1.16x`) | 2,776.8 ms (**68.9x** faster) |
| **MC Johansen 10k** (`T=200, K=4, p=2`) | **107.77 ms** (0.33 ms) · `93k/s` | 81.44 ms (`0.76x`) | 178.66 ms (`1.66x`) | 3,013.7 ms (**28.0x** faster) |
| **MC ADF 10k** (`T=200, p=3, const`) | **24.40 ms** (0.15 ms) · `410k/s` | 19.24 ms (`0.79x`) | 39.37 ms (`1.61x`) | 1,196.7 ms (**49.0x** faster) |
| **Rolling US KPSW** (`240w, T=80, K=3`) | **0.40 ms** (0.003 ms) · `603k/s` | 0.33 ms (`0.84x`) | 0.72 ms (`1.81x`) | 65.44 ms (**164.3x** faster) |

*End-to-end wall-clock medians (including subprocess spawn + file I/O):* `44.2 ms` vs `35.0 ms` (MC 10k `T=55`), `111.7 ms` vs `85.3 ms` (MC 10k `T=200`), `27.6 ms` vs `22.4 ms` (MC ADF 10k), and `2.67 ms` vs `2.69 ms` (Rolling 240w — raw ARM64 matches NEON-C end-to-end because zero `libc` startup offsets its `0.06 ms` compute delta).

---

## Verified ARM64 + NEON Disassembly (`otool -tvj dist/coint_arm64`)

Excerpt from the 4x-unrolled 128-bit NEON dot-product kernel (`_dot_neon`, 8 FP64 FMAs per loop iteration across 4 independent vector accumulators `v0..v3`) and the `CNTVCT_EL0` compute-only timer bracket:

| Virtual Address | Hex Word | ARM64 / NEON Instruction | Role |
|---|---|---|---|
| `0x100001200` | `d5033fdf` | `isb` | Serialize instruction pipeline before timer read |
| `0x100001204` | `d53be049` | `mrs x9, CNTVCT_EL0` | Start compute-only virtual counter |
| `0x10000223c` | `ad401404` | `ldp q4, q5, [x0]` | Load 4x FP64 (32 B) from column `a` |
| `0x100002240` | `ad401c26` | `ldp q6, q7, [x1]` | Load 4x FP64 (32 B) from column `b` |
| `0x100002244` | `4e66cc80` | `fmla.2d v0, v4, v6` | 128-bit NEON FP64 FMA accumulator 0 |
| `0x100002248` | `4e67cca1` | `fmla.2d v1, v5, v7` | 128-bit NEON FP64 FMA accumulator 1 |
| `0x10000224c` | `ad414410` | `ldp q16, q17, [x0, #0x20]` | Load next 4x FP64 (32 B) from column `a` |
| `0x100002250` | `ad414c32` | `ldp q18, q19, [x1, #0x20]` | Load next 4x FP64 (32 B) from column `b` |
| `0x100002254` | `4e72ce02` | `fmla.2d v2, v16, v18` | 128-bit NEON FP64 FMA accumulator 2 |
| `0x100002258` | `4e73ce23` | `fmla.2d v3, v17, v19` | 128-bit NEON FP64 FMA accumulator 3 |
| `0x100002288` | `4e61d400` | `fadd.2d v0, v0, v1` | Pairwise NEON accumulator reduction |
| `0x10000124c` | `d53be00b` | `mrs x11, CNTFRQ_EL0` | Read architectural counter frequency |

---

## Scope, Limitations & Where We Lose

1. **Where Clang NEON-C beats raw ARM64 (`0.76x–0.84x` compute time):** On tight Monte Carlo and rolling loops, `clang -O3 -mcpu=native` with explicit `<arm_neon.h>` intrinsics beats our hand-assembled binary by **19–32%**. LLVM aggressively inlines `_dot_neon`, `_chol_decomp`, `_chol_solve_vec`, and `_log_f64` into the replication loop, eliminates call/return overhead, and applies global instruction scheduling across Apple M4's wide out-of-order backend, while our modular hand-written ARM64 keeps `_dot_neon`, `_axpy_neon`, `_chol_*`, and `_log_f64` as separate callable subroutines for readability and auditability (`33.1 KiB` total binary).
2. **Where raw ARM64 wins:** Beats compiled Scalar-C (`-O3 -fno-vectorize`) by **1.16x–1.81x** across all four workloads, beats Python `statsmodels` by **28x–164x**, runs with **zero `libc`/`libm` dependencies** (`nm -u` empty), and matches NEON-C end-to-end on sub-millisecond rolling sweeps (`2.67 ms` vs `2.69 ms`).
3. **Deterministic trend specifications implemented:** Mode 1/2/3 Johansen supports Case 1 (`det_mode=0`, no deterministic terms) and Case 3 (`det_mode=1`, unrestricted constant, matching `statsmodels det_order=0` and Stata `trend(constant)`). Restricted constant (Case 2) and linear trend (Cases 4–5) are not yet emitted.
4. **Dimension bounds & fail-closed safety:** Hard bounds enforce `8 <= T <= 1,000,000`, `K <= 8` (`K <= 6` in MC Mode 2), `lags <= 8` (`M2 <= 64`), and `max_lag <= 12` in Mode 0. All payloads are checked for header magic, size/overflow, finite FP64 inputs (rejecting NaN/Inf with exit `13`), positive-definite Cholesky pivots (`> 1e-15`), LU pivots (`> 1e-14`), ordered Jacobi convergence (`fmax` + `b.mi`, max 64 sweeps), and NaN/Inf/overflow-guarded stdout printing.
5. **Platform scope:** `dist/coint_arm64` targets macOS on Apple Silicon (ARM64 Mach-O + XNU `svc #0x80`). The C baselines compile on any ARM64 POSIX platform with `<arm_neon.h>`.

---

## Quick Start & 6-Gate Local Verification

```bash
# Run all 6 verification gates (read-only manifest SHA-256, binary rebuild + codesign + nm -u,
# C baseline builds, REG-31 & zero-leak hygiene + parity + adversarial safety pytest, lint, cost guard):
bash scripts/verify.sh

# Re-run full multi-oracle parity (StataNow SE + statsmodels + LAPACK) & interleaved benchmarks:
python3 scripts/run_benchmarks.py

# Regenerate publication figure from data/benchmark_results.json:
python3 scripts/make_figure.py
```

### Repository Layout

```text
coint-silicon/
├── silicon/                 # Pure-Python ARM64+NEON encoder, Mach-O emitter & build_coint.py
├── dist/coint_arm64         # Standalone 33,144 B signed raw ARM64+NEON binary (0 libc/libm)
├── baselines/c/             # Matched Scalar-C (coint_c.c) and NEON-intrinsics C (coint_c_simd.c)
├── data/                    # Pinned CRAN Denmark JJ90 & FRED US KPSW CSVs, manifest & benchmark JSON
├── scripts/                 # fetch_data.py, run_benchmarks.py, make_figure.py, verify.sh (6 gates)
├── tests/                   # test_binary_hygiene.py (REG-31, codesign, leaks) & test_parity.py
└── assets/                  # header.jpg & coint_benchmark.png
```

## License

MIT — see [`LICENSE`](LICENSE).

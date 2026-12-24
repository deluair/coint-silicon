# coint-silicon

<p align="center">
  <img src="assets/header.jpg" alt="coint-silicon — Raw ARM64 NEON Cointegration & VECM" width="100%" />
</p>

**Augmented Dickey-Fuller (ADF) with Common-Sample AIC/BIC Lag Selection, Elliott-Rothenberg-Stock (1996) DF-GLS, Johansen (1991) Trace & Max-Eigenvalue Cointegration, Full VECM Estimation, Rolling-Window Trajectories, and 10,000-Replication Driftless `H0: r = 0` Monte Carlo Critical-Value Sweeps in Standalone Raw ARM64 + 128-bit NEON Machine Code.**

Zero compiler, zero assembler, zero linker, zero `libc`, zero `libm` calls. `silicon/build_coint.py` emits a signed `33,144`-byte (`32.4 KiB`) macOS ARM64 Mach-O executable (`dist/coint_arm64`, `3,448` instructions, `15` genuine 128-bit `.2d` NEON FP64 opcodes) directly via pure Python stdlib and invokes XNU BSD syscalls (`open`, `lseek`, `mmap`, `write`, `close`, `exit`) through `svc #0x80`.

> **Mach-O `libSystem` qualification:** macOS `dyld` requires every Mach-O executable to carry a `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` load command so the kernel maps the binary cleanly. `dist/coint_arm64` imports **zero** symbols from `libSystem` or `libm` — verified by `nm -u dist/coint_arm64` returning exit status `0` with an empty symbol table (`no symbols`).

---

## Visual Summary: Empirical Cointegration & Interleaved Throughput

<p align="center">
  <img src="assets/coint_benchmark.png" alt="Empirical Cointegrating Residuals, Rolling Johansen Trace & Interleaved Throughput" width="100%" />
</p>

- **Panel A (Top-Left):** Unclipped standardized cointegrating equilibrium residuals ($\hat{\beta}' Y_{t-1}$) directly from `dist/coint_arm64` Mode 1 for both datasets: Johansen & Juselius (1990) Danish Money Demand (`1974Q1–1987Q3`, imposed $r = 1$) and the first of two cointegrating relations (`ECT1 of 2`) for live BEA/FRED US Balanced-Growth (`1947Q1–2026Q3`, imposed $r = 2$, full range including the `-3.997σ` 1951 trough).
- **Panel B (Bottom-Left):** Rolling 80-quarter Johansen Trace trajectories (`240` windows in `0.40 ms` via Mode 3) for `H0: r = 0` and `H0: r <= 1`, plotted against two **`H0: r = 0`-only** 95% critical values: the asymptotic Case-3 value (`29.8`) and our 10,000-replication driftless finite-sample Monte Carlo 95% quantile (`34.0` at $T = 80, K = 3$, computed in `33.48 ms` via Mode 2). No Monte Carlo critical value is plotted for `H0: r <= 1` because rank-0 simulations do not govern higher-rank nulls.
- **Panel C (Right):** Interleaved 15-trial compute-only throughput (Apple M4, allocation outside `CNTVCT_EL0`) comparing `Raw ARM64+NEON`, `Clang NEON-C (-O3)`, `Clang Scalar-C (-O3 -fno-vectorize)`, and matched `Python statsmodels`.

---

## Primary-Source Datasets & Econometric Qualifications

Both datasets are downloaded from primary public sources, formatted with LF line endings (`.gitattributes`), and SHA-256 pinned in [`data/manifest.json`](data/manifest.json) (verified read-only and fail-closed by `scripts/fetch_data.py --verify`):

1. **Danish Money Demand (`data/denmark_jj1990.csv`, 55 quarterly obs, `1974:01–1987:03`)**
   - Variables: `LRM` (log real M2), `LRY` (log real income), `LPY` (log price deflator), `IBO` (bond rate), `IDE` (deposit rate).
   - Source: Official CRAN `urca` GitHub mirror (`denmark.rda`), originally published in **Johansen, S. & Juselius, K. (1990)**, *"Maximum Likelihood Estimation and Inference on Cointegration — With Applications to the Demand for Money"*, *Oxford Bulletin of Economics and Statistics*, 52(2), 169–210.
   - Estimated VAR(2), unrestricted constant (`r = 1` imposed): $\text{Trace}(0) = 48.8037 > 47.21$ (asymptotic 5% CV), $\text{Trace}(1) = 17.2902 < 29.68$, $\text{MaxEig}(0) = 31.5136$, $\hat{\beta}' = [1,\ -0.9757,\ 5.4086,\ -4.1624]$, $\hat{\alpha}_{\text{LRM}} = -0.2815$, $\ell = 644.7542$.
   - **Finite-sample qualification:** Our 10,000-rep driftless `H0: r = 0` Monte Carlo Trace quantiles at $T = 55, K = 4, p = 2$ are `52.49` (10%), `56.32` (5%), and `63.81` (1%), with 5% MaxEig quantile `31.44`. Because $\text{Trace}(0) = 48.80 < 56.32$ (and `< 52.49`), **the finite-sample driftless Trace test does not reject `H0: r = 0`** (and `MaxEig(0) = 31.51` is knife-edge against `31.44`). Imposing `r = 1` for the VECM rests on the asymptotic 5% table and prior literature, not a finite-sample rejection. Note also that our Case-3 unrestricted-constant benchmark omits centered quarterly seasonal dummies and differs from Johansen & Juselius (1990)'s restricted-constant specification.
2. **US Balanced-Growth System (`data/fred_kpsw1991.csv`, 319 quarterly obs, `1947-01-01` to `2026-07-01`)**
   - Variables: `GDPC1` (Real GDP), `PCECC96` (Real PCE), `GPDIC1` (Real Gross Private Domestic Investment) and natural logs `log_y`, `log_c`, `log_i`.
   - Source: Live BEA/FRED series via `fred.stlouisfed.org`, extending **King, R. G., Plosser, C. I., Stock, J. H. & Watson, M. W. (1991)**, *"Stochastic Trends and Economic Fluctuations"*, *American Economic Review*, 81(4), 819–840.
   - Estimated VAR(2), unrestricted constant (`r = 2` imposed): $\text{Trace}(0) = 65.6544$, $\text{Trace}(1) = 21.8536$, $\text{Trace}(2) = 6.1835$, $\text{MaxEig}(0) = 43.8007$, $\ell = 2888.8159$.
   - **Rank-test qualification:** Because $\text{Trace}(2) = 6.1835 > 3.8415$ (statsmodels/Osterwald-Lenum asymptotic 5% CV for `H0: r <= 2`), **sequential Johansen testing at 5% rejects `r <= 2`** on this extended 1947–2026 sample under an unrestricted constant. Imposing `r = 2` follows the King–Plosser–Stock–Watson (1991) balanced-growth theoretical restriction (`c - y` and `i - y` great ratios), not sequential test acceptance.

**Methodological References:**
- Dickey, D. A. & Fuller, W. A. (1979), *"Distribution of the Estimators for Autoregressive Time Series with a Unit Root"*, *JASA*, 74(366), 427–431.
- Elliott, G., Rothenberg, T. J. & Stock, J. H. (1996), *"Efficient Tests for an Autoregressive Unit Root"*, *Econometrica*, 64(4), 813–836.
- Johansen, S. (1988), *"Statistical Analysis of Cointegration Vectors"*, *JEDC*, 12(2–3), 231–254; Johansen, S. (1991), *"Estimation and Hypothesis Testing of Cointegration Vectors in Gaussian Vector Autoregressive Models"*, *Econometrica*, 59(6), 1551–1580.

---

## Verified Numerical Parity (`Class A` vs Cholesky/Stata/C: `3.29e-12`; `Class B` incl. `statsmodels` Rolling: `1.22e-11`)

Every statistic emitted by `dist/coint_arm64` is cross-verified against **live StataNow 19.5 SE** (`dfuller`, `dfgls`, `vecrank`, `vec` with `asdouble`), **Python `statsmodels` 0.14.4** (`adfuller`, `coint_johansen`, `VECM`), an independent **LAPACK Cholesky-whitened reference**, and both compiled C baselines (`build/coint_c_simd` and `build/coint_c`).

- **Error metric definition:** The table reports raw absolute errors unless marked **mixed** (`|a - b| / max(1, |b|)` — absolute whenever `|b| < 1`, relative whenever `|b| >= 1`) or **true rel** (`|a - b| / |b|` over nonzero entries, reported separately below for small-magnitude quantities $\lambda, \hat{\alpha}, \hat{\Sigma}$).
- **Dynamic parity classification in [`data/benchmark_results.json`](data/benchmark_results.json):**
  - **All-oracle inclusive (includes all 240 `statsmodels` rolling windows):** max mixed error **`1.22e-11`** (rolling window 142, `2002-04-01`) -> **`Parity Class B`** (`< 1e-8`).
  - **Cholesky-whitened & primary oracles (all StataNow 19.5 SE, full-sample `statsmodels`, all 240 LAPACK Cholesky-whitened rolling windows, and C baselines):** max mixed error **`3.29e-12`** -> **`Parity Class A`** (`< 1e-11`); Denmark raw max absolute error **`1.89e-12`**.

| Test Suite / Dataset | Metric | vs StataNow 19.5 SE | vs `statsmodels` 0.14.4 | vs NEON-C / LAPACK |
|---|---|---:|---:|---:|
| Denmark JJ90 (`LRM`, const) | ADF (`p = 0..4`) + AIC/BIC lag (`4`/`2`) | `1.01e-12` abs | `1.02e-12` abs (lag exact) | `3.84e-13` abs (NEON-C) |
| Denmark JJ90 (`LRM`, const) | ERS DF-GLS (`p = 1..4`) | `9.29e-14` abs | `3.84e-14` abs (NumPy ERS) | `3.84e-13` abs (NEON-C) |
| Denmark JJ90 (`LRM`, trend) | ADF (`p = 0..4`) + AIC/BIC lag (`4`/`2`) | `1.88e-12` abs | `1.89e-12` abs (lag exact) | `8.16e-13` abs (NEON-C) |
| Denmark JJ90 (`LRM`, trend) | ERS DF-GLS (`p = 1..4`) | `3.11e-14` abs | `2.41e-14` abs (NumPy ERS) | `8.16e-13` abs (NEON-C) |
| Denmark JJ90 (`K=4, p=2, r=1`) | Eigenvalues $\lambda_1 \dots \lambda_4$ (abs / true rel) | `1.24e-14` / `3.21e-14` | `3.54e-15` / `5.98e-14` | `1.28e-12` abs (all Mode 1) |
| Denmark JJ90 (`K=4, p=2, r=1`) | Trace / Max-Eig | `7.60e-13` / `1.19e-12` | `3.77e-13` / `3.34e-13` | `1.28e-12` abs (all Mode 1) |
| Denmark JJ90 (`K=4, p=2, r=1`) | VECM $\hat{\beta}$ / $\hat{\alpha}$ / $\ell$ (abs) | `1.01e-13` / `2.35e-15` / `0.00e+00` | `1.62e-13` / `7.72e-15` / `0.00e+00` | `1.28e-12` abs (all Mode 1) |
| US FRED KPSW (`log_y`, trend) | ADF (`0..8`) / DF-GLS (`1..8`) | `3.41e-12` / `6.18e-13` | `3.41e-12` / `1.43e-13` | — |
| US FRED KPSW (`K=3, p=2, r=2`) | Eigenvalues / $\hat{\beta}$ / $\hat{\alpha}$ (abs) | `2.06e-14` / `1.12e-14` / `5.90e-13` | `9.50e-14` / `9.44e-15` / `7.72e-15` | `2.28e-11` abs (`7.23e-13` mixed) |
| US FRED KPSW (`K=3, p=2, r=2`) | Trace / Max-Eig (abs)* | `1.32e-11` / `6.85e-12` | `2.03e-11` / `3.17e-11` | `7.23e-13` mixed |
| US FRED Rolling (`240` win, `T=80`) | Trace across all 240 windows (mixed)* | — | `1.22e-11` mixed (w142) | `8.32e-13` mixed (LAPACK) |
| MC Sweep (`10,000` reps, `T=55, K=4`) | 80,000 Trace + Max-Eig stats | — | — | `6.04e-13` abs (NEON-C) |

**True relative errors on small-magnitude quantities (`|a - b| / |b|`):**
- Denmark JJ90: $\lambda$ `5.98e-14` (SM) / `3.21e-14` (Stata), $\hat{\alpha}$ `2.13e-13` (SM) / `8.08e-14` (Stata), $\hat{\Sigma}$ `1.30e-13` (SM), free $\hat{\beta}$ `3.88e-14` (SM).
- US FRED KPSW: $\lambda$ `3.26e-12` (SM) / `4.26e-13` (Stata), $\hat{\alpha}$ `1.15e-12` (SM) / `1.66e-11` (Stata), $\hat{\Sigma}$ `1.76e-15` (SM), free $\hat{\beta}$ `2.52e-14` (SM).

*\*Conditioning transparency:* On the 319-quarter US KPSW system ($\kappa(S_{11}) \approx 8{,}821$), **StataNow 19.5 SE and `statsmodels` 0.14.4 themselves disagree by `2.48e-11` absolute** (`2.04e-11` on Trace) because `statsmodels` explicitly inverts $S_{11}$ rather than Cholesky-whitening $L_0^{-1} S_{01} L_1'^{-1}$. Similarly, on rolling window 142 (`2002-04-01`, $\kappa(S_{11}) = 4{,}307$), LAPACK Cholesky-whitened differs from `statsmodels` by `1.214e-11` mixed while `dist/coint_arm64` matches LAPACK to **`8.32e-13` mixed** and differs from `statsmodels` by **`1.222e-11` mixed** (yielding **Class B** when `statsmodels` rolling is included in the aggregate).

### Pure-ARM64 Transcendental `_log_f64` Accuracy (Zero `libm`)
- Algorithm: IEEE-754 exponent/mantissa extraction, range reduction to $m \in [\sqrt{2}/2, \sqrt{2})$, $u = (m-1)/(m+1)$, 10-term Horner polynomial in $w = u^2$ with fused `fmadd`, and Cody-Waite `LN2_HI`/`LN2_LO` reconstruction.
- Verified across `100,000` test points spanning $[e^{-50}, e^{+50}]$, $[10^{-12}, 1]$, and $[0.5, 2.0]$ against IEEE-754 `math.log` using **hardware IEEE-754 fused multiply-add** (`libSystem` `fma`, matching ARM64 `fmadd_d` rounding bit-for-bit): **`max_ulp = 2`**, **`max_rel_err = 3.41e-16`**.
- Gaussian Monte Carlo draws use **xoshiro256\*\*** + **Marsaglia Polar Method**, requiring only `_log_f64` and hardware `fsqrt` (zero `sin`/`cos` anywhere in the binary).

---

## Interleaved Benchmarks (Apple M4, Compute-Only Median)

Measured on **Apple M4** (10-core, 16 GB RAM, `Apple clang 21.0.0`), 15 interleaved trials per native engine (rotation order per trial, 1 warmup, all workspace allocations **outside** the `CNTVCT_EL0` compute timer) and 3–5 exact matched trials for `statsmodels` (zero extrapolation).

- **NEON-C flags:** `clang -O3 -mcpu=native -lm` (explicit 4x-unrolled `<arm_neon.h>` `vfmaq_f64`, calls imported `libSystem` `log()`)
- **Scalar-C flags:** `clang -O3 -mcpu=native -fno-vectorize -fno-slp-vectorize -lm` (non-vectorized control to isolate SIMD gain)
- **Hardware timer note (`CNTVCT_EL0`):** `dist/coint_arm64` emits `LC_BUILD_VERSION` macOS 14.0, so XNU exposes the legacy `24,000,000 Hz` (`~41.7 ns`/tick) virtual counter (`CNTFRQ_EL0 = 24 MHz`). Clang baselines built against the current macOS SDK read Apple M4's native ARMv8.6-A `1,000,000,000 Hz` (`1 ns`/tick) counter. Every binary reads `CNTFRQ_EL0` at runtime and converts `ticks / CNTFRQ_EL0` to milliseconds, cross-checked against wall-clock `time.perf_counter()`.

| Matched Workload | Raw ARM64+NEON (median / IQR) | Clang NEON-C (median / ratio) | Clang Scalar-C (median / ratio) | Python `statsmodels` (median / speedup) |
|---|---:|---:|---:|---:|
| **MC Johansen 10k** (`T=55, K=4, p=2`) | **39.89 ms** (0.18 ms) · `251k/s` | 30.78 ms (`0.77x`) | 44.65 ms (`1.12x`) | 2,709.4 ms (**67.9x** faster) |
| **MC Johansen 10k** (`T=200, K=4, p=2`) | **107.41 ms** (0.28 ms) · `93k/s` | 81.78 ms (`0.76x`) | 175.62 ms (`1.64x`) | 2,981.5 ms (**27.8x** faster) |
| **MC ADF 10k** (`T=200, p=3, const`) | **24.28 ms** (0.09 ms) · `412k/s` | 17.21 ms (`0.71x`) | 39.34 ms (`1.62x`) | 1,176.5 ms (**48.4x** faster) |
| **Rolling US KPSW** (`240w, T=80, K=3`) | **0.40 ms** (0.006 ms) · `596k/s` | 0.34 ms (`0.83x`) | 0.73 ms (`1.81x`) | 65.9 ms (**163.4x** faster) |

*End-to-end wall-clock medians (including subprocess spawn + file I/O):* `43.3 ms` vs `34.5 ms` (MC 10k `T=55`), `111.9 ms` vs `86.5 ms` (MC 10k `T=200`), `27.6 ms` vs `20.2 ms` (MC ADF 10k), and `3.45 ms` vs `3.39 ms` (Rolling 240w — on sub-millisecond workloads, end-to-end latency is dominated by process launch and file I/O; startup components were not profiled separately).

---

## Verified ARM64 + NEON Disassembly (`otool -tvj dist/coint_arm64`)

Excerpt from the 4x-unrolled 128-bit NEON dot-product kernel (`_dot_neon`, 8 FP64 FMAs per loop iteration across 4 independent vector accumulators `v0..v3`) and the `CNTVCT_EL0` compute-only timer bracket:

| Virtual Address | Hex Word | ARM64 / NEON Instruction | Role |
|---|---|---|---|
| `0x100001200` | `d5033fdf` | `isb` | Serialize instruction pipeline before timer read |
| `0x100001204` | `d53be049` | `mrs x9, CNTVCT_EL0` | Start compute-only virtual counter |
| `0x100002240` | `ad401404` | `ldp q4, q5, [x0]` | Load 4x FP64 (32 B) from column `a` |
| `0x100002244` | `ad401c26` | `ldp q6, q7, [x1]` | Load 4x FP64 (32 B) from column `b` |
| `0x100002248` | `4e66cc80` | `fmla.2d v0, v4, v6` | 128-bit NEON FP64 FMA accumulator 0 |
| `0x10000224c` | `4e67cca1` | `fmla.2d v1, v5, v7` | 128-bit NEON FP64 FMA accumulator 1 |
| `0x100002250` | `ad414410` | `ldp q16, q17, [x0, #0x20]` | Load next 4x FP64 (32 B) from column `a` |
| `0x100002254` | `ad414c32` | `ldp q18, q19, [x1, #0x20]` | Load next 4x FP64 (32 B) from column `b` |
| `0x100002258` | `4e72ce02` | `fmla.2d v2, v16, v18` | 128-bit NEON FP64 FMA accumulator 2 |
| `0x10000225c` | `4e73ce23` | `fmla.2d v3, v17, v19` | 128-bit NEON FP64 FMA accumulator 3 |
| `0x10000228c` | `4e61d400` | `fadd.2d v0, v0, v1` | Pairwise NEON accumulator reduction |
| `0x10000124c` | `d53be00b` | `mrs x11, CNTFRQ_EL0` | Read architectural counter frequency |

---

## Scope, Limitations & Where We Lose

1. **Where Clang NEON-C beats raw ARM64 (`0.71x–0.83x` compute time):** Our primary native peer is `Clang NEON-C` (`-O3 -mcpu=native` with `<arm_neon.h>`), which beats `dist/coint_arm64` by **17–29%** on compute-only loops. LLVM aggressively inlines `dot_neon`, `axpy_neon`, `chol_decomp`, and `chol_solve_vec` into the replication loop, calls Apple's optimized imported `libSystem` `log()`, and performs global out-of-order instruction scheduling across Apple M4's wide backend. By contrast, `dist/coint_arm64` (`32.4 KiB` total binary, zero `libm`) keeps its subroutines modular and uses its own self-contained `_log_f64`. `Clang Scalar-C` (`-fno-vectorize -fno-slp-vectorize`) is a non-vectorized control included specifically to isolate the SIMD speedup (`1.12x–1.81x`).
2. **Monte Carlo null specification & rank applicability:** Mode 2 simulates `K` independent **driftless** Gaussian random walks (`H0: r = 0`, zero drift) over `10,000` finite-sample replications. Standard asymptotic Case-3 tables (`47.21`, `29.68`, `29.80`) allow linear drift in the data-generating process, so part of the difference between simulated `34.03` and asymptotic `29.80` (and `56.32` vs `47.21`) reflects the driftless null and 10,000-draw Monte Carlo sampling error in addition to finite-sample size distortion. Furthermore, rank-0 ordered quantiles do **not** provide valid critical values for `H0: r <= 1` or higher-rank nulls; only `H0: r = 0` critical values are reported.
3. **Empirical specification caveats:** Our Denmark JJ90 benchmark uses Case 3 (unrestricted constant, no seasonal dummies) from CRAN `urca` rather than Johansen & Juselius (1990)'s restricted-constant + centered seasonal dummies specification, and its finite-sample driftless `Trace(0) = 48.80 < 56.32` does not reject `r = 0`. Our US KPSW benchmark imposes `r = 2` from balanced-growth theory despite `Trace(2) = 6.1835 > 3.8415`.
4. **Deterministic trend specifications implemented:** Mode 1/2/3 Johansen supports Case 1 (`det_mode=0`, no deterministic terms) and Case 3 (`det_mode=1`, unrestricted constant, matching `statsmodels det_order=0` and Stata `trend(constant)`). Restricted constant (Case 2) and linear trend (Cases 4–5) are not yet emitted.
5. **Scale-dependent singularity thresholds & dimension bounds:** Hard bounds enforce `8 <= T <= 1,000,000`, `K <= 8` (`K <= 6` in MC Mode 2), `lags <= 8` (`M2 <= 64`), **`T_eff - M2 >= 2*K`** (preventing structurally singular intersecting residual spaces in Modes 1–3), and `max_lag <= 12` in Mode 0. Singularity guards use **absolute** thresholds (`Cholesky pivot > 1e-15`, `LU pivot > 1e-14`, `1 - eig > 1e-15`), which are unit-dependent: rescaling valid series to very small magnitudes can trigger exit `14`, while near-collinear series in very large units can pass. All payloads also check header magic, size/overflow, finite FP64 inputs (rejecting NaN/Inf with exit `13`), Jacobi convergence (`fmax` + `b.mi`, max 64 sweeps), and NaN/Inf/overflow-guarded stdout printing.
6. **Platform scope & data provenance:** `dist/coint_arm64` targets macOS on Apple Silicon (ARM64 Mach-O + XNU `svc #0x80`). The C baselines compile on any ARM64 POSIX platform with `<arm_neon.h>`. Live FRED series are subject to historical BEA revisions; `scripts/fetch_data.py --download` refuses to overwrite the pinned `data/manifest.json` unless `--update-manifest` is passed explicitly.

---

## Quick Start & 6-Gate Local Verification

```bash
# Run all 6 verification gates (fail-closed manifest SHA-256, binary rebuild + codesign + nm -u,
# C baseline builds, REG-31 SP/XZR & zero-leak hygiene + parity + safety pytest, PNG + ruff lint, cost guard):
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
├── dist/coint_arm64         # Standalone 33,144 B (32.4 KiB) signed raw ARM64+NEON binary (0 libc/libm)
├── baselines/c/             # Matched Scalar-C (coint_c.c) and NEON-intrinsics C (coint_c_simd.c)
├── data/                    # Pinned CRAN Denmark JJ90 & FRED US KPSW CSVs, manifest & benchmark JSON
├── scripts/                 # fetch_data.py, run_benchmarks.py, make_figure.py, verify.sh (6 gates)
├── tests/                   # test_binary_hygiene.py (SP/XZR, codesign, leaks) & test_parity.py
└── assets/                  # header.jpg & coint_benchmark.png
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (coint-silicon):** **No — Rust / C (LLVM) with explicit NEON intrinsics is strictly better here (`0.76×` vs matched NEON-C / LLVM).** Clang NEON-C beats raw ASM by 1.31× on repeated small-matrix generalized eigenproblems & OLS regressions; C/Rust captures 100% of the 28×–163× gain over statsmodels. Because Rust (`rustc -C opt-level=3 -C target-cpu=native` + `std::arch::aarch64`) shares the same LLVM AArch64 backend as Clang `-O3 -mcpu=native`, Rust/C delivers faster execution, compile-time safety, `x86_64`/Linux portability, and easy multi-core scaling without raw assembly maintenance.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Johansen 10k MC sweep (T=200, K=4, p=2)`) | **`107.41 ms`** (`1.00×`) | `81.78 ms` (**`0.76×`**) | `175.62 ms` (`1.64×`) | 2,981.5 ms (`27.8×` vs statsmodels (163× rolling KPSW)) |
| **Binary Footprint & Imports** | **`33,144 B`**, `58` NEON/Q ops, **`0` libc/libm imports** | `83,984 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

## License

MIT — see [`LICENSE`](LICENSE).

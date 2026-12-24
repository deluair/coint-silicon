#!/usr/bin/env python3
"""Generate publication-quality dark editorial figure `assets/coint_benchmark.png`.

Reads exclusively from `data/benchmark_results.json` so every plotted curve, critical
value, and speedup bar matches the verified benchmark artifact 1:1.
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_JSON = ROOT / "data" / "benchmark_results.json"
OUT_PNG = ROOT / "assets" / "coint_benchmark.png"

BG = "#0B0F19"
PANEL_BG = "#111827"
GRID = "#1F2937"
FG = "#E5E7EB"
MUTED = "#9CA3AF"
PINK = "#F472B6"
CYAN = "#38BDF8"
EMERALD = "#34D399"
AMBER = "#FBBF24"
SLATE = "#64748B"


def main() -> int:
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    fs = data["figure_series"]
    bm = data["benchmarks"]
    env = data["environment"]
    parity = data["parity"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.9,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": FG,
    })

    fig = plt.figure(figsize=(15.5, 8.2), dpi=200, facecolor=BG)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.0, 1.05], wspace=0.24, hspace=0.34)

    ax_ect = fig.add_subplot(gs[0, 0])
    ax_roll = fig.add_subplot(gs[1, 0])
    ax_bench = fig.add_subplot(gs[:, 1])

    for ax in (ax_ect, ax_roll, ax_bench):
        ax.set_facecolor(PANEL_BG)
        ax.grid(True, color=GRID, linestyle="--", linewidth=0.65, alpha=0.85)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # --- Panel A (top-left): Cointegrating Equilibrium Residuals (Denmark JJ1990 & US KPSW 1991) ---
    den_ect = np.array(fs["denmark_ect_centered"], dtype=float)
    den_z = den_ect / np.std(den_ect)
    den_x = np.linspace(1974.5, 1987.5, len(den_z))

    fred_ect = np.array(fs["fred_ect0_centered"], dtype=float)
    fred_z = fred_ect / np.std(fred_ect)
    fred_x = np.linspace(1947.5, 2026.5, len(fred_z))

    # Plot standardized equilibrium residuals on normalized time axis or dual-epoch subplot?
    # Cleanest: plot US KPSW full 1947-2026 AND Denmark 1974-1987 on the SAME real calendar year axis (1947-2027)!
    ax_ect.axhline(0.0, color=MUTED, linewidth=0.9, linestyle="-", alpha=0.55)
    ax_ect.axhspan(-2.0, 2.0, color=CYAN, alpha=0.06)
    ax_ect.plot(fred_x, fred_z, color=CYAN, linewidth=1.6, label="US KPSW ECT₁ of 2 (r=2 imposed, 1947–2026)")
    ax_ect.plot(den_x, den_z, color=PINK, linewidth=2.1, label="Denmark JJ90 ECT (r=1 imposed, 1974–1987)")
    ax_ect.set_xlim(1946, 2028)
    y_min = float(min(np.min(fred_z), np.min(den_z)))
    y_max = float(max(np.max(fred_z), np.max(den_z)))
    ax_ect.set_ylim(min(-4.35, y_min - 0.35), max(4.45, y_max + 0.55))
    ax_ect.set_ylabel("Standardized ECT (σ)", fontsize=10, color=FG, fontweight="bold")
    ax_ect.set_title("A. Standardized Cointegrating Residuals (VECM β'Yₜ₋₁, unclipped)", fontsize=11.3, fontweight="bold", loc="left", pad=9, color=FG)
    ax_ect.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.2)

    # --- Panel B (bottom-left): Rolling 80-Quarter Johansen Trace Test (US KPSW 1947-2026) ---
    roll_tr0 = np.array(fs["fred_rolling_trace_r0"], dtype=float)
    roll_tr1 = np.array(fs["fred_rolling_trace_r1"], dtype=float)
    cv95_fs = float(fs["fred_rolling_cv95_r0_finite_sample_driftless_mc"])
    cv95_as = float(fs["fred_rolling_cv95_r0_asymptotic"])
    roll_years = np.array([int(d[:4]) + (int(d[5:7]) - 1) / 12.0 for d in fs["fred_rolling_end_dates"]])

    ax_roll.plot(roll_years, roll_tr0, color=CYAN, linewidth=1.9, label="Rolling Trace H₀: r = 0 (80Q window)")
    ax_roll.plot(roll_years, roll_tr1, color=EMERALD, linewidth=1.35, alpha=0.85, label="Rolling Trace H₀: r ≤ 1 (no MC CV plotted)")
    ax_roll.axhline(cv95_fs, color=PINK, linewidth=1.4, linestyle="--", label=f"H₀: r = 0 95% Driftless MC CV (10k, T=80): {cv95_fs:.1f}")
    ax_roll.axhline(cv95_as, color=AMBER, linewidth=1.2, linestyle=":", label=f"H₀: r = 0 95% Asymptotic CV (K=3): {cv95_as:.1f}")
    ax_roll.fill_between(roll_years, cv95_fs, roll_tr0, where=(roll_tr0 >= cv95_fs), color=CYAN, alpha=0.14)
    ax_roll.set_xlim(float(roll_years[0]) - 1.0, float(roll_years[-1]) + 1.5)
    ax_roll.set_ylim(0, max(float(np.max(roll_tr0)) * 1.18, 78.0))
    ax_roll.set_xlabel("Rolling Window End Year (Quarterly BEA/FRED)", fontsize=10, color=FG)
    ax_roll.set_ylabel("Johansen Trace Statistic", fontsize=10, color=FG, fontweight="bold")
    ax_roll.set_title("B. Rolling Johansen Trace vs H₀: r = 0 Critical Values (Driftless MC & Asymptotic)", fontsize=11.0, fontweight="bold", loc="left", pad=9, color=FG)
    ax_roll.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=7.6, ncol=1)

    # --- Panel C (right): Matched Throughput (reps/sec or windows/sec, log scale) ---
    w_specs = [
        ("mc_johansen_10k_T55_K4", "MC Johansen 10k\n(T=55, K=4)", 10000),
        ("mc_johansen_10k_T200_K4", "MC Johansen 10k\n(T=200, K=4)", 10000),
        ("mc_adf_10k_T200_p3", "MC ADF 10k\n(T=200, p=3)", 10000),
        ("rolling_fred_240w_K3", "Rolling US KPSW\n(240w, T=80, K=3)", 240),
    ]

    engines = [
        ("arm64_neon", "Raw ARM64+NEON (0 libc)", PINK),
        ("c_neon", "Clang NEON-C (-O3)", CYAN),
        ("c_scalar", "Clang Scalar-C (-O3)", AMBER),
        ("statsmodels", "Python statsmodels", SLATE),
    ]

    y_pos = np.arange(len(w_specs))
    bar_h = 0.185
    offsets = [-1.5 * bar_h, -0.5 * bar_h, 0.5 * bar_h, 1.5 * bar_h]

    max_tput = 0.0
    for (ekey, elabel, color), off in zip(engines, offsets):
        tputs = []
        for wkey, _, n_units in w_specs:
            ms = float(bm[wkey][ekey]["median_ms"])
            tput = n_units / (ms / 1000.0)
            tputs.append(tput)
            max_tput = max(max_tput, tput)
        bars = ax_bench.barh(y_pos + off, tputs, height=bar_h * 0.92, color=color, label=elabel, edgecolor="none", alpha=0.95)
        for bar, tp, (wkey, _, _) in zip(bars, tputs, w_specs):
            ms = float(bm[wkey][ekey]["median_ms"])
            txt = f"{tp/1e3:.0f}k/s ({ms:.1f}ms)" if tp >= 10000 else f"{tp:,.0f}/s ({ms:.0f}ms)"
            if ms < 1.0:
                txt = f"{tp/1e3:.0f}k/s ({ms:.2f}ms)"
            ax_bench.text(
                tp * 1.14,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                va="center",
                ha="left",
                fontsize=7.7,
                color=FG if ekey in ("arm64_neon", "c_neon") else MUTED,
                fontweight="bold" if ekey == "arm64_neon" else "normal",
            )

    ax_bench.set_xscale("log")
    ax_bench.set_xlim(400, max_tput * 16.0)
    ax_bench.set_ylim(3.95, -0.58)
    ax_bench.set_yticks(y_pos)
    ax_bench.set_yticklabels([lbl for _, lbl, _ in w_specs], fontsize=9.5, color=FG, fontweight="bold")
    ax_bench.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}k" if x >= 1000 else f"{int(x)}"))
    ax_bench.set_xlabel("Matched Compute-Only Throughput (replications or windows / sec, log scale)", fontsize=9.5, color=FG)
    ax_bench.set_title("C. Interleaved Sweep Throughput (Compute-Only Median)", fontsize=11.5, fontweight="bold", loc="left", pad=9, color=FG)
    ax_bench.legend(loc="lower center", ncol=2, frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.3)

    fig.suptitle(
        f"coint-silicon — Raw ARM64+NEON Cointegration & VECM on {env['cpu']} "
        f"(Class {parity['parity_class_cholesky_oracles']} vs LAPACK/Stata/C: {parity['overall_max_mixed_err_cholesky_oracles']:.2e}; "
        f"Class {parity['parity_class']} incl. SM rolling: {parity['overall_max_mixed_err']:.2e})",
        fontsize=12.2,
        fontweight="bold",
        color=FG,
        y=0.975,
    )
    fig.text(
        0.5,
        0.012,
        f"Sources: CRAN urca denmark (Johansen & Juselius 1990, OBES) & BEA/FRED GDPC1/PCECC96/GPDIC1 (1947Q1–2026Q3). "
        f"Oracles: {env['stata_oracle']} + Python statsmodels. 15 interleaved native trials; allocation outside CNTVCT_EL0.",
        ha="center",
        fontsize=8.2,
        color=MUTED,
    )

    fig.subplots_adjust(left=0.065, right=0.98, top=0.90, bottom=0.085)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

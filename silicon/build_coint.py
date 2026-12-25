#!/usr/bin/env python3
"""Emit standalone raw ARM64+NEON Mach-O executable `dist/coint_arm64`.

Zero compiler, zero assembler, zero linker, zero libc/libm calls (direct XNU svc #0x80).
Implements exact FP64 + 128-bit NEON vectorized:
  - Mode 0: Augmented Dickey-Fuller (ADF) & Elliott-Rothenberg-Stock (1996) DF-GLS
            across lags p = 0..max_lag with AIC/BIC lag selection.
  - Mode 1: Johansen (1991) Reduced-Rank Regression & Generalized Eigenvalue Solve
            (Frisch-Waugh R0/R1 -> S00,S01,S11 -> Cholesky whitening -> Cyclic Symmetric
            Jacobi eigensolver -> Trace & Max-Eigenvalue stats, Phillips-normalized beta,
            adjustment speeds alpha, short-run Gamma/const, residual covariance Sigma,
            log-likelihood, and cointegrating residuals ECT).
  - Mode 2: High-Throughput Monte Carlo Critical-Value Sweep (xoshiro256** + Marsaglia
            Polar Gaussian RNG -> n_reps simulated I(1) random walks -> Johansen or ADF).
  - Mode 3: Rolling-Window Johansen Cointegration Trace & Max-Eigenvalue Trajectory.
"""

from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

# Binary protocol constants
IN_MAGIC = 0x434F494E54363401  # "COINT64\x01"
OUT_MAGIC = 0x434F494E544F5554  # "COINTOUT"

# Fixed scratchpad offsets inside x_small (total = 81920 bytes = 80 KiB)
OFF_G22 = 0  # 64*64*8 = 32768
OFF_L22 = 32768  # 64*64*8 = 32768
OFF_RHS = 65536  # 64*8 = 512
OFF_SOL = 66048  # 64*8 = 512
OFF_S00 = 66560  # 8*8*8 = 512
OFF_S01 = 67072  # 512
OFF_S11 = 67584  # 512
OFF_L0 = 68096  # 512
OFF_L1 = 68608  # 512
OFF_L0I = 69120  # 512
OFF_L1I = 69632  # 512
OFF_TMP1 = 70144  # 512
OFF_WMAT = 70656  # 512
OFF_MMAT = 71168  # 512
OFF_UMAT = 71680  # 512
OFF_EIG = 72192  # 8*8 = 64
OFF_TR = 72256  # 64
OFF_MX = 72320  # 64
OFF_VHAT = 72448  # 512
OFF_VTOP = 72960  # 512
OFF_VINV = 73472  # 512
OFF_BETA = 73984  # 512
OFF_GBET = 74496  # 512
OFF_ALPH = 75008  # 512
OFF_SIG = 75520  # 512
OFF_RNG = 76032  # 64 (4 x u64 state + spare)
OFF_B2 = 76160  # 8*64*8 = 4096 (K x M2)
SMALL_SCRATCH_SIZE = 81920


def _add_offset(asm: Arm64Asm, dst: int, base: int, offset: int, tmp: int = 16) -> None:
    """Compute dst = base + offset cleanly for any 64-bit offset."""
    if offset == 0:
        if dst != base:
            asm.mov(dst, base)
    elif 0 < offset < 4096:
        asm.add_imm(dst, base, offset)
    else:
        asm.mov_imm64(tmp, offset)
        asm.add(dst, base, tmp)


# ---------------------------------------------------------------------------
# Hardened Safe Decimal FP64 Printer (NaN / Inf / -Inf / Overflow guarded!)
# ---------------------------------------------------------------------------
def emit_print_f64_safe(asm: Arm64Asm, fn_label: str = "_print_f64_safe") -> None:
    """Print D0 to stdout as `[-]INT.FFFFFFFFF` (9 decimals) or `nan`/`inf`/`-inf`/`overflow`.

    Explicitly guards exponent == 0x7FF (NaN/Inf) and |d0| >= 9e9 so `fcvtzs` never
    overflows and the digit loop never hangs. Preserves x19-x28, FP, LR.
    """
    asm.add_f64_const(f"{fn_label}_scale", 1_000_000_000.0)
    asm.add_f64_const(f"{fn_label}_half", 0.5)
    asm.add_f64_const(f"{fn_label}_limit", 9_000_000_000.0)
    asm.add_rodata(f"{fn_label}_str_nan", b"nan", align=4)
    asm.add_rodata(f"{fn_label}_str_inf", b"inf", align=4)
    asm.add_rodata(f"{fn_label}_str_ninf", b"-inf", align=4)
    asm.add_rodata(f"{fn_label}_str_ovf", b"overflow", align=4)

    asm.label(fn_label)
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    # Extract raw IEEE-754 bits
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)  # exponent (0..2047)
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("ne", f"{fn_label}_finite")

    # Non-finite: check mantissa bits [51:0]
    asm.ubfx(11, 9, 0, 52)
    asm.cbz(11, f"{fn_label}_is_inf")
    asm.movz(0, 1)
    asm.adr(1, f"{fn_label}_str_nan")
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b(f"{fn_label}_ret")

    asm.label(f"{fn_label}_is_inf")
    asm.tbnz(9, 63, f"{fn_label}_is_ninf")
    asm.movz(0, 1)
    asm.adr(1, f"{fn_label}_str_inf")
    asm.movz(2, 3)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b(f"{fn_label}_ret")

    asm.label(f"{fn_label}_is_ninf")
    asm.movz(0, 1)
    asm.adr(1, f"{fn_label}_str_ninf")
    asm.movz(2, 4)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b(f"{fn_label}_ret")

    asm.label(f"{fn_label}_finite")
    # Sign flag in x9 (1 if negative, 0 otherwise), make d0 >= 0
    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", f"{fn_label}_nonneg")
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label(f"{fn_label}_nonneg")

    # Guard overflow: if !(d0 < 9e9), print "overflow"
    asm.ldr_d_lit(1, f"{fn_label}_limit")
    asm.fcmp_d(0, 1)
    asm.b_cond("mi", f"{fn_label}_in_range")
    asm.movz(0, 1)
    asm.adr(1, f"{fn_label}_str_ovf")
    asm.movz(2, 8)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b(f"{fn_label}_ret")

    asm.label(f"{fn_label}_in_range")
    asm.ldr_d_lit(1, f"{fn_label}_scale")
    asm.ldr_d_lit(2, f"{fn_label}_half")
    asm.fmadd_d(0, 0, 1, 2)
    asm.fcvtzs_x_d(10, 0)

    asm.mov_imm64(13, 1_000_000_000)
    asm.udiv(11, 10, 13)
    asm.msub(12, 11, 13, 10)

    asm.add_imm(14, SP, 63)
    asm.movz(15, 10)
    asm.movz(8, 9)
    asm.label(f"{fn_label}_frac")
    asm.udiv(6, 12, 15)
    asm.msub(7, 6, 15, 12)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(12, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", f"{fn_label}_frac")

    asm.movz(7, 46)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)

    asm.label(f"{fn_label}_int")
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, f"{fn_label}_int")

    asm.cbz(9, f"{fn_label}_no_minus")
    asm.movz(7, 45)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.label(f"{fn_label}_no_minus")

    asm.add_imm(2, SP, 63)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.label(f"{fn_label}_ret")
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ---------------------------------------------------------------------------
# Pure Raw ARM64 FP64 Natural Logarithm `_log_f64(d0) -> d0` (<= 2 ULP)
# ---------------------------------------------------------------------------
def emit_log_f64(asm: Arm64Asm) -> None:
    """Compute ln(d0) -> d0 in pure IEEE-754 FP64 (zero libm).

    Range reduction to m in [sqrt(2)/2, sqrt(2)), u = (m-1)/(m+1), 10-term Horner
    polynomial in w = u^2, Cody-Waite LN2_HI/LN2_LO reconstruction.
    Exits with code 15 if input <= 0, subnormal, Inf, or NaN.
    Leaf subroutine: preserves x19-x28, d8-d15; clobbers x9-x12, d0-d7.
    """
    asm.add_f64_const("_log_sqrt2", 1.4142135623730950488016887242097)
    asm.add_f64_const("_log_ln2_hi", 0.693147180369123816490)
    asm.add_f64_const("_log_ln2_lo", 1.90821492927058770002e-10)
    for k in (19, 17, 15, 13, 11, 9, 7, 5, 3):
        asm.add_f64_const(f"_log_c{k}", 1.0 / float(k))

    asm.label("_log_f64")
    asm.fmov_x_d(9, 0)
    # Reject negative (sign bit 63 set)
    asm.tbnz(9, 63, "_log_err")
    # Extract exponent [62:52]; reject 0 (zero/subnormal) and 0x7FF (Inf/NaN)
    asm.ubfx(10, 9, 52, 11)
    asm.cbz(10, "_log_err")
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("eq", "_log_err")

    # e = exp - 1023 (signed in x10)
    asm.sub_imm(10, 10, 1023)
    # mantissa in [1, 2): (bits & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000
    asm.ubfx(9, 9, 0, 52)
    asm.mov_imm64(12, 0x3FF0000000000000)
    asm.orr_reg(9, 9, 12)
    asm.fmov_d_x(1, 9)  # d1 = m in [1, 2)

    # Branchless range reduction: if m >= sqrt(2), m *= 0.5 and e += 1 (zero branch mispredicts!)
    asm.ldr_d_lit(2, "_log_sqrt2")
    asm.fmov_d_imm(3, 0x60)  # 0.5
    asm.fmul_d(3, 1, 3)  # d3 = 0.5 * m
    asm.fcmp_d(1, 2)
    asm.fcsel_d(1, 1, 3, "mi")  # m < sqrt(2) ? m : 0.5*m
    asm.cinc(10, 10, "pl")  # m >= sqrt(2) ? e + 1 : e

    # u = (m - 1) / (m + 1), w = u * u
    asm.fmov_d_imm(2, 0x70)  # 1.0
    asm.fsub_d(3, 1, 2)  # m - 1
    asm.fadd_d(4, 1, 2)  # m + 1
    asm.fdiv_d(1, 3, 4)  # d1 = u
    asm.fmul_d(2, 1, 1)  # d2 = w = u^2

    # Horner: p = 1/19; p = 1/k + w * p
    asm.ldr_d_lit(3, "_log_c19")
    for k in (17, 15, 13, 11, 9, 7, 5, 3):
        asm.ldr_d_lit(4, f"_log_c{k}")
        asm.fmadd_d(3, 2, 3, 4)

    # 2*u + (2*u)*w*p
    asm.fadd_d(1, 1, 1)  # d1 = 2*u
    asm.fmul_d(5, 1, 2)  # d5 = 2*u*w
    asm.fmadd_d(3, 5, 3, 1)  # d3 = ln(m)

    # Reconstruct: ef * LN2_HI + (ln(m) + ef * LN2_LO)
    asm.scvtf_d_x(4, 10)  # d4 = ef
    asm.ldr_d_lit(5, "_log_ln2_lo")
    asm.fmadd_d(3, 4, 5, 3)  # d3 = ln(m) + ef * LN2_LO
    asm.ldr_d_lit(6, "_log_ln2_hi")
    asm.fmadd_d(0, 4, 6, 3)  # d0 = ef * LN2_HI + d3
    asm.ret()

    asm.label("_log_err")
    emit_exit(asm, 15)


# ---------------------------------------------------------------------------
# 128-bit NEON Vector Kernels: _dot_neon and _axpy_neon
# ---------------------------------------------------------------------------
def emit_dot_neon(asm: Arm64Asm) -> None:
    """Compute dot(a, b, n) -> d0 using 4x unrolled 128-bit NEON FP64 FMLA.2D.

    Input:  x0 = a (FP64*), x1 = b (FP64*), x2 = n (uint64)
    Output: d0 = sum_{i=0}^{n-1} a[i] * b[i]
    Leaf: preserves x3-x28, d8-d15; clobbers x0-x2, v0-v7, v16-v19.
    """
    asm.label("_dot_neon")
    asm.movi_2d_zero(0)
    asm.movi_2d_zero(1)
    asm.movi_2d_zero(2)
    asm.movi_2d_zero(3)

    # 8 FP64 per iteration (single-branch 4x 128-bit NEON FMLA.2D with independent accumulators)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("lo", "_dot_tail2_fix")
    asm.label("_dot_loop8")
    asm.ldp_q(16, 17, 0, 32)
    asm.ldp_q(18, 19, 1, 32)
    asm.ldp_q_post(4, 5, 0, 64)
    asm.ldp_q_post(6, 7, 1, 64)
    asm.fmla_2d(0, 4, 6)
    asm.fmla_2d(1, 5, 7)
    asm.fmla_2d(2, 16, 18)
    asm.fmla_2d(3, 17, 19)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("hs", "_dot_loop8")
    asm.label("_dot_tail2_fix")
    asm.add_imm(2, 2, 8)

    # 2 FP64 per iteration
    asm.subs_imm(2, 2, 2)
    asm.b_cond("lo", "_dot_reduce_fix")
    asm.label("_dot_tail2")
    asm.ldr_q_post(4, 0, 16)
    asm.ldr_q_post(6, 1, 16)
    asm.fmla_2d(0, 4, 6)
    asm.subs_imm(2, 2, 2)
    asm.b_cond("hs", "_dot_tail2")
    asm.label("_dot_reduce_fix")
    asm.add_imm(2, 2, 2)

    # Horizontal reduction of 4 vector accumulators
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(2, 2, 3)
    asm.fadd_2d(0, 0, 2)
    asm.faddp_d(0, 0)

    # Scalar tail (0 or 1 element)
    asm.cbz(2, "_dot_done")
    asm.ldr_d(4, 0, 0)
    asm.ldr_d(6, 1, 0)
    asm.fmadd_d(0, 4, 6, 0)
    asm.label("_dot_done")
    asm.ret()


def emit_axpy_neon(asm: Arm64Asm) -> None:
    """Compute y[i] += alpha * x[i] for i=0..n-1 using 4x unrolled 128-bit NEON FMLA.2D.

    Input:  x0 = y (FP64*), x1 = x (FP64*), x2 = n (uint64), d0 = alpha
    Leaf: preserves x3-x28, d8-d15; clobbers x0-x2, v1-v7, v16-v20.
    """
    asm.label("_axpy_neon")
    asm.dup_2d_elem0(20, 0)

    asm.subs_imm(2, 2, 8)
    asm.b_cond("lo", "_axpy_tail2_fix")
    asm.label("_axpy_loop8")
    asm.ldp_q(1, 2, 0, 0)
    asm.ldp_q(5, 6, 1, 0)
    asm.ldp_q(3, 4, 0, 32)
    asm.ldp_q(16, 17, 1, 32)
    asm.fmla_2d(1, 5, 20)
    asm.fmla_2d(2, 6, 20)
    asm.fmla_2d(3, 16, 20)
    asm.fmla_2d(4, 17, 20)
    asm.stp_q(3, 4, 0, 32)
    asm.stp_q_post(1, 2, 0, 64)
    asm.add_imm(1, 1, 64)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("hs", "_axpy_loop8")
    asm.label("_axpy_tail2_fix")
    asm.add_imm(2, 2, 8)

    asm.subs_imm(2, 2, 2)
    asm.b_cond("lo", "_axpy_tail1_fix")
    asm.label("_axpy_tail2")
    asm.ldr_q(1, 0, 0)
    asm.ldr_q_post(5, 1, 16)
    asm.fmla_2d(1, 5, 20)
    asm.str_q_post(1, 0, 16)
    asm.subs_imm(2, 2, 2)
    asm.b_cond("hs", "_axpy_tail2")
    asm.label("_axpy_tail1_fix")
    asm.add_imm(2, 2, 2)

    asm.cbz(2, "_axpy_done")
    asm.ldr_d(1, 0, 0)
    asm.ldr_d(5, 1, 0)
    asm.fmadd_d(1, 5, 0, 1)
    asm.str_d(1, 0, 0)
    asm.label("_axpy_done")
    asm.ret()


def emit_copy_f64_neon(asm: Arm64Asm) -> None:
    """Copy n FP64 elements from src (x1) to dst (x0) using 128-bit NEON ldp_q/stp_q.

    Input: x0 = dst, x1 = src, x2 = n
    Leaf: preserves x3-x28, d8-d15; clobbers x0-x2, v0-v3.
    """
    asm.label("_copy_f64_neon")
    asm.subs_imm(2, 2, 8)
    asm.b_cond("lo", "_cpy_tail4_fix")
    asm.label("_cpy_loop8")
    asm.ldp_q_post(0, 1, 1, 32)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.stp_q_post(0, 1, 0, 32)
    asm.stp_q_post(2, 3, 0, 32)
    asm.subs_imm(2, 2, 8)
    asm.b_cond("hs", "_cpy_loop8")
    asm.label("_cpy_tail4_fix")
    asm.add_imm(2, 2, 8)
    asm.subs_imm(2, 2, 4)
    asm.b_cond("lo", "_cpy_tail1_fix")
    asm.ldp_q_post(0, 1, 1, 32)
    asm.stp_q_post(0, 1, 0, 32)
    asm.subs_imm(2, 2, 4)
    asm.label("_cpy_tail1_fix")
    asm.add_imm(2, 2, 4)
    asm.cbz(2, "_cpy_done")
    asm.label("_cpy_tail1")
    asm.ldr_d_post(0, 1, 8)
    asm.str_d_post(0, 0, 8)
    asm.subs_imm(2, 2, 1)
    asm.b_cond("ne", "_cpy_tail1")
    asm.label("_cpy_done")
    asm.ret()


# ---------------------------------------------------------------------------
# Linear Algebra Subroutines (All Pivots Strictly Guarded!)
# ---------------------------------------------------------------------------
def emit_chol_decomp(asm: Arm64Asm) -> None:
    """Lower-triangular Cholesky A = L * L^T (row-major n x n, stride n).

    Input:  x0 = A_in (n*n FP64), x1 = L_out (n*n FP64, may alias A_in), x2 = n
    Output: x0 = 0 on success, 1 on singular/non-PD/NaN pivot (s <= 1e-15).
    Preserves x19-x28, d8-d15.
    """
    asm.add_f64_const("_chol_eps", 1e-15)
    asm.label("_chol_decomp")
    # Registers: x0=A, x1=L, x2=n, x3=i, x4=j, x5=k, x6=A_row_i, x7=L_row_i, x8=L_row_j, x11=n*8
    asm.lsl_imm(11, 2, 3)  # row_bytes = n * 8
    asm.mov(6, 0)  # A_row_i
    asm.mov(7, 1)  # L_row_i
    asm.movz(3, 0)  # i = 0
    asm.label("_chol_i")
    asm.cmp(3, 2)
    asm.b_cond("hs", "_chol_ok")

    asm.mov(8, 1)  # L_row_j = L
    asm.movz(4, 0)  # j = 0
    asm.label("_chol_j")
    asm.cmp(4, 3)
    asm.b_cond("hi", "_chol_zero_upper")

    # s = A[i,j] - sum_{k=0}^{j-1} L[i,k] * L[j,k]
    asm.ldr_d_reg_lsl3(0, 6, 4)  # d0 = A[i,j]
    asm.cbz(4, "_chol_k_done")
    asm.movz(5, 0)  # k = 0
    asm.label("_chol_k")
    asm.ldr_d_reg_lsl3(1, 7, 5)  # L[i,k]
    asm.ldr_d_reg_lsl3(2, 8, 5)  # L[j,k]
    asm.fmsub_d(0, 1, 2, 0)  # d0 -= L[i,k] * L[j,k]
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 4)
    asm.b_cond("lo", "_chol_k")

    asm.label("_chol_k_done")
    asm.cmp(3, 4)
    asm.b_cond("eq", "_chol_diag")
    # Off-diagonal: L[i,j] = s / L[j,j]
    asm.ldr_d_reg_lsl3(1, 8, 4)  # L[j,j]
    asm.fdiv_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 7, 4)
    asm.add(8, 8, 11)
    asm.add_imm(4, 4, 1)
    asm.b("_chol_j")

    asm.label("_chol_diag")
    # Strictly ordered check: s > 1e-15 (false on NaN or <= eps!)
    asm.ldr_d_lit(1, "_chol_eps")
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_chol_diag_ok")
    asm.movz(0, 1)
    asm.ret()

    asm.label("_chol_diag_ok")
    asm.fsqrt_d(0, 0)
    asm.str_d_reg_lsl3(0, 7, 4)
    asm.add_imm(4, 4, 1)

    # Zero upper triangle j = i+1 .. n-1
    asm.label("_chol_zero_upper")
    asm.movi_2d_zero(3)
    asm.label("_chol_zu_loop")
    asm.cmp(4, 2)
    asm.b_cond("hs", "_chol_i_next")
    asm.str_d_reg_lsl3(3, 7, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_chol_zu_loop")

    asm.label("_chol_i_next")
    asm.add(6, 6, 11)
    asm.add(7, 7, 11)
    asm.add_imm(3, 3, 1)
    asm.b("_chol_i")

    asm.label("_chol_ok")
    asm.movz(0, 0)
    asm.ret()


def emit_chol_solve_vec(asm: Arm64Asm) -> None:
    """Solve (L * L^T) * x = b given lower Cholesky factor L (n x n row-major).

    Input:  x0 = L (n*n FP64), x1 = b (n FP64), x2 = x_out (n FP64, may alias b), x3 = n
    Leaf: preserves x19-x28, d8-d15.
    """
    asm.label("_chol_solve_vec")
    asm.lsl_imm(11, 3, 3)  # row_bytes = n * 8
    # Forward substitution: L * y = b (store y in x_out)
    asm.mov(6, 0)  # L_row_i = L
    asm.movz(4, 0)  # i = 0
    asm.label("_cs_fwd_i")
    asm.cmp(4, 3)
    asm.b_cond("hs", "_cs_bwd_start")
    asm.ldr_d_reg_lsl3(0, 1, 4)  # d0 = b[i]
    asm.cbz(4, "_cs_fwd_div")
    asm.movz(5, 0)  # k = 0
    asm.label("_cs_fwd_k")
    asm.ldr_d_reg_lsl3(1, 6, 5)  # L[i,k]
    asm.ldr_d_reg_lsl3(2, 2, 5)  # y[k]
    asm.fmsub_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 4)
    asm.b_cond("lo", "_cs_fwd_k")
    asm.label("_cs_fwd_div")
    asm.ldr_d_reg_lsl3(1, 6, 4)  # L[i,i]
    asm.fdiv_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 2, 4)
    asm.add(6, 6, 11)
    asm.add_imm(4, 4, 1)
    asm.b("_cs_fwd_i")

    # Backward substitution: L^T * x = y (x6 already points to L + n*n*8!)
    asm.label("_cs_bwd_start")
    asm.mov(4, 3)  # i = n
    asm.label("_cs_bwd_i")
    asm.cbz(4, "_cs_done")
    asm.sub_imm(4, 4, 1)
    asm.sub(6, 6, 11)  # L_row_i
    asm.ldr_d_reg_lsl3(0, 2, 4)  # d0 = y[i]
    asm.add_imm(5, 4, 1)  # k = i + 1
    asm.cmp(5, 3)
    asm.b_cond("hs", "_cs_bwd_div")
    asm.add(7, 6, 11)  # L_row_k = L_row_{i+1}
    asm.label("_cs_bwd_k")
    asm.ldr_d_reg_lsl3(1, 7, 4)  # L[k,i] = L^T[i,k]
    asm.ldr_d_reg_lsl3(2, 2, 5)  # x[k]
    asm.fmsub_d(0, 1, 2, 0)
    asm.add(7, 7, 11)
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 3)
    asm.b_cond("lo", "_cs_bwd_k")
    asm.label("_cs_bwd_div")
    asm.ldr_d_reg_lsl3(1, 6, 4)  # L[i,i]
    asm.fdiv_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 2, 4)
    asm.b("_cs_bwd_i")

    asm.label("_cs_done")
    asm.ret()


def emit_chol_inv_lower(asm: Arm64Asm) -> None:
    """Compute Linv = L^{-1} for lower-triangular L (n x n row-major).

    Input:  x0 = L (n*n FP64), x1 = Linv (n*n FP64, distinct), x2 = n
    Leaf: preserves x19-x28, d8-d15.
    """
    asm.add_f64_const("_cinv_one", 1.0)
    asm.label("_chol_inv_lower")
    # Zero Linv first
    asm.mul(9, 2, 2)
    asm.movi_2d_zero(3)
    asm.movz(10, 0)
    asm.label("_cinv_zero")
    asm.cmp(10, 9)
    asm.b_cond("hs", "_cinv_main")
    asm.str_d_reg_lsl3(3, 1, 10)
    asm.add_imm(10, 10, 1)
    asm.b("_cinv_zero")

    asm.label("_cinv_main")
    # For j = 0..n-1: solve L * col_j = e_j
    asm.movz(4, 0)  # j = 0
    asm.label("_cinv_j")
    asm.cmp(4, 2)
    asm.b_cond("hs", "_cinv_done")
    # Linv[j, j] = 1 / L[j, j]
    asm.mul(6, 4, 2)
    asm.add(7, 6, 4)
    asm.ldr_d_reg_lsl3(1, 0, 7)
    asm.ldr_d_lit(0, "_cinv_one")
    asm.fdiv_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 1, 7)

    # For i = j+1 .. n-1: Linv[i,j] = -(sum_{k=j}^{i-1} L[i,k] * Linv[k,j]) / L[i,i]
    asm.add_imm(3, 4, 1)  # i = j + 1
    asm.label("_cinv_i")
    asm.cmp(3, 2)
    asm.b_cond("hs", "_cinv_j_next")
    asm.movi_2d_zero(0)  # sum = 0
    asm.mul(6, 3, 2)  # i*n
    asm.mov(5, 4)  # k = j
    asm.label("_cinv_k")
    asm.cmp(5, 3)
    asm.b_cond("hs", "_cinv_i_store")
    asm.add(7, 6, 5)
    asm.ldr_d_reg_lsl3(1, 0, 7)  # L[i,k]
    asm.mul(8, 5, 2)
    asm.add(8, 8, 4)
    asm.ldr_d_reg_lsl3(2, 1, 8)  # Linv[k,j]
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.b("_cinv_k")
    asm.label("_cinv_i_store")
    asm.fneg_d(0, 0)
    asm.add(7, 6, 3)
    asm.ldr_d_reg_lsl3(1, 0, 7)  # L[i,i]
    asm.fdiv_d(0, 0, 1)
    asm.add(8, 6, 4)
    asm.str_d_reg_lsl3(0, 1, 8)
    asm.add_imm(3, 3, 1)
    asm.b("_cinv_i")

    asm.label("_cinv_j_next")
    asm.add_imm(4, 4, 1)
    asm.b("_cinv_j")

    asm.label("_cinv_done")
    asm.ret()


def emit_lu_inv_general(asm: Arm64Asm) -> None:
    """Invert general n x n matrix A (in-place modified) into Ainv via Gauss-Jordan partial pivoting.

    Input:  x0 = A (n*n FP64, clobbered), x1 = Ainv (n*n FP64), x2 = n
    Output: x0 = 0 on success, 1 if singular/NaN pivot (|piv| <= 1e-14).
    Preserves x19-x28, d8-d15.
    """
    asm.add_f64_const("_lu_one", 1.0)
    asm.add_f64_const("_lu_eps", 1e-14)

    asm.label("_lu_inv_general")
    # Initialize Ainv = I_n
    asm.movi_2d_zero(3)
    asm.ldr_d_lit(4, "_lu_one")
    asm.movz(3, 0)  # i
    asm.label("_lu_init_i")
    asm.cmp(3, 2)
    asm.b_cond("hs", "_lu_col_start")
    asm.mul(6, 3, 2)
    asm.movz(4, 0)  # j
    asm.label("_lu_init_j")
    asm.cmp(4, 2)
    asm.b_cond("hs", "_lu_init_i_next")
    asm.add(7, 6, 4)
    asm.cmp(3, 4)
    asm.b_cond("eq", "_lu_init_one")
    asm.str_d_reg_lsl3(3, 1, 7)
    asm.b("_lu_init_j_next")
    asm.label("_lu_init_one")
    asm.str_d_reg_lsl3(4, 1, 7)
    asm.label("_lu_init_j_next")
    asm.add_imm(4, 4, 1)
    asm.b("_lu_init_j")
    asm.label("_lu_init_i_next")
    asm.add_imm(3, 3, 1)
    asm.b("_lu_init_i")

    # Gauss-Jordan loop over column k = 0..n-1
    asm.label("_lu_col_start")
    asm.movz(5, 0)  # k = 0
    asm.label("_lu_k")
    asm.cmp(5, 2)
    asm.b_cond("hs", "_lu_ok")

    # Find pivot row p in [k..n-1] maximizing |A[p, k]| (ordered check!)
    asm.mov(8, 5)  # piv_row = k
    asm.mul(6, 5, 2)
    asm.add(7, 6, 5)
    asm.ldr_d_reg_lsl3(0, 0, 7)
    asm.fabs_d(0, 0)  # d0 = max_abs
    # Guard NaN right away
    asm.fcmp_d(0, 0)
    asm.b_cond("vs", "_lu_sing")

    asm.add_imm(3, 5, 1)  # r = k + 1
    asm.label("_lu_piv_loop")
    asm.cmp(3, 2)
    asm.b_cond("hs", "_lu_piv_done")
    asm.mul(6, 3, 2)
    asm.add(7, 6, 5)
    asm.ldr_d_reg_lsl3(1, 0, 7)
    asm.fabs_d(1, 1)
    asm.fcmp_d(1, 1)
    asm.b_cond("vs", "_lu_sing")
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_lu_piv_next")
    asm.fmov_d(0, 1)
    asm.mov(8, 3)
    asm.label("_lu_piv_next")
    asm.add_imm(3, 3, 1)
    asm.b("_lu_piv_loop")

    asm.label("_lu_piv_done")
    # Strict ordered check: max_abs > 1e-14
    asm.ldr_d_lit(1, "_lu_eps")
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_lu_piv_ok")
    asm.label("_lu_sing")
    asm.movz(0, 1)
    asm.ret()

    asm.label("_lu_piv_ok")
    # Swap rows k and piv_row (x8) in both A and Ainv if x8 != x5
    asm.cmp(8, 5)
    asm.b_cond("eq", "_lu_no_swap")
    asm.mul(6, 5, 2)  # row k
    asm.mul(9, 8, 2)  # row p
    asm.movz(4, 0)
    asm.label("_lu_swap_loop")
    asm.cmp(4, 2)
    asm.b_cond("hs", "_lu_no_swap")
    asm.add(7, 6, 4)
    asm.add(10, 9, 4)
    asm.ldr_d_reg_lsl3(1, 0, 7)
    asm.ldr_d_reg_lsl3(2, 0, 10)
    asm.str_d_reg_lsl3(2, 0, 7)
    asm.str_d_reg_lsl3(1, 0, 10)
    asm.ldr_d_reg_lsl3(1, 1, 7)
    asm.ldr_d_reg_lsl3(2, 1, 10)
    asm.str_d_reg_lsl3(2, 1, 7)
    asm.str_d_reg_lsl3(1, 1, 10)
    asm.add_imm(4, 4, 1)
    asm.b("_lu_swap_loop")

    asm.label("_lu_no_swap")
    # Normalize row k by inv_piv = 1.0 / A[k, k]
    asm.mul(6, 5, 2)
    asm.add(7, 6, 5)
    asm.ldr_d_reg_lsl3(1, 0, 7)
    asm.ldr_d_lit(2, "_lu_one")
    asm.fdiv_d(2, 2, 1)  # d2 = inv_piv
    asm.movz(4, 0)
    asm.label("_lu_norm_loop")
    asm.cmp(4, 2)
    asm.b_cond("hs", "_lu_elim_start")
    asm.add(7, 6, 4)
    asm.ldr_d_reg_lsl3(1, 0, 7)
    asm.fmul_d(1, 1, 2)
    asm.str_d_reg_lsl3(1, 0, 7)
    asm.ldr_d_reg_lsl3(1, 1, 7)
    asm.fmul_d(1, 1, 2)
    asm.str_d_reg_lsl3(1, 1, 7)
    asm.add_imm(4, 4, 1)
    asm.b("_lu_norm_loop")

    # Eliminate column k from all rows r != k
    asm.label("_lu_elim_start")
    asm.movz(3, 0)  # r = 0
    asm.label("_lu_elim_r")
    asm.cmp(3, 2)
    asm.b_cond("hs", "_lu_k_next")
    asm.cmp(3, 5)
    asm.b_cond("eq", "_lu_elim_r_next")
    asm.mul(9, 3, 2)
    asm.add(10, 9, 5)
    asm.ldr_d_reg_lsl3(2, 0, 10)  # factor = A[r, k]
    asm.movz(4, 0)
    asm.label("_lu_elim_c")
    asm.cmp(4, 2)
    asm.b_cond("hs", "_lu_elim_r_next")
    asm.add(7, 6, 4)  # k, c
    asm.add(10, 9, 4)  # r, c
    asm.ldr_d_reg_lsl3(0, 0, 10)
    asm.ldr_d_reg_lsl3(1, 0, 7)
    asm.fmsub_d(0, 2, 1, 0)
    asm.str_d_reg_lsl3(0, 0, 10)
    asm.ldr_d_reg_lsl3(0, 1, 10)
    asm.ldr_d_reg_lsl3(1, 1, 7)
    asm.fmsub_d(0, 2, 1, 0)
    asm.str_d_reg_lsl3(0, 1, 10)
    asm.add_imm(4, 4, 1)
    asm.b("_lu_elim_c")
    asm.label("_lu_elim_r_next")
    asm.add_imm(3, 3, 1)
    asm.b("_lu_elim_r")

    asm.label("_lu_k_next")
    asm.add_imm(5, 5, 1)
    asm.b("_lu_k")

    asm.label("_lu_ok")
    asm.movz(0, 0)
    asm.ret()


# ---------------------------------------------------------------------------
# Cyclic Symmetric Jacobi Eigensolver (NaN-Safe Ordered Convergence + Sort!)
# ---------------------------------------------------------------------------
def emit_jacobi_sym_eig(asm: Arm64Asm) -> None:
    """Cyclic Symmetric Jacobi eigendecomposition M = U * diag(eig) * U^T, sorted descending.

    Input:  x0 = M (K*K FP64, modified in-place), x1 = U (K*K FP64), x2 = eig (K FP64), x3 = K
    Output: x0 = 0 on success, 1 on NaN/non-convergence.
    Strict NaN-propagating `fmax_d` + ordered `b.mi` convergence check (NO fmaxnm, NO b.lt!).
    Preserves x19-x28, d8-d15.
    """
    asm.add_f64_const("_jac_one", 1.0)
    asm.add_f64_const("_jac_half", 0.5)
    asm.add_f64_const("_jac_tol", 1e-15)
    asm.add_f64_const("_jac_rot_eps", 1e-30)

    asm.label("_jacobi_sym_eig")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)

    asm.mov(19, 0)  # x19 = M
    asm.mov(20, 1)  # x20 = U
    asm.mov(21, 2)  # x21 = eig
    asm.mov(22, 3)  # x22 = K
    asm.lsl_imm(24, 22, 3)  # x24 = row_bytes = K * 8

    # Initialize U = I_K
    asm.movi_2d_zero(3)
    asm.fmov_d_imm(4, 0x70)  # 1.0
    asm.mov(6, 20)  # U_row
    asm.movz(4, 0)
    asm.label("_jac_init_i")
    asm.cmp(4, 22)
    asm.b_cond("hs", "_jac_sweeps")
    asm.movz(5, 0)
    asm.label("_jac_init_j")
    asm.cmp(5, 22)
    asm.b_cond("hs", "_jac_init_inext")
    asm.str_d_reg_lsl3(3, 6, 5)
    asm.add_imm(5, 5, 1)
    asm.b("_jac_init_j")
    asm.label("_jac_init_inext")
    asm.str_d_reg_lsl3(4, 6, 4)
    asm.add(6, 6, 24)
    asm.add_imm(4, 4, 1)
    asm.b("_jac_init_i")

    # Up to 64 cyclic sweeps
    asm.label("_jac_sweeps")
    asm.movz(23, 0)  # sweep = 0
    asm.label("_jac_sweep_loop")
    asm.cmp_imm(23, 64)
    asm.b_cond("hs", "_jac_fail")

    # Compute max_off = max_{p < q} |M[p, q]| using NaN-propagating fmax_d!
    asm.movi_2d_zero(0)  # d0 = max_off = 0.0
    asm.mov(6, 19)  # M_row_p
    asm.movz(4, 0)  # p
    asm.label("_jac_max_p")
    asm.cmp(4, 22)
    asm.b_cond("hs", "_jac_max_done")
    asm.add_imm(5, 4, 1)  # q = p + 1
    asm.label("_jac_max_q")
    asm.cmp(5, 22)
    asm.b_cond("hs", "_jac_max_pnext")
    asm.ldr_d_reg_lsl3(1, 6, 5)
    asm.fabs_d(1, 1)
    asm.fmax_d(0, 0, 1)  # NaN-propagating!
    asm.add_imm(5, 5, 1)
    asm.b("_jac_max_q")
    asm.label("_jac_max_pnext")
    asm.add(6, 6, 24)
    asm.add_imm(4, 4, 1)
    asm.b("_jac_max_p")

    asm.label("_jac_max_done")
    # Explicit NaN check -> fail
    asm.fcmp_d(0, 0)
    asm.b_cond("vs", "_jac_fail")
    # Strict ordered check: max_off < tol -> converged (`b.mi` is FALSE on NaN!)
    asm.ldr_d_lit(1, "_jac_tol")
    asm.fcmp_d(0, 1)
    asm.b_cond("mi", "_jac_converged")

    # Cyclic rotations over all pairs (p, q), 0 <= p < q < K
    asm.mov(6, 19)  # x6 = M_row_p pointer
    asm.movz(4, 0)  # p
    asm.label("_jac_rot_p")
    asm.cmp(4, 22)
    asm.b_cond("hs", "_jac_sweep_next")
    asm.add(7, 6, 24)  # x7 = M_row_q pointer (starts at p+1)
    asm.add_imm(5, 4, 1)  # q = p + 1
    asm.label("_jac_rot_q")
    asm.cmp(5, 22)
    asm.b_cond("hs", "_jac_rot_pnext")

    # Load M[p,q]
    asm.ldr_d_reg_lsl3(0, 6, 5)  # d0 = apq = M[p,q]
    asm.fabs_d(1, 0)
    asm.ldr_d_lit(2, "_jac_rot_eps")
    asm.fcmp_d(1, 2)
    asm.b_cond("mi", "_jac_rot_qnext")  # skip tiny |apq| < 1e-30 (ordered!)

    asm.ldr_d_reg_lsl3(1, 6, 4)  # d1 = app = M[p,p]
    asm.ldr_d_reg_lsl3(2, 7, 5)  # d2 = aqq = M[q,q]

    # tau = 0.5 * (aqq - app) / apq
    asm.fsub_d(3, 2, 1)
    asm.fmov_d_imm(4, 0x60)  # 0.5
    asm.fmul_d(3, 3, 4)
    asm.fdiv_d(3, 3, 0)  # d3 = tau

    # Branchless t = (tau >= 0 ? 1 : -1) / (|tau| + sqrt(1 + tau^2))
    asm.fmov_d_imm(4, 0x70)  # 1.0
    asm.fmadd_d(5, 3, 3, 4)  # 1 + tau^2
    asm.fsqrt_d(5, 5)
    asm.fabs_d(6, 3)
    asm.fadd_d(5, 5, 6)  # |tau| + sqrt(1 + tau^2)
    asm.fdiv_d(5, 4, 5)  # d5 = |t|
    asm.fneg_d(6, 5)  # d6 = -|t|
    asm.fcmp_d_zero(3)
    asm.fcsel_d(5, 5, 6, "ge")  # d5 = t (branchless!)

    # c = 1 / sqrt(1 + t^2), s = t * c
    asm.fmadd_d(6, 5, 5, 4)  # 1 + t^2
    asm.fsqrt_d(6, 6)
    asm.fdiv_d(6, 4, 6)  # d6 = c
    asm.fmul_d(7, 5, 6)  # d7 = s

    # Update diagonal: app' = app - t*apq, aqq' = aqq + t*apq, apq' = aqp' = 0
    asm.fmsub_d(1, 5, 0, 1)  # app - t*apq
    asm.fmadd_d(2, 5, 0, 2)  # aqq + t*apq
    asm.str_d_reg_lsl3(1, 6, 4)
    asm.str_d_reg_lsl3(2, 7, 5)
    asm.movi_2d_zero(16)
    asm.str_d_reg_lsl3(16, 6, 5)
    asm.str_d_reg_lsl3(16, 7, 4)

    # Update off-diagonal rows/cols r != p, q (pointer-stepped, zero mul!)
    asm.mov(13, 19)  # M_row_r
    asm.movz(12, 0)  # r = 0
    asm.label("_jac_upd_m")
    asm.cmp(12, 22)
    asm.b_cond("hs", "_jac_upd_u_start")
    asm.cmp(12, 4)
    asm.b_cond("eq", "_jac_upd_m_next")
    asm.cmp(12, 5)
    asm.b_cond("eq", "_jac_upd_m_next")

    asm.ldr_d_reg_lsl3(16, 13, 4)  # arp = M[r, p]
    asm.ldr_d_reg_lsl3(17, 13, 5)  # arq = M[r, q]
    asm.fmul_d(18, 6, 16)
    asm.fmsub_d(18, 7, 17, 18)  # new_rp = c*arp - s*arq
    asm.fmul_d(19, 7, 16)
    asm.fmadd_d(19, 6, 17, 19)  # new_rq = s*arp + c*arq
    asm.str_d_reg_lsl3(18, 13, 4)
    asm.str_d_reg_lsl3(19, 13, 5)
    asm.str_d_reg_lsl3(18, 6, 12)  # M[p, r]
    asm.str_d_reg_lsl3(19, 7, 12)  # M[q, r]

    asm.label("_jac_upd_m_next")
    asm.add(13, 13, 24)
    asm.add_imm(12, 12, 1)
    asm.b("_jac_upd_m")

    # Update eigenvector matrix U: cols p and q (pointer-stepped, zero mul!)
    asm.label("_jac_upd_u_start")
    asm.mov(13, 20)  # U_row_r
    asm.mov(12, 22)  # countdown K
    asm.label("_jac_upd_u")
    asm.ldr_d_reg_lsl3(16, 13, 4)  # U[r,p]
    asm.ldr_d_reg_lsl3(17, 13, 5)  # U[r,q]
    asm.fmul_d(18, 6, 16)
    asm.fmsub_d(18, 7, 17, 18)
    asm.fmul_d(19, 7, 16)
    asm.fmadd_d(19, 6, 17, 19)
    asm.str_d_reg_lsl3(18, 13, 4)
    asm.str_d_reg_lsl3(19, 13, 5)
    asm.add(13, 13, 24)
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_jac_upd_u")

    asm.label("_jac_rot_qnext")
    asm.add(7, 7, 24)
    asm.add_imm(5, 5, 1)
    asm.b("_jac_rot_q")
    asm.label("_jac_rot_pnext")
    asm.add(6, 6, 24)
    asm.add_imm(4, 4, 1)
    asm.b("_jac_rot_p")

    asm.label("_jac_sweep_next")
    asm.add_imm(23, 23, 1)
    asm.b("_jac_sweep_loop")

    # Converged: copy diagonal M[i,i] into eig[i], verify finite, then sort descending
    asm.label("_jac_converged")
    asm.movz(4, 0)
    asm.label("_jac_copy_eig")
    asm.cmp(4, 22)
    asm.b_cond("hs", "_jac_sort")
    asm.mul(6, 4, 22)
    asm.add(7, 6, 4)
    asm.ldr_d_reg_lsl3(0, 19, 7)
    asm.fcmp_d(0, 0)
    asm.b_cond("vs", "_jac_fail")
    asm.str_d_reg_lsl3(0, 21, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_jac_copy_eig")

    # Selection sort descending on eig[0..K-1] + swap columns of U
    asm.label("_jac_sort")
    asm.movz(4, 0)  # i
    asm.label("_jac_sort_i")
    asm.cmp(4, 22)
    asm.b_cond("hs", "_jac_ok")
    asm.mov(8, 4)  # best = i
    asm.ldr_d_reg_lsl3(0, 21, 4)  # best_val
    asm.add_imm(5, 4, 1)  # j = i + 1
    asm.label("_jac_sort_j")
    asm.cmp(5, 22)
    asm.b_cond("hs", "_jac_sort_swap")
    asm.ldr_d_reg_lsl3(1, 21, 5)
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_jac_sort_jnext")
    asm.fmov_d(0, 1)
    asm.mov(8, 5)
    asm.label("_jac_sort_jnext")
    asm.add_imm(5, 5, 1)
    asm.b("_jac_sort_j")

    asm.label("_jac_sort_swap")
    asm.cmp(8, 4)
    asm.b_cond("eq", "_jac_sort_inext")
    # Swap eig[i] and eig[best]
    asm.ldr_d_reg_lsl3(1, 21, 4)
    asm.str_d_reg_lsl3(0, 21, 4)
    asm.str_d_reg_lsl3(1, 21, 8)
    # Swap cols i and best of U
    asm.movz(12, 0)
    asm.label("_jac_swap_col")
    asm.cmp(12, 22)
    asm.b_cond("hs", "_jac_sort_inext")
    asm.mul(13, 12, 22)
    asm.add(14, 13, 4)
    asm.add(15, 13, 8)
    asm.ldr_d_reg_lsl3(1, 20, 14)
    asm.ldr_d_reg_lsl3(2, 20, 15)
    asm.str_d_reg_lsl3(2, 20, 14)
    asm.str_d_reg_lsl3(1, 20, 15)
    asm.add_imm(12, 12, 1)
    asm.b("_jac_swap_col")

    asm.label("_jac_sort_inext")
    asm.add_imm(4, 4, 1)
    asm.b("_jac_sort_i")

    asm.label("_jac_ok")
    asm.movz(0, 0)
    asm.b("_jac_epilog")
    asm.label("_jac_fail")
    asm.movz(0, 1)
    asm.label("_jac_epilog")
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ---------------------------------------------------------------------------
# Deterministic xoshiro256** + Marsaglia Polar Gaussian RNG (Zero sin/cos!)
# ---------------------------------------------------------------------------
def emit_rng_subroutines(asm: Arm64Asm) -> None:
    """Emit `_rng_seed(x0=state_ptr, x1=seed)` and `_fill_randn_buf(x0=state_ptr, x1=dst, x2=count)`."""
    asm.add_f64_const("_rng_scale52", 1.0 / float(1 << 52))
    asm.add_f64_const("_rng_neg2", -2.0)

    # _rng_seed: SplitMix64 x4 -> xoshiro256** state[0..3]
    asm.label("_rng_seed")
    asm.mov_imm64(9, 0x9E3779B97F4A7C15)
    asm.mov_imm64(10, 0xBF58476D1CE4E5B9)
    asm.mov_imm64(11, 0x94D049BB133111EB)
    asm.movz(2, 0)  # i = 0..3
    asm.label("_seed_loop")
    asm.add(1, 1, 9)  # seed += 0x9E37...
    asm.mov(3, 1)  # z = seed
    asm.lsr_imm(4, 3, 30)
    asm.eor_reg(3, 3, 4)
    asm.mul(3, 3, 10)
    asm.lsr_imm(4, 3, 27)
    asm.eor_reg(3, 3, 4)
    asm.mul(3, 3, 11)
    asm.lsr_imm(4, 3, 31)
    asm.eor_reg(3, 3, 4)
    asm.str_reg_lsl3(3, 0, 2)
    asm.add_imm(2, 2, 1)
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_seed_loop")
    asm.ret()

    # _fill_randn_buf(x0=state_ptr, x1=dst_ptr, x2=count): fill count N(0,1) FP64 via
    # overlapped 2x xoshiro256** + fccmp Marsaglia Polar with s0..s3 kept hot in x19..x22!
    asm.label("_fill_randn_buf")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.stp_d(8, 9, SP, 0)
    asm.stp_d(10, 11, SP, 16)

    asm.mov(23, 0)  # state_ptr
    asm.mov(24, 1)  # dst_ptr
    asm.mov(25, 2)  # rem count
    asm.ldp(19, 20, 23, 0)  # s0, s1
    asm.ldp(21, 22, 23, 16)  # s2, s3
    asm.ldr_d_lit(8, "_rng_scale52")  # 2^-52 (exact power-of-2: 2.0 * 2^-53)
    asm.fmov_d_imm(10, 0x70)  # 1.0
    asm.ldr_d_lit(11, "_rng_neg2")

    asm.cbz(25, "_frb_done")

    asm.label("_frb_retry")
    # Overlapped xoshiro_next #1 and #2 (identical sequential state transitions!)
    # Draw #1 output: r1 = rotl(s1 * 5, 7) * 9
    asm.add(1, 20, 20, shift_lsl=2)
    asm.ror_imm(1, 1, 64 - 7)
    asm.add(1, 1, 1, shift_lsl=3)
    # State step #1 -> (s0'=x6, s1'=x5, s2'=x3, s3'=x4)
    asm.eor_reg(3, 21, 19)  # s2 ^ s0
    asm.eor_reg(4, 22, 20)  # s3 ^ s1
    asm.eor_reg(5, 20, 3)  # s1' = s1 ^ (s2 ^ s0)
    asm.eor_reg(6, 19, 4)  # s0' = s0 ^ (s3 ^ s1)
    asm.eor_reg(3, 3, 20, shift_lsl=17)  # s2' = (s2 ^ s0) ^ (s1 << 17)
    asm.ror_imm(4, 4, 64 - 45)  # s3' = rotl(s3 ^ s1, 45)
    # Draw #2 output (starts immediately once s1' is ready!)
    asm.add(7, 5, 5, shift_lsl=2)
    asm.ror_imm(7, 7, 64 - 7)
    asm.add(7, 7, 7, shift_lsl=3)
    # Convert Draw #1 -> v1 = 1.0 - (r1 >> 11) * 2^-52 in d16
    asm.lsr_imm(1, 1, 11)
    asm.ucvtf_d_x(16, 1)
    asm.fmsub_d(16, 16, 8, 10)
    # State step #2 -> (x19..x22)
    asm.eor_reg(3, 3, 6)  # s2' ^ s0'
    asm.eor_reg(4, 4, 5)  # s3' ^ s1'
    asm.eor_reg(20, 5, 3)  # new s1
    asm.eor_reg(19, 6, 4)  # new s0
    asm.eor_reg(21, 3, 5, shift_lsl=17)  # new s2
    asm.ror_imm(22, 4, 64 - 45)  # new s3
    # Convert Draw #2 -> v2 = 1.0 - (r2 >> 11) * 2^-52 in d17
    asm.lsr_imm(7, 7, 11)
    asm.ucvtf_d_x(17, 7)
    asm.fmsub_d(17, 17, 8, 10)

    # s = v1^2 + v2^2; accept iff 0 < s < 1 via single fccmp + b.pl!
    asm.fmul_d(18, 16, 16)
    asm.fmadd_d(18, 17, 17, 18)
    asm.fcmp_d_zero(18)
    asm.fccmp_d(18, 10, 0, "gt")
    asm.b_cond("pl", "_frb_retry")

    asm.fmov_d(0, 18)
    asm.bl("_log_f64")  # d0 = ln(s), preserves d8-d11 and d16-d18!
    asm.fmul_d(0, 0, 11)  # -2 * ln(s)
    asm.fdiv_d(0, 0, 18)  # -2 * ln(s) / s
    asm.fsqrt_d(2, 0)  # m = sqrt(-2 ln(s) / s)
    asm.fmul_d(0, 16, 2)  # z1
    asm.fmul_d(1, 17, 2)  # z2
    asm.cmp_imm(25, 2)
    asm.b_cond("lo", "_frb_last1")
    asm.stp_d_post(0, 1, 24, 16)
    asm.subs_imm(25, 25, 2)
    asm.b_cond("ne", "_frb_retry")
    asm.b("_frb_done")

    asm.label("_frb_last1")
    asm.str_d_post(0, 24, 8)

    asm.label("_frb_done")
    asm.stp(19, 20, 23, 0)
    asm.stp(21, 22, 23, 16)
    asm.ldp_d(8, 9, SP, 0)
    asm.ldp_d(10, 11, SP, 16)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ---------------------------------------------------------------------------
# OLS Core for ADF / DF-GLS (128-bit NEON Normal Equations + Cholesky + AXPY)
# ---------------------------------------------------------------------------
def emit_ols_unit_root(asm: Arm64Asm) -> None:
    """Solve OLS y = X * beta + e, returning gamma_hat = beta[0], se_gamma, t_stat, rss.

    Input:
      x0 = X_cols_base (m columns, each stride x3 bytes, column 0 is lagged level y_{t-1})
      x1 = y_dep (length n = x2)
      x2 = n (effective sample size)
      x3 = col_stride_bytes (padded multiple of 32)
      x4 = m (number of regressors, 1 <= m <= 16)
      x5 = res_buf (length n FP64 scratch)
      x6 = small_buf (uses OFF_G22, OFF_L22, OFF_RHS, OFF_SOL)
    Output:
      x0 = 0 OK, 1 singular
      d0 = t_stat, d1 = gamma_hat (beta[0]), d2 = se_gamma, d3 = rss
    Preserves x19-x28, d8-d15.
    """
    asm.label("_ols_unit_root")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)

    asm.mov(19, 0)  # X_base
    asm.mov(20, 1)  # y_dep
    asm.mov(21, 2)  # n
    asm.mov(22, 3)  # col_stride
    asm.mov(23, 4)  # m
    asm.mov(24, 5)  # res_buf
    asm.mov(25, 6)  # small_buf

    # 1. Build symmetric G = X^T X (m x m at small_buf + OFF_G22) and rhs = X^T y (OFF_RHS)
    # _dot_neon preserves x3..x18! Hoist OFF_RHS(x12), col_i(x13), col_j(x14), row_i(x15), row_j(x16).
    _add_offset(asm, 12, 25, OFF_RHS)
    asm.mov(13, 19)  # col_i = X_base
    asm.movz(15, 0)  # i * m
    asm.movz(26, 0)  # i = 0..m-1
    asm.label("_ols_gi")
    asm.cmp(26, 23)
    asm.b_cond("hs", "_ols_chol")
    asm.mov(0, 13)
    asm.mov(1, 20)
    asm.mov(2, 21)
    asm.bl("_dot_neon")  # d0 = X_i . y
    asm.str_d_reg_lsl3(0, 12, 26)

    asm.mov(14, 13)  # col_j = col_i
    asm.mov(16, 15)  # j * m = i * m
    asm.mov(27, 26)  # j = i..m-1
    asm.label("_ols_gj")
    asm.cmp(27, 23)
    asm.b_cond("hs", "_ols_gi_next")
    asm.mov(0, 13)
    asm.mov(1, 14)
    asm.mov(2, 21)
    asm.bl("_dot_neon")
    asm.add(9, 15, 27)
    asm.str_d_reg_lsl3(0, 25, 9)  # OFF_G22 == 0
    asm.add(10, 16, 26)
    asm.str_d_reg_lsl3(0, 25, 10)
    asm.add(14, 14, 22)
    asm.add(16, 16, 23)
    asm.add_imm(27, 27, 1)
    asm.b("_ols_gj")
    asm.label("_ols_gi_next")
    asm.add(13, 13, 22)
    asm.add(15, 15, 23)
    asm.add_imm(26, 26, 1)
    asm.b("_ols_gi")

    # 2. Cholesky G = L * L^T
    asm.label("_ols_chol")
    asm.mov(0, 25)  # G22
    _add_offset(asm, 1, 25, OFF_L22)
    asm.mov(2, 23)
    asm.bl("_chol_decomp")
    asm.cbnz(0, "_ols_fail")

    # 3. Solve L L^T beta = rhs -> OFF_SOL
    _add_offset(asm, 0, 25, OFF_L22)
    _add_offset(asm, 1, 25, OFF_RHS)
    _add_offset(asm, 2, 25, OFF_SOL)
    asm.mov(3, 23)
    asm.bl("_chol_solve_vec")

    # 4. Compute residual res = y - sum_j beta[j] * X_j using NEON copy + axpy
    asm.mov(0, 24)
    asm.mov(1, 20)
    asm.mov(2, 21)
    asm.bl("_copy_f64_neon")

    asm.movz(26, 0)
    _add_offset(asm, 12, 25, OFF_SOL)
    asm.mov(13, 19)  # X_j
    asm.label("_ols_res_loop")
    asm.cmp(26, 23)
    asm.b_cond("hs", "_ols_rss")
    asm.ldr_d_reg_lsl3(0, 12, 26)
    asm.fneg_d(0, 0)  # -beta[j]
    asm.mov(0, 24)  # res
    asm.mov(1, 13)  # X_j
    asm.mov(2, 21)
    asm.bl("_axpy_neon")
    asm.add(13, 13, 22)
    asm.add_imm(26, 26, 1)
    asm.b("_ols_res_loop")

    # 5. rss = dot(res, res) -> save on stack
    asm.label("_ols_rss")
    asm.mov(0, 24)
    asm.mov(1, 24)
    asm.mov(2, 21)
    asm.bl("_dot_neon")  # d0 = rss
    asm.sub_imm(SP, SP, 16)
    asm.str_d(0, SP, 0)  # [SP] = rss
    _add_offset(asm, 9, 25, OFF_SOL)
    asm.ldr_d(1, 9, 0)  # gamma_hat = beta[0]
    asm.str_d(1, SP, 8)  # [SP+8] = gamma_hat

    # 6. Compute (X^T X)^{-1}[0, 0] by solving L L^T v = e_0 (put e_0 in OFF_RHS)
    _add_offset(asm, 9, 25, OFF_RHS)
    asm.movi_2d_zero(2)
    asm.movz(10, 0)
    asm.label("_ols_e0_loop")
    asm.cmp(10, 23)
    asm.b_cond("hs", "_ols_e0_set")
    asm.str_d_reg_lsl3(2, 9, 10)
    asm.add_imm(10, 10, 1)
    asm.b("_ols_e0_loop")
    asm.label("_ols_e0_set")
    asm.ldr_d_lit(2, "_jac_one")
    asm.str_d(2, 9, 0)  # e_0[0] = 1.0

    _add_offset(asm, 0, 25, OFF_L22)
    _add_offset(asm, 1, 25, OFF_RHS)
    _add_offset(asm, 2, 25, OFF_SOL)
    asm.mov(3, 23)
    asm.bl("_chol_solve_vec")

    # s2 = rss / (n - m), se = sqrt(s2 * inv00), t = gamma_hat / se
    asm.ldr_d(3, SP, 0)  # d3 = rss
    asm.ldr_d(1, SP, 8)  # d1 = gamma_hat
    asm.add_imm(SP, SP, 16)

    _add_offset(asm, 9, 25, OFF_SOL)
    asm.ldr_d(4, 9, 0)  # d4 = (X'X)^{-1}[0,0]
    asm.sub(10, 21, 23)  # df = n - m
    asm.cmp_imm(10, 1)
    asm.b_cond("lt", "_ols_fail")
    asm.scvtf_d_x(5, 10)  # d5 = df
    asm.fdiv_d(5, 3, 5)  # s2 = rss / df
    asm.fmul_d(2, 5, 4)  # var_gamma = s2 * inv00
    asm.ldr_d_lit(6, "_chol_eps")
    asm.fcmp_d(2, 6)
    asm.b_cond("gt", "_ols_se_ok")
    asm.b("_ols_fail")

    asm.label("_ols_se_ok")
    asm.fsqrt_d(2, 2)  # d2 = se_gamma
    asm.fdiv_d(0, 1, 2)  # d0 = t_stat
    asm.movz(0, 0)
    asm.b("_ols_epilog")

    asm.label("_ols_fail")
    asm.movz(0, 1)

    asm.label("_ols_epilog")
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ---------------------------------------------------------------------------
# Johansen (1991) Core + Optional Full VECM Estimation
# ---------------------------------------------------------------------------
def emit_johansen_core(asm: Arm64Asm) -> None:
    """Run exact Johansen (1991) reduced-rank regression + optional full VECM on Y (T x K).

    Context struct passed in x0 (16 x uint64 = 128 bytes):
      [0]  Y_ptr        (row-major T x K FP64)
      [8]  T
      [16] K            (2..8)
      [24] lags         (p >= 1; k_diff = p - 1)
      [32] det_mode     (0 = none, 1 = unrestricted constant)
      [40] full_vecm    (0 = eig/trace/maxeig only; 1 = full VECM output)
      [48] coint_rank   (1..K, used when full_vecm == 1)
      [56] col_stride   (bytes per column, multiple of 32)
      [64] Z0_ptr       (K cols)
      [72] Z1_ptr       (K cols)
      [80] Z2_ptr       (M2 cols)
      [88] R0_ptr       (K cols)
      [96] R1_ptr       (K cols)
      [104] D_ptr       (K cols, used when full_vecm == 1)
      [112] small_ptr   (80 KiB scratch)
      [120] out_ptr     (destination for full_vecm == 1 payload; else eig/tr/mx left in small_ptr)
    Output: x0 = 0 OK, non-zero error code (14 singular, 15 NaN/eig, 16 non-convergence).
    Preserves x19-x28, d8-d15.
    """
    asm.add_f64_const("_joh_one", 1.0)
    asm.add_f64_const("_joh_neg_tiny", -1e-12)
    asm.add_f64_const("_joh_one_minus_eps", 1.0 - 1e-15)
    asm.add_f64_const("_joh_two_pi_p1", 2.83787706640934548356)  # ln(2*pi) + 1
    asm.add_f64_const("_joh_neg_half", -0.5)

    asm.label("_johansen_core")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)
    asm.sub_imm(SP, SP, 16)
    asm.stp_d(8, 9, SP, 0)

    asm.mov(19, 0)  # x19 = ctx_ptr
    asm.ldr(20, 19, 16)  # x20 = K
    asm.ldr(21, 19, 8)  # x21 = T
    asm.ldr(22, 19, 24)  # x22 = lags (p)
    asm.sub(21, 21, 22)  # x21 = T_eff = T - p
    asm.ldr(23, 19, 56)  # x23 = col_stride
    asm.ldr(24, 19, 112)  # x24 = small_ptr
    # M2 = K * (p - 1) + (det_mode == 1 ? 1 : 0) -> x25
    asm.sub_imm(9, 22, 1)  # k_diff
    asm.mul(25, 20, 9)
    asm.ldr(10, 19, 32)  # det_mode
    asm.add(25, 25, 10)  # x25 = M2

    # 1. Populate column-major Z0[t, c] = Y[t+p, c] - Y[t+p-1, c] and Z1[t, c] = Y[t+p-1, c]
    # Pointer-stepped by row_bytes = K * 8 (zero inner-loop mul!)
    asm.ldr(26, 19, 0)  # Y_ptr
    asm.ldr(27, 19, 64)  # Z0_ptr
    asm.ldr(28, 19, 72)  # Z1_ptr
    asm.lsl_imm(12, 20, 3)  # x12 = row_bytes = K * 8
    asm.sub_imm(13, 22, 1)
    asm.mul(13, 13, 12)  # x13 = (p - 1) * K * 8
    asm.add(13, 26, 13)  # x13 = &Y[(p - 1) * K + 0]

    asm.movz(4, 0)  # c = 0..K-1
    asm.label("_j_build_c")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_j_build_z2")
    asm.mul(6, 4, 23)
    asm.add(7, 27, 6)  # Z0_col
    asm.add(8, 28, 6)  # Z1_col
    asm.add(9, 13, 4, shift_lsl=3)  # src_lag = &Y[(p-1)*K + c]
    asm.add(10, 9, 12)  # src_cur = &Y[p*K + c]
    asm.mov(5, 21)  # countdown T_eff
    asm.label("_j_build_t")
    asm.ldr_d(0, 10, 0)  # Y[t+p, c]
    asm.ldr_d(1, 9, 0)  # Y[t+p-1, c]
    asm.fsub_d(2, 0, 1)  # dY[t+p, c]
    asm.str_d_post(2, 7, 8)
    asm.str_d_post(1, 8, 8)
    asm.add(10, 10, 12)
    asm.add(9, 9, 12)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_j_build_t")
    asm.add_imm(4, 4, 1)
    asm.b("_j_build_c")

    # 2. Populate column-major Z2: lagged diffs j = 1..k_diff, then optional constant 1.0
    asm.label("_j_build_z2")
    asm.cbz(25, "_j_no_z2")
    asm.ldr(27, 19, 80)  # Z2_ptr
    asm.sub_imm(28, 22, 1)  # k_diff
    asm.movz(3, 0)  # z2_col_idx = 0
    asm.movz(4, 1)  # lag j = 1..k_diff
    asm.label("_j_z2_lag")
    asm.cmp(4, 28)
    asm.b_cond("hi", "_j_z2_const")
    # base_lag = &Y[(p - j - 1) * K + 0]
    asm.sub(13, 22, 4)
    asm.sub_imm(13, 13, 1)
    asm.mul(13, 13, 12)
    asm.add(13, 26, 13)
    asm.movz(6, 0)  # c = 0..K-1
    asm.label("_j_z2_c")
    asm.cmp(6, 20)
    asm.b_cond("hs", "_j_z2_lagnext")
    asm.mul(7, 3, 23)
    asm.add(8, 27, 7)  # dst col ptr
    asm.add(9, 13, 6, shift_lsl=3)  # src_lag
    asm.add(10, 9, 12)  # src_cur
    asm.mov(5, 21)  # countdown T_eff
    asm.label("_j_z2_t")
    asm.ldr_d(0, 10, 0)
    asm.ldr_d(1, 9, 0)
    asm.fsub_d(2, 0, 1)
    asm.str_d_post(2, 8, 8)
    asm.add(10, 10, 12)
    asm.add(9, 9, 12)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_j_z2_t")
    asm.add_imm(3, 3, 1)
    asm.add_imm(6, 6, 1)
    asm.b("_j_z2_c")
    asm.label("_j_z2_lagnext")
    asm.add_imm(4, 4, 1)
    asm.b("_j_z2_lag")

    asm.label("_j_z2_const")
    asm.ldr(10, 19, 32)  # det_mode
    asm.cbz(10, "_j_fw_proj")
    asm.mul(7, 3, 23)
    asm.add(8, 27, 7)
    asm.fmov_d_imm(0, 0x70)  # 1.0
    asm.dup_2d_elem0(0, 0)
    asm.mov(5, 21)
    asm.subs_imm(5, 5, 4)
    asm.b_cond("lo", "_j_z2_1tail_fix")
    asm.label("_j_z2_1vec")
    asm.stp_q_post(0, 0, 8, 32)
    asm.subs_imm(5, 5, 4)
    asm.b_cond("hs", "_j_z2_1vec")
    asm.label("_j_z2_1tail_fix")
    asm.add_imm(5, 5, 4)
    asm.cbz(5, "_j_fw_proj")
    asm.label("_j_z2_1loop")
    asm.str_d_post(0, 8, 8)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_j_z2_1loop")

    # 3. Frisch-Waugh projection of Z0 -> R0 and Z1 -> R1 onto Z2 (using NEON!)
    # Note: x22 (lags) is dead from here onward and reused as callee-saved scratch!
    asm.label("_j_fw_proj")
    # 3a. G22 = Z2^T Z2 (M2 x M2 at small_ptr + OFF_G22); _dot_neon preserves x3..x18!
    asm.mov(13, 27)  # Z2_i
    asm.movz(15, 0)  # i * M2
    asm.movz(26, 0)  # i
    asm.label("_j_g22_i")
    asm.cmp(26, 25)
    asm.b_cond("hs", "_j_g22_chol")
    asm.mov(14, 13)  # Z2_j = Z2_i
    asm.mov(16, 15)  # j * M2 = i * M2
    asm.mov(28, 26)  # j = i..M2-1
    asm.label("_j_g22_j")
    asm.cmp(28, 25)
    asm.b_cond("hs", "_j_g22_inext")
    asm.mov(0, 13)
    asm.mov(1, 14)
    asm.mov(2, 21)
    asm.bl("_dot_neon")
    asm.add(9, 15, 28)
    asm.str_d_reg_lsl3(0, 24, 9)
    asm.add(10, 16, 26)
    asm.str_d_reg_lsl3(0, 24, 10)
    asm.add(14, 14, 23)
    asm.add(16, 16, 25)
    asm.add_imm(28, 28, 1)
    asm.b("_j_g22_j")
    asm.label("_j_g22_inext")
    asm.add(13, 13, 23)
    asm.add(15, 15, 25)
    asm.add_imm(26, 26, 1)
    asm.b("_j_g22_i")

    # 3b. Cholesky G22 = L22 * L22^T
    asm.label("_j_g22_chol")
    asm.mov(0, 24)
    _add_offset(asm, 1, 24, OFF_L22)
    asm.mov(2, 25)
    asm.bl("_chol_decomp")
    asm.cbnz(0, "_j_err_sing")

    # 3c. Project each column c of Z0 -> R0 and Z1 -> R1 (hoisted pointers, zero inner mul!)
    asm.movz(26, 0)  # c = 0..K-1
    asm.label("_j_proj_c")
    asm.cmp(26, 20)
    asm.b_cond("hs", "_j_moments")

    for tag, z_off, r_off in (("z0", 64, 88), ("z1", 72, 96)):
        # Copy Z_col -> R_col; keep Z_col in x13 (preserved by _dot_neon) & R_col in x22 (callee-saved)
        asm.ldr(9, 19, z_off)
        asm.ldr(10, 19, r_off)
        asm.mul(11, 26, 23)
        asm.add(22, 10, 11)  # x22 = R_col
        asm.add(13, 9, 11)  # x13 = Z_col
        asm.mov(0, 22)
        asm.mov(1, 13)
        asm.mov(2, 21)
        asm.bl("_copy_f64_neon")

        # rhs[j] = dot(Z2_j, Z_col)
        _add_offset(asm, 12, 24, OFF_RHS)
        asm.mov(14, 27)  # Z2_j
        asm.movz(28, 0)
        asm.label(f"_j_p_{tag}_rhs")
        asm.cmp(28, 25)
        asm.b_cond("hs", f"_j_p_{tag}_solve")
        asm.mov(0, 14)
        asm.mov(1, 13)
        asm.mov(2, 21)
        asm.bl("_dot_neon")
        asm.str_d_reg_lsl3(0, 12, 28)
        asm.add(14, 14, 23)
        asm.add_imm(28, 28, 1)
        asm.b(f"_j_p_{tag}_rhs")

        asm.label(f"_j_p_{tag}_solve")
        _add_offset(asm, 0, 24, OFF_L22)
        _add_offset(asm, 1, 24, OFF_RHS)
        _add_offset(asm, 2, 24, OFF_SOL)
        asm.mov(3, 25)
        asm.bl("_chol_solve_vec")

        # R_col -= sum_j sol[j] * Z2_j (_axpy_neon preserves x3..x18!)
        _add_offset(asm, 12, 24, OFF_SOL)
        asm.mov(14, 27)  # Z2_j
        asm.movz(28, 0)
        asm.label(f"_j_p_{tag}_sub")
        asm.cmp(28, 25)
        asm.b_cond("hs", f"_j_p_{tag}_done")
        asm.ldr_d_reg_lsl3(0, 12, 28)
        asm.fneg_d(0, 0)
        asm.mov(0, 22)
        asm.mov(1, 14)
        asm.mov(2, 21)
        asm.bl("_axpy_neon")
        asm.add(14, 14, 23)
        asm.add_imm(28, 28, 1)
        asm.b(f"_j_p_{tag}_sub")
        asm.label(f"_j_p_{tag}_done")

    asm.add_imm(26, 26, 1)
    asm.b("_j_proj_c")

    # Fast path if M2 == 0: copy Z0 -> R0 and Z1 -> R1
    asm.label("_j_no_z2")
    asm.movz(26, 0)
    asm.label("_j_noz2_c")
    asm.cmp(26, 20)
    asm.b_cond("hs", "_j_moments")
    asm.mul(11, 26, 23)
    asm.ldr(9, 19, 64)
    asm.ldr(10, 19, 88)
    asm.add(0, 10, 11)
    asm.add(1, 9, 11)
    asm.mov(2, 21)
    asm.bl("_copy_f64_neon")
    asm.ldr(9, 19, 72)
    asm.ldr(10, 19, 96)
    asm.add(0, 10, 11)
    asm.add(1, 9, 11)
    asm.mov(2, 21)
    asm.bl("_copy_f64_neon")
    asm.add_imm(26, 26, 1)
    asm.b("_j_noz2_c")

    # 4. Moment matrices S00 = R0'R0/T_eff, S01 = R0'R1/T_eff, S11 = R1'R1/T_eff (NEON dot!)
    # Zero stack spills: inv_Teff in d8, j in x22, hoisted R0_i/R1_i/R0_j/R1_j pointers!
    asm.label("_j_moments")
    asm.ldr(27, 19, 88)  # R0_ptr
    asm.ldr(28, 19, 96)  # R1_ptr
    asm.scvtf_d_x(8, 21)
    asm.fmov_d_imm(1, 0x70)  # 1.0
    asm.fdiv_d(8, 1, 8)  # d8 = inv_Teff (callee-saved, preserved by _dot_neon!)

    asm.mov(14, 27)  # x14 = R0_i
    asm.mov(15, 28)  # x15 = R1_i
    asm.movz(3, 0)  # x3 = i * K
    asm.movz(26, 0)  # i = 0..K-1
    asm.label("_j_mom_i")
    asm.cmp(26, 20)
    asm.b_cond("hs", "_j_whiten")

    # S01[i, j] for ALL j = 0..K-1 (x22 = j, x16 = R1_j, x12 = OFF_S01)
    _add_offset(asm, 12, 24, OFF_S01)
    asm.mov(16, 28)  # R1_j = R1_ptr
    asm.movz(22, 0)
    asm.label("_j_s01_j")
    asm.cmp(22, 20)
    asm.b_cond("hs", "_j_s00_start")
    asm.mov(0, 14)  # R0_i
    asm.mov(1, 16)  # R1_j
    asm.mov(2, 21)
    asm.bl("_dot_neon")
    asm.fmul_d(0, 0, 8)
    asm.add(9, 3, 22)
    asm.str_d_reg_lsl3(0, 12, 9)
    asm.add(16, 16, 23)
    asm.add_imm(22, 22, 1)
    asm.b("_j_s01_j")

    # Symmetric S00 and S11 for j = i..K-1 (x12=OFF_S00, x13=OFF_S11, x16=R0_j, x17=R1_j, x4=j*K)
    asm.label("_j_s00_start")
    _add_offset(asm, 12, 24, OFF_S00)
    _add_offset(asm, 13, 24, OFF_S11)
    asm.mov(16, 14)  # R0_j = R0_i
    asm.mov(17, 15)  # R1_j = R1_i
    asm.mov(4, 3)  # j * K = i * K
    asm.mov(22, 26)  # j = i
    asm.label("_j_sym_j")
    asm.cmp(22, 20)
    asm.b_cond("hs", "_j_mom_inext")
    # S00[i,j]
    asm.mov(0, 14)
    asm.mov(1, 16)
    asm.mov(2, 21)
    asm.bl("_dot_neon")
    asm.fmul_d(0, 0, 8)
    asm.add(9, 3, 22)
    asm.add(11, 4, 26)
    asm.str_d_reg_lsl3(0, 12, 9)
    asm.str_d_reg_lsl3(0, 12, 11)
    # S11[i,j]
    asm.mov(0, 15)
    asm.mov(1, 17)
    asm.mov(2, 21)
    asm.bl("_dot_neon")
    asm.fmul_d(0, 0, 8)
    asm.add(9, 3, 22)
    asm.add(11, 4, 26)
    asm.str_d_reg_lsl3(0, 13, 9)
    asm.str_d_reg_lsl3(0, 13, 11)

    asm.add(16, 16, 23)
    asm.add(17, 17, 23)
    asm.add(4, 4, 20)
    asm.add_imm(22, 22, 1)
    asm.b("_j_sym_j")

    asm.label("_j_mom_inext")
    asm.add(14, 14, 23)
    asm.add(15, 15, 23)
    asm.add(3, 3, 20)
    asm.add_imm(26, 26, 1)
    asm.b("_j_mom_i")

    # 5. Cholesky whitening: L0 = chol(S00), L1 = chol(S11), L0i = L0^{-1}, L1i = L1^{-1}
    asm.label("_j_whiten")

    _add_offset(asm, 0, 24, OFF_S00)
    _add_offset(asm, 1, 24, OFF_L0)
    asm.mov(2, 20)
    asm.bl("_chol_decomp")
    asm.cbnz(0, "_j_err_sing")

    _add_offset(asm, 0, 24, OFF_S11)
    _add_offset(asm, 1, 24, OFF_L1)
    asm.mov(2, 20)
    asm.bl("_chol_decomp")
    asm.cbnz(0, "_j_err_sing")

    _add_offset(asm, 0, 24, OFF_L0)
    _add_offset(asm, 1, 24, OFF_L0I)
    asm.mov(2, 20)
    asm.bl("_chol_inv_lower")

    _add_offset(asm, 0, 24, OFF_L1)
    _add_offset(asm, 1, 24, OFF_L1I)
    asm.mov(2, 20)
    asm.bl("_chol_inv_lower")

    # TMP1 = L0i * S01 (K x K; pointer-stepped by row_bytes = K * 8, zero inner mul!)
    asm.lsl_imm(13, 20, 3)  # x13 = row_bytes = K * 8
    _add_offset(asm, 10, 24, OFF_L0I)
    _add_offset(asm, 11, 24, OFF_S01)
    _add_offset(asm, 12, 24, OFF_TMP1)
    asm.mov(6, 10)  # L0i_row_i
    asm.mov(7, 12)  # TMP1_row_i
    asm.movz(3, 0)  # i
    asm.label("_j_t1_i")
    asm.cmp(3, 20)
    asm.b_cond("hs", "_j_wmat")
    asm.movz(4, 0)  # j
    asm.label("_j_t1_j")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_j_t1_inext")
    asm.movi_2d_zero(0)
    asm.mov(8, 11)  # S01_row_k
    asm.movz(5, 0)  # k
    asm.label("_j_t1_k")
    asm.ldr_d_reg_lsl3(1, 6, 5)  # L0i[i, k]
    asm.ldr_d_reg_lsl3(2, 8, 4)  # S01[k, j]
    asm.fmadd_d(0, 1, 2, 0)
    asm.add(8, 8, 13)
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 20)
    asm.b_cond("lo", "_j_t1_k")
    asm.str_d_reg_lsl3(0, 7, 4)
    asm.add_imm(4, 4, 1)
    asm.b("_j_t1_j")
    asm.label("_j_t1_inext")
    asm.add(6, 6, 13)
    asm.add(7, 7, 13)
    asm.add_imm(3, 3, 1)
    asm.b("_j_t1_i")

    # W = TMP1 * (L1i)^T => W[i, j] = sum_k TMP1[i, k] * L1i[j, k]
    asm.label("_j_wmat")
    _add_offset(asm, 10, 24, OFF_TMP1)
    _add_offset(asm, 11, 24, OFF_L1I)
    _add_offset(asm, 12, 24, OFF_WMAT)
    asm.mov(6, 10)  # TMP1_row_i
    asm.mov(7, 12)  # W_row_i
    asm.movz(3, 0)
    asm.label("_j_wm_i")
    asm.cmp(3, 20)
    asm.b_cond("hs", "_j_mmat")
    asm.mov(8, 11)  # L1i_row_j
    asm.movz(4, 0)
    asm.label("_j_wm_j")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_j_wm_inext")
    asm.movi_2d_zero(0)
    asm.movz(5, 0)
    asm.label("_j_wm_k")
    asm.ldr_d_reg_lsl3(1, 6, 5)
    asm.ldr_d_reg_lsl3(2, 8, 5)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.cmp(5, 20)
    asm.b_cond("lo", "_j_wm_k")
    asm.str_d_reg_lsl3(0, 7, 4)
    asm.add(8, 8, 13)
    asm.add_imm(4, 4, 1)
    asm.b("_j_wm_j")
    asm.label("_j_wm_inext")
    asm.add(6, 6, 13)
    asm.add(7, 7, 13)
    asm.add_imm(3, 3, 1)
    asm.b("_j_wm_i")

    # M = W^T * W => M[i, j] = sum_k W[k, i] * W[k, j] (exact symmetric PSD!)
    asm.label("_j_mmat")
    _add_offset(asm, 10, 24, OFF_WMAT)
    _add_offset(asm, 12, 24, OFF_MMAT)
    asm.mov(6, 12)  # M_row_i
    asm.movz(3, 0)
    asm.label("_j_mm_i")
    asm.cmp(3, 20)
    asm.b_cond("hs", "_j_eig_call")
    asm.mov(7, 6)  # M_row_j
    asm.mov(4, 3)  # j = i..K-1
    asm.label("_j_mm_j")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_j_mm_inext")
    asm.movi_2d_zero(0)
    asm.mov(8, 10)  # W_row_k
    asm.mov(5, 20)  # countdown K
    asm.label("_j_mm_k")
    asm.ldr_d_reg_lsl3(1, 8, 3)
    asm.ldr_d_reg_lsl3(2, 8, 4)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add(8, 8, 13)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_j_mm_k")
    asm.str_d_reg_lsl3(0, 6, 4)
    asm.str_d_reg_lsl3(0, 7, 3)
    asm.add(7, 7, 13)
    asm.add_imm(4, 4, 1)
    asm.b("_j_mm_j")
    asm.label("_j_mm_inext")
    asm.add(6, 6, 13)
    asm.add_imm(3, 3, 1)
    asm.b("_j_mm_i")

    # 6. Cyclic Symmetric Jacobi eigensolver -> eig[K], U[K*K]
    asm.label("_j_eig_call")
    _add_offset(asm, 0, 24, OFF_MMAT)
    _add_offset(asm, 1, 24, OFF_UMAT)
    _add_offset(asm, 2, 24, OFF_EIG)
    asm.mov(3, 20)
    asm.bl("_jacobi_sym_eig")
    asm.cbnz(0, "_j_err_conv")

    # 7. Guard eigenvalues & compute Max-Eig and Trace stats
    # _log_f64 preserves x3 and d8-d15 -> zero stack push/pop and hoist -T_eff in d8!
    _add_offset(asm, 26, 24, OFF_EIG)
    _add_offset(asm, 27, 24, OFF_MX)
    _add_offset(asm, 28, 24, OFF_TR)
    asm.scvtf_d_x(8, 21)
    asm.fneg_d(8, 8)  # d8 = -T_eff

    asm.movz(3, 0)
    asm.label("_j_stat_loop")
    asm.cmp(3, 20)
    asm.b_cond("hs", "_j_trace_cum")
    asm.ldr_d_reg_lsl3(0, 26, 3)
    asm.ldr_d_lit(1, "_joh_neg_tiny")
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_j_eig_ge_neg")
    asm.b("_j_err_nan")
    asm.label("_j_eig_ge_neg")
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_j_eig_nonneg")
    asm.movi_2d_zero(0)
    asm.str_d_reg_lsl3(0, 26, 3)
    asm.label("_j_eig_nonneg")
    asm.ldr_d_lit(1, "_joh_one_minus_eps")
    asm.fcmp_d(0, 1)
    asm.b_cond("mi", "_j_eig_lt1")
    asm.b("_j_err_sing")
    asm.label("_j_eig_lt1")
    # maxeig[i] = -T_eff * ln(1 - eig[i])
    asm.fmov_d_imm(1, 0x70)  # 1.0
    asm.fsub_d(0, 1, 0)  # 1 - lambda_i
    asm.bl("_log_f64")
    asm.fmul_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 27, 3)
    asm.add_imm(3, 3, 1)
    asm.b("_j_stat_loop")

    # Trace[r] = sum_{i=r}^{K-1} maxeig[i] (reverse cumulative sum!)
    asm.label("_j_trace_cum")
    asm.movi_2d_zero(0)
    asm.mov(3, 20)
    asm.label("_j_tr_loop")
    asm.cbz(3, "_j_check_full")
    asm.sub_imm(3, 3, 1)
    asm.ldr_d_reg_lsl3(1, 27, 3)
    asm.fadd_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 28, 3)
    asm.b("_j_tr_loop")

    # If full_vecm == 0, we are done!
    asm.label("_j_check_full")
    asm.ldr(9, 19, 40)
    asm.cbz(9, "_j_ok")

    # ---------------- FULL VECM ESTIMATION (Mode 1) ----------------
    # 8. Vhat = (L1i)^T * U  =>  Vhat[i, j] = sum_k L1i[k, i] * U[k, j]
    _add_offset(asm, 10, 24, OFF_L1I)
    _add_offset(asm, 11, 24, OFF_UMAT)
    _add_offset(asm, 12, 24, OFF_VHAT)
    asm.movz(3, 0)
    asm.label("_j_vh_i")
    asm.cmp(3, 20)
    asm.b_cond("hs", "_j_beta_norm")
    asm.movz(4, 0)
    asm.label("_j_vh_j")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_j_vh_inext")
    asm.movi_2d_zero(0)
    asm.movz(5, 0)
    asm.label("_j_vh_k")
    asm.cmp(5, 20)
    asm.b_cond("hs", "_j_vh_store")
    asm.mul(6, 5, 20)
    asm.add(7, 6, 3)
    asm.add(8, 6, 4)
    asm.ldr_d_reg_lsl3(1, 10, 7)
    asm.ldr_d_reg_lsl3(2, 11, 8)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.b("_j_vh_k")
    asm.label("_j_vh_store")
    asm.mul(6, 3, 20)
    asm.add(6, 6, 4)
    asm.str_d_reg_lsl3(0, 12, 6)
    asm.add_imm(4, 4, 1)
    asm.b("_j_vh_j")
    asm.label("_j_vh_inext")
    asm.add_imm(3, 3, 1)
    asm.b("_j_vh_i")

    # 9. Phillips triangular normalization: beta (K x r) = Vhat[:, 0:r] * (Vhat[0:r, 0:r])^{-1}
    asm.label("_j_beta_norm")
    asm.ldr(26, 19, 48)  # x26 = r (coint_rank)
    _add_offset(asm, 10, 24, OFF_VHAT)
    _add_offset(asm, 11, 24, OFF_VTOP)
    asm.movz(3, 0)
    asm.label("_j_vt_i")
    asm.cmp(3, 26)
    asm.b_cond("hs", "_j_vt_inv")
    asm.movz(4, 0)
    asm.label("_j_vt_j")
    asm.cmp(4, 26)
    asm.b_cond("hs", "_j_vt_inext")
    asm.mul(6, 3, 20)
    asm.add(6, 6, 4)
    asm.ldr_d_reg_lsl3(0, 10, 6)
    asm.mul(7, 3, 26)
    asm.add(7, 7, 4)
    asm.str_d_reg_lsl3(0, 11, 7)
    asm.add_imm(4, 4, 1)
    asm.b("_j_vt_j")
    asm.label("_j_vt_inext")
    asm.add_imm(3, 3, 1)
    asm.b("_j_vt_i")

    asm.label("_j_vt_inv")
    _add_offset(asm, 0, 24, OFF_VTOP)
    _add_offset(asm, 1, 24, OFF_VINV)
    asm.mov(2, 26)
    asm.bl("_lu_inv_general")
    asm.cbnz(0, "_j_err_sing")

    # beta[i, j] = sum_{k=0}^{r-1} Vhat[i, k] * Vinv[k, j]  (K x r row-major)
    _add_offset(asm, 10, 24, OFF_VHAT)
    _add_offset(asm, 11, 24, OFF_VINV)
    _add_offset(asm, 12, 24, OFF_BETA)
    asm.movz(3, 0)
    asm.label("_j_b_i")
    asm.cmp(3, 20)
    asm.b_cond("hs", "_j_alpha_calc")
    asm.movz(4, 0)
    asm.label("_j_b_j")
    asm.cmp(4, 26)
    asm.b_cond("hs", "_j_b_inext")
    asm.movi_2d_zero(0)
    asm.movz(5, 0)
    asm.label("_j_b_k")
    asm.cmp(5, 26)
    asm.b_cond("hs", "_j_b_store")
    asm.mul(6, 3, 20)
    asm.add(6, 6, 5)
    asm.ldr_d_reg_lsl3(1, 10, 6)
    asm.mul(7, 5, 26)
    asm.add(7, 7, 4)
    asm.ldr_d_reg_lsl3(2, 11, 7)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.b("_j_b_k")
    asm.label("_j_b_store")
    asm.mul(6, 3, 26)
    asm.add(6, 6, 4)
    asm.str_d_reg_lsl3(0, 12, 6)
    asm.add_imm(4, 4, 1)
    asm.b("_j_b_j")
    asm.label("_j_b_inext")
    asm.add_imm(3, 3, 1)
    asm.b("_j_b_i")

    # 10. alpha (K x r) = (S01 * beta) * (beta^T * S11 * beta)^{-1}
    # 10a. TMP1 (K x r) = S11 * beta
    asm.label("_j_alpha_calc")
    _add_offset(asm, 10, 24, OFF_S11)
    _add_offset(asm, 11, 24, OFF_BETA)
    _add_offset(asm, 12, 24, OFF_TMP1)
    asm.movz(3, 0)
    asm.label("_j_sb_i")
    asm.cmp(3, 20)
    asm.b_cond("hs", "_j_gbet")
    asm.movz(4, 0)
    asm.label("_j_sb_j")
    asm.cmp(4, 26)
    asm.b_cond("hs", "_j_sb_inext")
    asm.movi_2d_zero(0)
    asm.movz(5, 0)
    asm.label("_j_sb_k")
    asm.cmp(5, 20)
    asm.b_cond("hs", "_j_sb_store")
    asm.mul(6, 3, 20)
    asm.add(6, 6, 5)
    asm.ldr_d_reg_lsl3(1, 10, 6)
    asm.mul(7, 5, 26)
    asm.add(7, 7, 4)
    asm.ldr_d_reg_lsl3(2, 11, 7)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.b("_j_sb_k")
    asm.label("_j_sb_store")
    asm.mul(6, 3, 26)
    asm.add(6, 6, 4)
    asm.str_d_reg_lsl3(0, 12, 6)
    asm.add_imm(4, 4, 1)
    asm.b("_j_sb_j")
    asm.label("_j_sb_inext")
    asm.add_imm(3, 3, 1)
    asm.b("_j_sb_i")

    # 10b. Gbet (r x r) = beta^T * TMP1
    asm.label("_j_gbet")
    _add_offset(asm, 10, 24, OFF_BETA)
    _add_offset(asm, 11, 24, OFF_TMP1)
    _add_offset(asm, 12, 24, OFF_GBET)
    asm.movz(3, 0)
    asm.label("_j_gb_i")
    asm.cmp(3, 26)
    asm.b_cond("hs", "_j_gbet_inv")
    asm.movz(4, 0)
    asm.label("_j_gb_j")
    asm.cmp(4, 26)
    asm.b_cond("hs", "_j_gb_inext")
    asm.movi_2d_zero(0)
    asm.movz(5, 0)
    asm.label("_j_gb_k")
    asm.cmp(5, 20)
    asm.b_cond("hs", "_j_gb_store")
    asm.mul(6, 5, 26)
    asm.add(7, 6, 3)
    asm.add(8, 6, 4)
    asm.ldr_d_reg_lsl3(1, 10, 7)
    asm.ldr_d_reg_lsl3(2, 11, 8)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.b("_j_gb_k")
    asm.label("_j_gb_store")
    asm.mul(6, 3, 26)
    asm.add(6, 6, 4)
    asm.str_d_reg_lsl3(0, 12, 6)
    asm.add_imm(4, 4, 1)
    asm.b("_j_gb_j")
    asm.label("_j_gb_inext")
    asm.add_imm(3, 3, 1)
    asm.b("_j_gb_i")

    # Invert Gbet -> OFF_VINV (r x r)
    asm.label("_j_gbet_inv")
    _add_offset(asm, 0, 24, OFF_GBET)
    _add_offset(asm, 1, 24, OFF_VINV)
    asm.mov(2, 26)
    asm.bl("_lu_inv_general")
    asm.cbnz(0, "_j_err_sing")

    # 10c. TMP1 (K x r) = S01 * beta
    _add_offset(asm, 10, 24, OFF_S01)
    _add_offset(asm, 11, 24, OFF_BETA)
    _add_offset(asm, 12, 24, OFF_TMP1)
    asm.movz(3, 0)
    asm.label("_j_s01b_i")
    asm.cmp(3, 20)
    asm.b_cond("hs", "_j_alph_mul")
    asm.movz(4, 0)
    asm.label("_j_s01b_j")
    asm.cmp(4, 26)
    asm.b_cond("hs", "_j_s01b_inext")
    asm.movi_2d_zero(0)
    asm.movz(5, 0)
    asm.label("_j_s01b_k")
    asm.cmp(5, 20)
    asm.b_cond("hs", "_j_s01b_store")
    asm.mul(6, 3, 20)
    asm.add(6, 6, 5)
    asm.ldr_d_reg_lsl3(1, 10, 6)
    asm.mul(7, 5, 26)
    asm.add(7, 7, 4)
    asm.ldr_d_reg_lsl3(2, 11, 7)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.b("_j_s01b_k")
    asm.label("_j_s01b_store")
    asm.mul(6, 3, 26)
    asm.add(6, 6, 4)
    asm.str_d_reg_lsl3(0, 12, 6)
    asm.add_imm(4, 4, 1)
    asm.b("_j_s01b_j")
    asm.label("_j_s01b_inext")
    asm.add_imm(3, 3, 1)
    asm.b("_j_s01b_i")

    # 10d. alpha (K x r) = TMP1 * Gbet_inv (OFF_VINV)
    asm.label("_j_alph_mul")
    _add_offset(asm, 10, 24, OFF_TMP1)
    _add_offset(asm, 11, 24, OFF_VINV)
    _add_offset(asm, 12, 24, OFF_ALPH)
    asm.movz(3, 0)
    asm.label("_j_am_i")
    asm.cmp(3, 20)
    asm.b_cond("hs", "_j_vecm_shortrun")
    asm.movz(4, 0)
    asm.label("_j_am_j")
    asm.cmp(4, 26)
    asm.b_cond("hs", "_j_am_inext")
    asm.movi_2d_zero(0)
    asm.movz(5, 0)
    asm.label("_j_am_k")
    asm.cmp(5, 26)
    asm.b_cond("hs", "_j_am_store")
    asm.mul(6, 3, 26)
    asm.add(6, 6, 5)
    asm.ldr_d_reg_lsl3(1, 10, 6)
    asm.mul(7, 5, 26)
    asm.add(7, 7, 4)
    asm.ldr_d_reg_lsl3(2, 11, 7)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.b("_j_am_k")
    asm.label("_j_am_store")
    asm.mul(6, 3, 26)
    asm.add(6, 6, 4)
    asm.str_d_reg_lsl3(0, 12, 6)
    asm.add_imm(4, 4, 1)
    asm.b("_j_am_j")
    asm.label("_j_am_inext")
    asm.add_imm(3, 3, 1)
    asm.b("_j_am_i")

    # 11. Compute Pi = alpha * beta^T (K x K in OFF_TMP1), then D = Z0 - Z1 * Pi^T (in D_ptr)
    asm.label("_j_vecm_shortrun")
    _add_offset(asm, 10, 24, OFF_ALPH)
    _add_offset(asm, 11, 24, OFF_BETA)
    _add_offset(asm, 12, 24, OFF_TMP1)  # Pi[i, j] = sum_q alpha[i,q]*beta[j,q]
    asm.movz(3, 0)
    asm.label("_j_pi_i")
    asm.cmp(3, 20)
    asm.b_cond("hs", "_j_build_d")
    asm.movz(4, 0)
    asm.label("_j_pi_j")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_j_pi_inext")
    asm.movi_2d_zero(0)
    asm.movz(5, 0)
    asm.label("_j_pi_q")
    asm.cmp(5, 26)
    asm.b_cond("hs", "_j_pi_store")
    asm.mul(6, 3, 26)
    asm.add(6, 6, 5)
    asm.ldr_d_reg_lsl3(1, 10, 6)
    asm.mul(7, 4, 26)
    asm.add(7, 7, 5)
    asm.ldr_d_reg_lsl3(2, 11, 7)
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.b("_j_pi_q")
    asm.label("_j_pi_store")
    asm.mul(6, 3, 20)
    asm.add(6, 6, 4)
    asm.str_d_reg_lsl3(0, 12, 6)
    asm.add_imm(4, 4, 1)
    asm.b("_j_pi_j")
    asm.label("_j_pi_inext")
    asm.add_imm(3, 3, 1)
    asm.b("_j_pi_i")

    # D_col_c = Z0_col_c - sum_j Pi[c, j] * Z1_col_j (NEON copy + axpy!)
    asm.label("_j_build_d")
    asm.ldr(27, 19, 104)  # D_ptr
    asm.movz(28, 0)  # c = 0..K-1
    asm.label("_j_d_c")
    asm.cmp(28, 20)
    asm.b_cond("hs", "_j_gamma_fit")
    asm.mul(11, 28, 23)
    asm.ldr(9, 19, 64)  # Z0_ptr
    asm.add(0, 27, 11)
    asm.add(1, 9, 11)
    asm.mov(2, 21)
    asm.bl("_copy_f64_neon")

    asm.sub_imm(SP, SP, 16)
    asm.movz(3, 0)
    asm.str(3, SP, 0)  # j
    asm.label("_j_d_j")
    asm.ldr(3, SP, 0)
    asm.cmp(3, 20)
    asm.b_cond("hs", "_j_d_jdone")
    _add_offset(asm, 12, 24, OFF_TMP1)
    asm.mul(6, 28, 20)
    asm.add(6, 6, 3)
    asm.ldr_d_reg_lsl3(0, 12, 6)
    asm.fneg_d(0, 0)  # -Pi[c, j]
    asm.mul(11, 28, 23)
    asm.add(0, 27, 11)  # D_c
    asm.ldr(9, 19, 72)  # Z1_ptr
    asm.mul(10, 3, 23)
    asm.add(1, 9, 10)  # Z1_j
    asm.mov(2, 21)
    asm.bl("_axpy_neon")
    asm.ldr(3, SP, 0)
    asm.add_imm(3, 3, 1)
    asm.str(3, SP, 0)
    asm.b("_j_d_j")
    asm.label("_j_d_jdone")
    asm.add_imm(SP, SP, 16)
    asm.add_imm(28, 28, 1)
    asm.b("_j_d_c")

    # 12. Regress D on Z2 (reusing L22!) -> OFF_B2 (K x M2) and VECM residuals E in D_ptr!
    asm.label("_j_gamma_fit")
    asm.cbz(25, "_j_sigma_llf")
    asm.movz(28, 0)  # c = 0..K-1
    asm.label("_j_gm_c")
    asm.cmp(28, 20)
    asm.b_cond("hs", "_j_sigma_llf")
    asm.sub_imm(SP, SP, 16)
    asm.movz(3, 0)
    asm.str(3, SP, 0)
    asm.label("_j_gm_rhs")
    asm.ldr(3, SP, 0)
    asm.cmp(3, 25)
    asm.b_cond("hs", "_j_gm_solve")
    asm.ldr(9, 19, 80)  # Z2_ptr
    asm.mul(10, 3, 23)
    asm.add(0, 9, 10)
    asm.mul(11, 28, 23)
    asm.add(1, 27, 11)  # D_c
    asm.mov(2, 21)
    asm.bl("_dot_neon")
    asm.ldr(3, SP, 0)
    _add_offset(asm, 9, 24, OFF_RHS)
    asm.str_d_reg_lsl3(0, 9, 3)
    asm.add_imm(3, 3, 1)
    asm.str(3, SP, 0)
    asm.b("_j_gm_rhs")

    asm.label("_j_gm_solve")
    _add_offset(asm, 0, 24, OFF_L22)
    _add_offset(asm, 1, 24, OFF_RHS)
    _add_offset(asm, 2, 24, OFF_SOL)
    asm.mov(3, 25)
    asm.bl("_chol_solve_vec")

    # Store row c of B2 (K x M2) and subtract from D_c to obtain VECM residual E_c
    asm.movz(3, 0)
    asm.str(3, SP, 0)
    asm.label("_j_gm_sub")
    asm.ldr(3, SP, 0)
    asm.cmp(3, 25)
    asm.b_cond("hs", "_j_gm_cdone")
    _add_offset(asm, 9, 24, OFF_SOL)
    asm.ldr_d_reg_lsl3(0, 9, 3)
    _add_offset(asm, 10, 24, OFF_B2)
    asm.mul(11, 28, 25)
    asm.add(11, 11, 3)
    asm.str_d_reg_lsl3(0, 10, 11)  # B2[c, j]
    asm.fneg_d(0, 0)
    asm.mul(11, 28, 23)
    asm.add(0, 27, 11)  # D_c
    asm.ldr(9, 19, 80)  # Z2_ptr
    asm.mul(10, 3, 23)
    asm.add(1, 9, 10)
    asm.mov(2, 21)
    asm.bl("_axpy_neon")
    asm.ldr(3, SP, 0)
    asm.add_imm(3, 3, 1)
    asm.str(3, SP, 0)
    asm.b("_j_gm_sub")

    asm.label("_j_gm_cdone")
    asm.add_imm(SP, SP, 16)
    asm.add_imm(28, 28, 1)
    asm.b("_j_gm_c")

    # 13. Sigma = E^T E / T_eff (in OFF_SIG), Cholesky(Sigma) -> logdet -> loglik
    asm.label("_j_sigma_llf")
    asm.sub_imm(SP, SP, 16)
    asm.scvtf_d_x(0, 21)
    asm.ldr_d_lit(1, "_joh_one")
    asm.fdiv_d(0, 1, 0)
    asm.str_d(0, SP, 0)  # inv_Teff
    asm.movz(28, 0)  # i
    asm.label("_j_sig_i")
    asm.cmp(28, 20)
    asm.b_cond("hs", "_j_sig_chol")
    asm.str(28, SP, 8)
    asm.label("_j_sig_j")
    asm.ldr(3, SP, 8)
    asm.cmp(3, 20)
    asm.b_cond("hs", "_j_sig_inext")
    asm.mul(9, 28, 23)
    asm.add(0, 27, 9)
    asm.mul(10, 3, 23)
    asm.add(1, 27, 10)
    asm.mov(2, 21)
    asm.bl("_dot_neon")
    asm.ldr_d(1, SP, 0)
    asm.fmul_d(0, 0, 1)
    asm.ldr(3, SP, 8)
    _add_offset(asm, 10, 24, OFF_SIG)
    asm.mul(9, 28, 20)
    asm.add(9, 9, 3)
    asm.str_d_reg_lsl3(0, 10, 9)
    asm.mul(11, 3, 20)
    asm.add(11, 11, 28)
    asm.str_d_reg_lsl3(0, 10, 11)
    asm.add_imm(3, 3, 1)
    asm.str(3, SP, 8)
    asm.b("_j_sig_j")
    asm.label("_j_sig_inext")
    asm.add_imm(28, 28, 1)
    asm.b("_j_sig_i")

    asm.label("_j_sig_chol")
    asm.add_imm(SP, SP, 16)
    _add_offset(asm, 0, 24, OFF_SIG)
    _add_offset(asm, 1, 24, OFF_TMP1)  # L_sigma
    asm.mov(2, 20)
    asm.bl("_chol_decomp")
    asm.cbnz(0, "_j_err_sing")

    # logdet = 2 * sum_i ln(L_sigma[i, i])
    asm.sub_imm(SP, SP, 16)
    asm.movi_2d_zero(0)
    asm.str_d(0, SP, 0)  # sum_ln_diag
    asm.movz(3, 0)
    asm.str(3, SP, 8)
    asm.label("_j_ld_loop")
    asm.ldr(3, SP, 8)
    asm.cmp(3, 20)
    asm.b_cond("hs", "_j_llf_done")
    _add_offset(asm, 10, 24, OFF_TMP1)
    asm.mul(6, 3, 20)
    asm.add(6, 6, 3)
    asm.ldr_d_reg_lsl3(0, 10, 6)
    asm.bl("_log_f64")
    asm.ldr_d(1, SP, 0)
    asm.fadd_d(1, 1, 0)
    asm.str_d(1, SP, 0)
    asm.ldr(3, SP, 8)
    asm.add_imm(3, 3, 1)
    asm.str(3, SP, 8)
    asm.b("_j_ld_loop")

    asm.label("_j_llf_done")
    asm.ldr_d(0, SP, 0)
    asm.add_imm(SP, SP, 16)
    asm.fadd_d(0, 0, 0)  # logdet = 2 * sum_ln_diag
    asm.scvtf_d_x(1, 20)  # K
    asm.ldr_d_lit(2, "_joh_two_pi_p1")  # ln(2*pi) + 1
    asm.fmadd_d(0, 1, 2, 0)  # K*(ln(2*pi)+1) + logdet
    asm.scvtf_d_x(3, 21)  # T_eff
    asm.ldr_d_lit(4, "_joh_neg_half")
    asm.fmul_d(3, 3, 4)  # -0.5 * T_eff
    asm.fmul_d(0, 0, 3)  # d0 = loglik
    # Save loglik on stack while packing output buffer
    asm.sub_imm(SP, SP, 16)
    asm.str_d(0, SP, 0)

    # 14. Pack Mode 1 output payload to ctx.out_ptr:
    # eig[K], trace[K], maxeig[K], Vhat[K*K], beta[K*r], alpha[K*r], B2[K*M2], Sigma[K*K], loglik[1], ECT[T_eff*r]
    asm.ldr(28, 19, 120)  # cursor = out_ptr

    def _copy_block(src_off: int, count_reg: int) -> None:
        asm.mov(0, 28)
        _add_offset(asm, 1, 24, src_off)
        asm.mov(2, count_reg)
        asm.bl("_copy_f64_neon")
        asm.add(28, 28, count_reg, shift_lsl=3)

    _copy_block(OFF_EIG, 20)
    _copy_block(OFF_TR, 20)
    _copy_block(OFF_MX, 20)
    asm.mul(22, 20, 20)  # K*K (x22 no longer needed as lags)
    _copy_block(OFF_VHAT, 22)
    asm.mul(27, 20, 26)  # K*r
    _copy_block(OFF_BETA, 27)
    _copy_block(OFF_ALPH, 27)
    asm.cbz(25, "_j_skip_b2")
    asm.mul(27, 20, 25)  # K*M2
    _copy_block(OFF_B2, 27)
    asm.label("_j_skip_b2")
    _copy_block(OFF_SIG, 22)

    # loglik[1]
    asm.ldr_d(0, SP, 0)
    asm.add_imm(SP, SP, 16)
    asm.str_d_post(0, 28, 8)

    # ECT[T_eff * r] row-major: ECT[t, q] = sum_{c=0}^{K-1} Z1[t, c] * beta[c, q]
    asm.ldr(10, 19, 72)  # Z1_ptr (col-major, stride x23)
    _add_offset(asm, 11, 24, OFF_BETA)
    asm.movz(3, 0)  # t = 0..T_eff-1
    asm.label("_j_ect_t")
    asm.cmp(3, 21)
    asm.b_cond("hs", "_j_ok")
    asm.movz(4, 0)  # q = 0..r-1
    asm.label("_j_ect_q")
    asm.cmp(4, 26)
    asm.b_cond("hs", "_j_ect_tnext")
    asm.movi_2d_zero(0)
    asm.movz(5, 0)  # c = 0..K-1
    asm.label("_j_ect_c")
    asm.cmp(5, 20)
    asm.b_cond("hs", "_j_ect_store")
    asm.mul(6, 5, 23)
    asm.add(7, 10, 6)
    asm.ldr_d_reg_lsl3(1, 7, 3)  # Z1[t, c]
    asm.mul(8, 5, 26)
    asm.add(8, 8, 4)
    asm.ldr_d_reg_lsl3(2, 11, 8)  # beta[c, q]
    asm.fmadd_d(0, 1, 2, 0)
    asm.add_imm(5, 5, 1)
    asm.b("_j_ect_c")
    asm.label("_j_ect_store")
    asm.str_d_post(0, 28, 8)
    asm.add_imm(4, 4, 1)
    asm.b("_j_ect_q")
    asm.label("_j_ect_tnext")
    asm.add_imm(3, 3, 1)
    asm.b("_j_ect_t")

    asm.label("_j_ok")
    asm.movz(0, 0)
    asm.b("_j_epilog")
    asm.label("_j_err_sing")
    asm.movz(0, 14)
    asm.b("_j_epilog")
    asm.label("_j_err_nan")
    asm.movz(0, 15)
    asm.b("_j_epilog")
    asm.label("_j_err_conv")
    asm.movz(0, 16)

    asm.label("_j_epilog")
    asm.ldp_d(8, 9, SP, 0)
    asm.add_imm(SP, SP, 16)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ---------------------------------------------------------------------------
# Mode 0: ADF & ERS DF-GLS across p = 0..max_lag + AIC/BIC lag selection
# ---------------------------------------------------------------------------
def emit_mode0_unit_root(asm: Arm64Asm) -> None:
    """Run ADF (variable sample) + ERS DF-GLS (fixed sample) across lags 0..max_lag.

    Input:
      x0 = y_ptr (T FP64)
      x1 = T
      x2 = max_lag (0..12)
      x3 = det_mode (0=none, 1=const, 2=const+trend)
      x4 = work_ptr (layout: yd, dy, res, X[16 cols], small_buf)
      x5 = col_stride (bytes)
      x6 = out_payload_ptr
    Output: x0 = 0 OK, non-zero error code.
    """
    asm.add_f64_const("_ur_one", 1.0)
    asm.add_f64_const("_ur_two", 2.0)
    asm.add_f64_const("_ur_c_const", -7.0)
    asm.add_f64_const("_ur_c_trend", -13.5)
    asm.add_f64_const("_ur_huge", 1e300)

    asm.label("_run_mode0")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(19, 20, SP, -16)
    asm.stp_pre(21, 22, SP, -16)
    asm.stp_pre(23, 24, SP, -16)
    asm.stp_pre(25, 26, SP, -16)
    asm.stp_pre(27, 28, SP, -16)
    # Stack frame (64 bytes):
    # [SP+0]  out_ptr, [SP+8] det_mode, [SP+16] best_adf_aic_val, [SP+24] best_adf_bic_val,
    # [SP+32] best_adf_aic_lag, [SP+40] best_adf_bic_lag, [SP+48] best_dfgls_aic_val, [SP+56] best_dfgls_bic_val
    asm.sub_imm(SP, SP, 80)
    asm.str(6, SP, 0)
    asm.str(3, SP, 8)
    asm.ldr_d_lit(0, "_ur_huge")
    asm.str_d(0, SP, 16)
    asm.str_d(0, SP, 24)
    asm.str_d(0, SP, 48)
    asm.str_d(0, SP, 56)
    asm.movz(9, 0)
    asm.str(9, SP, 32)
    asm.str(9, SP, 40)
    asm.str(9, SP, 64)  # best_dfgls_aic_lag
    asm.str(9, SP, 72)  # best_dfgls_bic_lag

    asm.mov(19, 0)  # y_ptr
    asm.mov(20, 1)  # T
    asm.mov(21, 2)  # max_lag
    asm.mov(22, 4)  # work_ptr (yd at +0, dy at +S, res at +2S, X at +3S, small at +19S)
    asm.mov(23, 5)  # col_stride S

    # Compute dy[t] = y[t+1] - y[t] for t = 0..T-2 at work_ptr + S
    asm.add(24, 22, 23)  # dy_ptr
    asm.sub_imm(9, 20, 1)  # T - 1
    asm.movz(4, 0)
    asm.label("_m0_dy_loop")
    asm.cmp(4, 9)
    asm.b_cond("hs", "_m0_adf_start")
    asm.ldr_d_reg_lsl3(0, 19, 4)
    asm.add_imm(5, 4, 1)
    asm.ldr_d_reg_lsl3(1, 19, 5)
    asm.fsub_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 24, 4)
    asm.mov(4, 5)
    asm.b("_m0_dy_loop")

    # ---- PART A: ADF across p = 0..max_lag ----
    asm.label("_m0_adf_start")
    asm.add(25, 22, 23, shift_lsl=1)  # res_ptr = work + 2*S
    asm.add(26, 25, 23)  # X_base = work + 3*S
    asm.movz(9, 19)
    asm.mul(9, 9, 23)
    asm.add(27, 22, 9)  # small_buf = work + 19*S

    asm.movz(28, 0)  # p = 0..max_lag
    asm.label("_m0_adf_p")
    asm.cmp(28, 21)
    asm.b_cond("hi", "_m0_dfgls_start")

    # n_eff = T - 1 - p
    asm.sub_imm(10, 20, 1)
    asm.sub(10, 10, 28)  # x10 = n_eff

    # Col 0 of X: y_{t-1} = y[p .. T-2]
    asm.mov(0, 26)
    asm.add(1, 19, 28, shift_lsl=3)
    asm.mov(2, 10)
    asm.bl("_copy_f64_neon")

    # Cols 1..p: dy[p-j .. T-2-j]
    asm.movz(4, 1)  # j = 1..p
    asm.label("_m0_adf_lag")
    asm.cmp(4, 28)
    asm.b_cond("hi", "_m0_adf_det")
    asm.mul(9, 4, 23)
    asm.add(0, 26, 9)
    asm.sub(11, 28, 4)
    asm.add(1, 24, 11, shift_lsl=3)
    asm.mov(2, 10)
    asm.bl("_copy_f64_neon")
    asm.add_imm(4, 4, 1)
    asm.b("_m0_adf_lag")

    # Deterministic columns: det_mode >= 1 -> constant; det_mode == 2 -> linear trend 1..n_eff
    asm.label("_m0_adf_det")
    asm.add_imm(4, 28, 1)  # m = 1 + p
    asm.ldr(11, SP, 8)  # det_mode
    asm.cbz(11, "_m0_adf_ols")
    # Constant column at col m
    asm.mul(9, 4, 23)
    asm.add(12, 26, 9)
    asm.ldr_d_lit(0, "_ur_one")
    asm.movz(5, 0)
    asm.label("_m0_adf_c")
    asm.cmp(5, 10)
    asm.b_cond("hs", "_m0_adf_c_done")
    asm.str_d_reg_lsl3(0, 12, 5)
    asm.add_imm(5, 5, 1)
    asm.b("_m0_adf_c")
    asm.label("_m0_adf_c_done")
    asm.add_imm(4, 4, 1)

    asm.cmp_imm(11, 2)
    asm.b_cond("ne", "_m0_adf_ols")
    # Trend column at col m: t = 1..n_eff
    asm.mul(9, 4, 23)
    asm.add(12, 26, 9)
    asm.movz(5, 0)
    asm.label("_m0_adf_tr")
    asm.cmp(5, 10)
    asm.b_cond("hs", "_m0_adf_tr_done")
    asm.add_imm(6, 5, 1)
    asm.scvtf_d_x(0, 6)
    asm.str_d_reg_lsl3(0, 12, 5)
    asm.add_imm(5, 5, 1)
    asm.b("_m0_adf_tr")
    asm.label("_m0_adf_tr_done")
    asm.add_imm(4, 4, 1)

    asm.label("_m0_adf_ols")
    # Fixed-lag OLS on n_eff = T - 1 - p for (t_stat, gamma, se, rss);
    # then common-sample OLS on n_common = T - 1 - max_lag (t = max_lag+1..T-1)
    # so AIC/BIC lag selection compares all p = 0..max_lag on the exact same sample.
    asm.sub_imm(SP, SP, 48)
    asm.str(4, SP, 0)  # m
    asm.mov(0, 26)
    asm.add(1, 24, 28, shift_lsl=3)  # y_dep = dy[p..]
    asm.mov(2, 10)
    asm.mov(3, 23)
    # x4 already = m
    asm.mov(5, 25)
    asm.mov(6, 27)
    asm.bl("_ols_unit_root")
    asm.cbnz(0, "_m0_fail_pop48")

    # Save fixed-lag [t_stat, gamma, se, rss] and default rss_common = rss (exact when p == max_lag)
    asm.str_d(0, SP, 8)
    asm.str_d(1, SP, 16)
    asm.str_d(2, SP, 24)
    asm.str_d(3, SP, 32)
    asm.str_d(3, SP, 40)

    # If p == max_lag, fixed sample already equals common sample
    asm.cmp(28, 21)
    asm.b_cond("eq", "_m0_adf_ic")

    # Build common-sample design matrix on n_common = T - 1 - max_lag
    asm.sub_imm(10, 20, 1)
    asm.sub(10, 10, 21)  # x10 = n_common
    # Col 0: y[max_lag .. T-2]
    asm.mov(0, 26)
    asm.add(1, 19, 21, shift_lsl=3)
    asm.mov(2, 10)
    asm.bl("_copy_f64_neon")

    # Cols 1..p: dy[max_lag-j .. T-2-j]
    asm.movz(4, 1)
    asm.label("_m0_adf_cs_lag")
    asm.cmp(4, 28)
    asm.b_cond("hi", "_m0_adf_cs_det")
    asm.mul(9, 4, 23)
    asm.add(0, 26, 9)
    asm.sub(11, 21, 4)
    asm.add(1, 24, 11, shift_lsl=3)
    asm.mov(2, 10)
    asm.bl("_copy_f64_neon")
    asm.add_imm(4, 4, 1)
    asm.b("_m0_adf_cs_lag")

    # Deterministic columns on n_common: det_mode stored at outer [SP+8] == current [SP+56]
    asm.label("_m0_adf_cs_det")
    asm.add_imm(4, 28, 1)  # m = 1 + p
    asm.ldr(11, SP, 56)  # det_mode
    asm.cbz(11, "_m0_adf_cs_ols")
    asm.mul(9, 4, 23)
    asm.add(12, 26, 9)
    asm.ldr_d_lit(0, "_ur_one")
    asm.movz(5, 0)
    asm.label("_m0_adf_cs_c")
    asm.cmp(5, 10)
    asm.b_cond("hs", "_m0_adf_cs_c_done")
    asm.str_d_reg_lsl3(0, 12, 5)
    asm.add_imm(5, 5, 1)
    asm.b("_m0_adf_cs_c")
    asm.label("_m0_adf_cs_c_done")
    asm.add_imm(4, 4, 1)

    asm.cmp_imm(11, 2)
    asm.b_cond("ne", "_m0_adf_cs_ols")
    asm.mul(9, 4, 23)
    asm.add(12, 26, 9)
    asm.movz(5, 0)
    asm.label("_m0_adf_cs_tr")
    asm.cmp(5, 10)
    asm.b_cond("hs", "_m0_adf_cs_tr_done")
    asm.add_imm(6, 5, 1)
    asm.scvtf_d_x(0, 6)
    asm.str_d_reg_lsl3(0, 12, 5)
    asm.add_imm(5, 5, 1)
    asm.b("_m0_adf_cs_tr")
    asm.label("_m0_adf_cs_tr_done")
    asm.add_imm(4, 4, 1)

    asm.label("_m0_adf_cs_ols")
    asm.mov(0, 26)
    asm.add(1, 24, 21, shift_lsl=3)  # y_dep = dy[max_lag..]
    asm.mov(2, 10)
    asm.mov(3, 23)
    # x4 already = m
    asm.mov(5, 25)
    asm.mov(6, 27)
    asm.bl("_ols_unit_root")
    asm.cbnz(0, "_m0_fail_pop48")
    asm.str_d(3, SP, 40)  # rss_common

    # Compute common-sample AIC and BIC using n_common = T - 1 - max_lag
    asm.label("_m0_adf_ic")
    asm.sub_imm(10, 20, 1)
    asm.sub(10, 10, 21)  # n_common
    asm.ldr_d(3, SP, 40)  # rss_common
    asm.scvtf_d_x(4, 10)
    asm.fdiv_d(0, 3, 4)
    asm.bl("_log_f64")  # d0 = ln(rss_common / n_common)
    asm.str_d(0, SP, 40)  # save ln_s2

    asm.sub_imm(10, 20, 1)
    asm.sub(10, 10, 21)  # n_common
    asm.scvtf_d_x(0, 10)
    asm.bl("_log_f64")  # d0 = ln(n_common)

    asm.ldr_d(4, SP, 40)  # d4 = ln_s2
    asm.sub_imm(10, 20, 1)
    asm.sub(10, 10, 21)  # n_common
    asm.ldr(11, SP, 0)  # m
    asm.scvtf_d_x(5, 10)  # n_common
    asm.scvtf_d_x(6, 11)  # m
    asm.ldr_d_lit(7, "_ur_two")
    # aic = ln_s2 + 2*m / n_common
    asm.fmul_d(1, 6, 7)
    asm.fdiv_d(1, 1, 5)
    asm.fadd_d(1, 4, 1)  # d1 = aic
    # bic = ln_s2 + m * ln(n_common) / n_common
    asm.fmul_d(2, 6, 0)
    asm.fdiv_d(2, 2, 5)
    asm.fadd_d(2, 4, 2)  # d2 = bic

    # Restore fixed-lag t_stat(d0), gamma(d3), se(d6), rss(d7) and pop 48-byte frame
    asm.ldr_d(0, SP, 8)
    asm.ldr_d(3, SP, 16)
    asm.ldr_d(6, SP, 24)
    asm.ldr_d(7, SP, 32)
    asm.add_imm(SP, SP, 48)

    # Store [t_stat, gamma, se, aic, bic, rss] to out_ptr (advance by 48 bytes)
    asm.ldr(9, SP, 0)
    asm.str_d_post(0, 9, 8)
    asm.str_d_post(3, 9, 8)
    asm.str_d_post(6, 9, 8)
    asm.str_d_post(1, 9, 8)
    asm.str_d_post(2, 9, 8)
    asm.str_d_post(7, 9, 8)
    asm.str(9, SP, 0)

    # Update best_adf_aic_lag / best_adf_bic_lag (ordered `b.mi`!)
    asm.ldr_d(5, SP, 16)
    asm.fcmp_d(1, 5)
    asm.b_cond("pl", "_m0_adf_chk_bic")
    asm.str_d(1, SP, 16)
    asm.str(28, SP, 32)
    asm.label("_m0_adf_chk_bic")
    asm.ldr_d(5, SP, 24)
    asm.fcmp_d(2, 5)
    asm.b_cond("pl", "_m0_adf_pnext")
    asm.str_d(2, SP, 24)
    asm.str(28, SP, 40)

    asm.label("_m0_adf_pnext")
    asm.add_imm(28, 28, 1)
    asm.b("_m0_adf_p")

    # ---- PART B: ERS DF-GLS (1996) across p = 0..max_lag on fixed sample N_eff = T-1-max_lag ----
    asm.label("_m0_dfgls_start")
    # Choose c_bar: -13.5 if det_mode == 2 (trend), else -7.0 (constant)
    asm.ldr(11, SP, 8)
    asm.cmp_imm(11, 2)
    asm.b_cond("eq", "_m0_gls_ct")
    asm.ldr_d_lit(0, "_ur_c_const")
    asm.movz(12, 1)  # z_cols = 1
    asm.b("_m0_gls_a")
    asm.label("_m0_gls_ct")
    asm.ldr_d_lit(0, "_ur_c_trend")
    asm.movz(12, 2)  # z_cols = 2

    asm.label("_m0_gls_a")
    # a = 1.0 + c_bar / T
    asm.scvtf_d_x(1, 20)
    asm.fdiv_d(0, 0, 1)
    asm.ldr_d_lit(2, "_ur_one")
    asm.fadd_d(0, 2, 0)  # d0 = a

    # Quasi-difference y -> res_ptr (length T); Zt -> X_base col 0 (and col 1 if trend)
    # t = 0: yt[0] = y[0], zt0[0] = 1, zt1[0] = 1
    asm.ldr_d(3, 19, 0)
    asm.str_d(3, 25, 0)  # yt[0]
    asm.str_d(2, 26, 0)  # zt0[0] = 1.0
    asm.add(13, 26, 23)  # col 1 ptr
    asm.cmp_imm(12, 2)
    asm.b_cond("ne", "_m0_qd_loop_init")
    asm.str_d(2, 13, 0)  # zt1[0] = 1.0

    asm.label("_m0_qd_loop_init")
    asm.fsub_d(4, 2, 0)  # d4 = 1 - a
    asm.movz(5, 1)  # t = 1..T-1
    asm.label("_m0_qd_loop")
    asm.cmp(5, 20)
    asm.b_cond("hs", "_m0_gls_solve")
    asm.sub_imm(6, 5, 1)
    asm.ldr_d_reg_lsl3(3, 19, 5)  # y[t]
    asm.ldr_d_reg_lsl3(5, 19, 6)  # y[t-1]
    asm.fmsub_d(3, 0, 5, 3)  # y[t] - a * y[t-1]
    asm.str_d_reg_lsl3(3, 25, 5)
    asm.str_d_reg_lsl3(4, 26, 5)  # 1 - a
    asm.cmp_imm(12, 2)
    asm.b_cond("ne", "_m0_qd_next")
    # zt1[t] = (t+1) - a * t
    asm.add_imm(7, 5, 1)
    asm.scvtf_d_x(6, 7)
    asm.scvtf_d_x(7, 5)
    asm.fmsub_d(6, 0, 7, 6)
    asm.str_d_reg_lsl3(6, 13, 5)
    asm.label("_m0_qd_next")
    asm.add_imm(5, 5, 1)
    asm.b("_m0_qd_loop")

    # Regress yt (res_ptr) on Zt (X_base, z_cols=x12) via direct 1x1 or 2x2 normal eqs
    asm.label("_m0_gls_solve")
    asm.sub_imm(SP, SP, 32)
    asm.str(12, SP, 0)  # z_cols
    # dot(zt0, zt0), dot(zt0, yt)
    asm.mov(0, 26)
    asm.mov(1, 26)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.str_d(0, SP, 8)  # g00
    asm.mov(0, 26)
    asm.mov(1, 25)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.str_d(0, SP, 16)  # r0

    asm.ldr(12, SP, 0)
    asm.cmp_imm(12, 2)
    asm.b_cond("eq", "_m0_gls_2x2")
    # 1x1: psi0 = r0 / g00; yd[t] = y[t] - psi0
    asm.ldr_d(1, SP, 8)
    asm.ldr_d(0, SP, 16)
    asm.fdiv_d(0, 0, 1)  # psi0
    asm.add_imm(SP, SP, 32)
    asm.movz(5, 0)
    asm.label("_m0_yd1_loop")
    asm.cmp(5, 20)
    asm.b_cond("hs", "_m0_gls_dy")
    asm.ldr_d_reg_lsl3(1, 19, 5)
    asm.fsub_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 22, 5)  # yd at work_ptr
    asm.add_imm(5, 5, 1)
    asm.b("_m0_yd1_loop")

    # 2x2: g01, g11, r1 -> exact 2x2 solve
    asm.label("_m0_gls_2x2")
    asm.add(13, 26, 23)  # zt1
    asm.mov(0, 26)
    asm.mov(1, 13)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.str_d(0, SP, 24)  # g01
    asm.sub_imm(SP, SP, 16)
    asm.add(13, 26, 23)
    asm.mov(0, 13)
    asm.mov(1, 13)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.str_d(0, SP, 0)  # g11
    asm.add(13, 26, 23)
    asm.mov(0, 13)
    asm.mov(1, 25)
    asm.mov(2, 20)
    asm.bl("_dot_neon")
    asm.str_d(0, SP, 8)  # r1

    asm.ldr_d(3, SP, 0)  # g11
    asm.ldr_d(5, SP, 8)  # r1
    asm.add_imm(SP, SP, 16)
    asm.ldr_d(1, SP, 8)  # g00
    asm.ldr_d(4, SP, 16)  # r0
    asm.ldr_d(2, SP, 24)  # g01
    asm.add_imm(SP, SP, 32)

    # det = g00*g11 - g01*g01
    asm.fmul_d(6, 1, 3)
    asm.fmsub_d(6, 2, 2, 6)
    asm.ldr_d_lit(7, "_chol_eps")
    asm.fcmp_d(6, 7)
    asm.b_cond("gt", "_m0_gls_det_ok")
    asm.b("_m0_fail")

    asm.label("_m0_gls_det_ok")
    # psi0 = (g11*r0 - g01*r1) / det
    asm.fmul_d(0, 3, 4)
    asm.fmsub_d(0, 2, 5, 0)
    asm.fdiv_d(0, 0, 6)
    # psi1 = (g00*r1 - g01*r0) / det
    asm.fmul_d(7, 1, 5)
    asm.fmsub_d(7, 2, 4, 7)
    asm.fdiv_d(7, 7, 6)

    # yd[t] = y[t] - psi0 - psi1 * (t + 1)
    asm.movz(5, 0)
    asm.label("_m0_yd2_loop")
    asm.cmp(5, 20)
    asm.b_cond("hs", "_m0_gls_dy")
    asm.ldr_d_reg_lsl3(1, 19, 5)
    asm.fsub_d(1, 1, 0)
    asm.add_imm(6, 5, 1)
    asm.scvtf_d_x(2, 6)
    asm.fmsub_d(1, 7, 2, 1)
    asm.str_d_reg_lsl3(1, 22, 5)
    asm.add_imm(5, 5, 1)
    asm.b("_m0_yd2_loop")

    # dy_d[t] = yd[t+1] - yd[t] for t = 0..T-2 -> stored in dy_ptr (x24)
    asm.label("_m0_gls_dy")
    asm.sub_imm(9, 20, 1)
    asm.movz(4, 0)
    asm.label("_m0_gdy_loop")
    asm.cmp(4, 9)
    asm.b_cond("hs", "_m0_gls_p_start")
    asm.ldr_d_reg_lsl3(0, 22, 4)
    asm.add_imm(5, 4, 1)
    asm.ldr_d_reg_lsl3(1, 22, 5)
    asm.fsub_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 24, 4)
    asm.mov(4, 5)
    asm.b("_m0_gdy_loop")

    # Loop p = 0..max_lag on FIXED sample t = max_lag .. T-2 (N_eff = T - 1 - max_lag)!
    asm.label("_m0_gls_p_start")
    asm.movz(28, 0)
    asm.label("_m0_gls_p")
    asm.cmp(28, 21)
    asm.b_cond("hi", "_m0_write_summary")

    asm.sub_imm(10, 20, 1)
    asm.sub(10, 10, 21)  # fixed N_eff = T - 1 - max_lag

    # Col 0: yd[max_lag .. T-2]
    asm.mov(0, 26)
    asm.add(1, 22, 21, shift_lsl=3)
    asm.mov(2, 10)
    asm.bl("_copy_f64_neon")

    # Cols 1..p: dy_d[max_lag - j .. T-2 - j]
    asm.movz(4, 1)
    asm.label("_m0_gls_lag")
    asm.cmp(4, 28)
    asm.b_cond("hi", "_m0_gls_ols")
    asm.mul(9, 4, 23)
    asm.add(0, 26, 9)
    asm.sub(11, 21, 4)
    asm.add(1, 24, 11, shift_lsl=3)
    asm.mov(2, 10)
    asm.bl("_copy_f64_neon")
    asm.add_imm(4, 4, 1)
    asm.b("_m0_gls_lag")

    asm.label("_m0_gls_ols")
    asm.add_imm(4, 28, 1)  # m = 1 + p (NO intercept/trend in DF-GLS!)
    asm.sub_imm(SP, SP, 32)
    asm.str(10, SP, 0)
    asm.str(4, SP, 8)
    asm.mov(0, 26)
    asm.add(1, 24, 21, shift_lsl=3)  # dep = dy_d[max_lag..]
    asm.mov(2, 10)
    asm.mov(3, 23)
    asm.mov(5, 25)
    asm.mov(6, 27)
    asm.bl("_ols_unit_root")
    asm.cbnz(0, "_m0_fail_pop")

    asm.str_d(0, SP, 16)  # dfgls_t
    asm.str_d(1, SP, 24)  # gamma
    asm.sub_imm(SP, SP, 16)
    asm.str_d(2, SP, 0)  # se
    asm.str_d(3, SP, 8)  # rss

    # AIC/SIC + RMSE
    asm.ldr(10, SP, 16)  # N_eff
    asm.scvtf_d_x(4, 10)
    asm.fdiv_d(0, 3, 4)
    asm.bl("_log_f64")
    asm.sub_imm(SP, SP, 16)
    asm.str_d(0, SP, 0)  # ln(rss/N_eff)
    asm.ldr(10, SP, 32)
    asm.scvtf_d_x(0, 10)
    asm.bl("_log_f64")  # ln(N_eff)

    asm.ldr_d(4, SP, 0)
    asm.add_imm(SP, SP, 16)
    asm.ldr(10, SP, 16)  # N_eff
    asm.ldr(11, SP, 24)  # m = p+1
    asm.scvtf_d_x(5, 10)
    asm.scvtf_d_x(6, 11)
    asm.ldr_d_lit(7, "_ur_two")
    asm.fmul_d(1, 6, 7)
    asm.fdiv_d(1, 1, 5)
    asm.fadd_d(1, 4, 1)  # aic
    asm.fmul_d(2, 6, 0)
    asm.fdiv_d(2, 2, 5)
    asm.fadd_d(2, 4, 2)  # sic

    asm.ldr_d(6, SP, 0)  # se
    asm.ldr_d(7, SP, 8)  # rss
    # rmse = sqrt(rss / (N_eff - m))
    asm.sub(12, 10, 11)
    asm.scvtf_d_x(4, 12)
    asm.fdiv_d(7, 7, 4)
    asm.fsqrt_d(7, 7)  # rmse
    asm.add_imm(SP, SP, 16)
    asm.ldr_d(0, SP, 16)  # dfgls_t
    asm.ldr_d(3, SP, 24)  # gamma
    asm.add_imm(SP, SP, 32)

    asm.ldr(9, SP, 0)
    asm.str_d_post(0, 9, 8)
    asm.str_d_post(3, 9, 8)
    asm.str_d_post(6, 9, 8)
    asm.str_d_post(1, 9, 8)
    asm.str_d_post(2, 9, 8)
    asm.str_d_post(7, 9, 8)
    asm.str(9, SP, 0)

    asm.ldr_d(5, SP, 48)
    asm.fcmp_d(1, 5)
    asm.b_cond("pl", "_m0_gls_chk_bic")
    asm.str_d(1, SP, 48)
    asm.str(28, SP, 64)
    asm.label("_m0_gls_chk_bic")
    asm.ldr_d(5, SP, 56)
    asm.fcmp_d(2, 5)
    asm.b_cond("pl", "_m0_gls_pnext")
    asm.str_d(2, SP, 56)
    asm.str(28, SP, 72)

    asm.label("_m0_gls_pnext")
    asm.add_imm(28, 28, 1)
    asm.b("_m0_gls_p")

    # Write 4 summary lag-selection indices as FP64
    asm.label("_m0_write_summary")
    asm.ldr(9, SP, 0)
    for off in (32, 40, 64, 72):
        asm.ldr(10, SP, off)
        asm.scvtf_d_x(0, 10)
        asm.str_d_post(0, 9, 8)
    asm.movz(0, 0)
    asm.b("_m0_epilog")

    asm.label("_m0_fail_pop48")
    asm.add_imm(SP, SP, 48)
    asm.b("_m0_fail")

    asm.label("_m0_fail_pop")
    asm.add_imm(SP, SP, 32)
    asm.label("_m0_fail")
    asm.movz(0, 14)

    asm.label("_m0_epilog")
    asm.add_imm(SP, SP, 80)
    asm.ldp_post(27, 28, SP, 16)
    asm.ldp_post(25, 26, SP, 16)
    asm.ldp_post(23, 24, SP, 16)
    asm.ldp_post(21, 22, SP, 16)
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ---------------------------------------------------------------------------
# Main Entrypoint `_start`
# ---------------------------------------------------------------------------
def build_coint_binary(out_path: pathlib.Path | None = None) -> dict:
    asm = Arm64Asm()

    # Reserve literals for CLI summary
    asm.add_rodata("_lbl_hdr", b"coint-silicon ARM64+NEON mode=", align=4)
    asm.add_rodata("_lbl_ticks", b" ticks=", align=4)
    asm.add_rodata("_lbl_stat0", b" stat0=", align=4)
    asm.add_rodata("_lbl_nl", b"\n", align=4)

    # ---- Entrypoint: macOS LC_MAIN passes argc in x0, argv in x1 ----
    asm.label("_start")
    asm.stp_pre(FP, LR, SP, -16)
    # Require argc >= 3 (prog, in.bin, out.bin)
    asm.cmp_imm(0, 3)
    asm.b_cond("hs", "_args_ok")
    emit_exit(asm, 1)
    asm.label("_args_ok")
    asm.ldr(19, 1, 8)  # x19 = in_path
    asm.ldr(20, 1, 16)  # x20 = out_path

    # Open & mmap input file (min_size = 64 bytes)
    asm.mov(0, 19)
    asm.movz(1, 64)
    asm.bl("_open_mmap_ro")
    asm.mov(21, 0)  # x21 = in_ptr
    asm.mov(22, 1)  # x22 = file_size

    # Validate header magic
    asm.ldr(9, 21, 0)
    asm.mov_imm64(10, IN_MAGIC)
    asm.cmp(9, 10)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 10)
    asm.label("_magic_ok")

    # Load header fields: mode(x23), T(x24), P1(x25), P2(x26), P3(x27), P4(x28)
    asm.ldr(23, 21, 8)  # mode
    asm.ldr(24, 21, 16)  # T
    asm.ldr(25, 21, 24)  # max_lag (m0) or K (m1/m2/m3)
    asm.ldr(26, 21, 32)  # det_mode (m0) or lags (m1/m2/m3)
    asm.ldr(27, 21, 40)  # unused (m0) or coint_rank (m1) or n_reps (m2) or win_len (m3)
    asm.ldr(28, 21, 48)  # seed/det_mode

    # Validate mode <= 3 and T in [8, 1_000_000]
    asm.cmp_imm(23, 3)
    asm.b_cond("ls", "_mode_ok")
    emit_exit(asm, 11)
    asm.label("_mode_ok")
    asm.cmp_imm(24, 8)
    asm.b_cond("hs", "_t_lo_ok")
    emit_exit(asm, 12)
    asm.label("_t_lo_ok")
    asm.mov_imm64(9, 1_000_000)
    asm.cmp(24, 9)
    asm.b_cond("ls", "_t_hi_ok")
    emit_exit(asm, 12)
    asm.label("_t_hi_ok")

    # Reserve 256-byte stack workspace for context/state
    # [SP+0..127]  joh_ctx (128 B)
    # [SP+128]     out_buf_ptr
    # [SP+136]     out_total_bytes
    # [SP+144]     work_ptr
    # [SP+152]     t_start_ticks
    # [SP+160]     flags_or_step (header[56])
    # [SP+168]     col_stride
    # [SP+176]     n_windows / extra
    asm.sub_imm(SP, SP, 256)
    asm.ldr(9, 21, 56)
    asm.str(9, SP, 160)

    # Dispatch per-mode validation & buffer allocation (OUTSIDE timer!)
    asm.cbz(23, "_prep_mode0")
    asm.cmp_imm(23, 1)
    asm.b_cond("eq", "_prep_mode1")
    asm.cmp_imm(23, 2)
    asm.b_cond("eq", "_prep_mode2")
    asm.b("_prep_mode3")

    # -------- Helper label: validate N input FP64 values are finite --------
    # Called inline by modes 0, 1, 3 via BL _check_finite(x0=ptr, x1=count)

    # ======================== MODE 0 PREP & EXEC ========================
    asm.label("_prep_mode0")
    # max_lag (x25) <= 12, det_mode (x26) <= 2, T > max_lag + 5
    asm.cmp_imm(25, 12)
    asm.b_cond("ls", "_m0_p_ok")
    emit_exit(asm, 12)
    asm.label("_m0_p_ok")
    asm.cmp_imm(26, 2)
    asm.b_cond("ls", "_m0_d_ok")
    emit_exit(asm, 12)
    asm.label("_m0_d_ok")
    asm.add_imm(9, 25, 6)
    asm.cmp(24, 9)
    asm.b_cond("hs", "_m0_t_ok")
    emit_exit(asm, 12)
    asm.label("_m0_t_ok")
    # Check file_size >= 64 + T * 8
    asm.lsl_imm(9, 24, 3)
    asm.add_imm(9, 9, 64)
    asm.cmp(22, 9)
    asm.b_cond("hs", "_m0_sz_ok")
    emit_exit(asm, 12)
    asm.label("_m0_sz_ok")
    # Finite check on T inputs
    asm.add_imm(0, 21, 64)
    asm.mov(1, 24)
    asm.bl("_check_finite")

    # col_stride = ((T + 3) & ~3) * 8
    asm.add_imm(9, 24, 3)
    asm.mov_imm64(10, ~3)
    asm.and_reg(9, 9, 10)
    asm.lsl_imm(9, 9, 3)
    asm.str(9, SP, 168)
    # work_size = 19 * col_stride + SMALL_SCRATCH_SIZE
    asm.movz(10, 19)
    asm.mul(10, 10, 9)
    asm.mov_imm64(11, SMALL_SCRATCH_SIZE)
    asm.add(1, 10, 11)
    emit_mmap_anon(asm, 1, 9, err_code=6)
    asm.str(9, SP, 144)

    # out_bytes = 64 + (12 * (max_lag + 1) + 4) * 8
    asm.add_imm(9, 25, 1)
    asm.movz(10, 12)
    asm.mul(9, 9, 10)
    asm.add_imm(9, 9, 4)
    asm.lsl_imm(9, 9, 3)
    asm.add_imm(9, 9, 64)
    asm.str(9, SP, 136)
    emit_mmap_anon(asm, 9, 10, err_code=6)
    asm.str(10, SP, 128)

    # Start compute-only timer
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, SP, 152)

    asm.add_imm(0, 21, 64)  # y_ptr
    asm.mov(1, 24)  # T
    asm.mov(2, 25)  # max_lag
    asm.mov(3, 26)  # det_mode
    asm.ldr(4, SP, 144)  # work_ptr
    asm.ldr(5, SP, 168)  # col_stride
    asm.ldr(6, SP, 128)
    asm.add_imm(6, 6, 64)  # out_payload_ptr
    asm.bl("_run_mode0")
    asm.cbz(0, "_m0_done")
    asm.movz(16, 1)  # exit(x0)
    asm.svc(0x80)

    asm.label("_m0_done")
    asm.isb()
    asm.mrs_cntvct(10)
    asm.ldr(9, SP, 152)
    asm.sub(10, 10, 9)  # elapsed_ticks
    asm.mrs_cntfrq(11)

    asm.ldr(12, SP, 128)  # out_buf
    asm.mov_imm64(13, OUT_MAGIC)
    asm.str(13, 12, 0)
    asm.str(23, 12, 8)  # mode=0
    asm.str(10, 12, 16)  # ticks
    asm.str(11, 12, 24)  # cntfrq
    asm.add_imm(13, 25, 1)
    asm.str(13, 12, 32)  # dim0 = max_lag + 1
    asm.str(26, 12, 40)  # dim1 = det_mode
    asm.str(24, 12, 48)  # dim2 = T
    asm.movz(13, 0)
    asm.str(13, 12, 56)  # status = 0
    asm.b("_finish_and_write")

    # ======================== MODE 1 PREP & EXEC (Johansen + VECM) ========================
    asm.label("_prep_mode1")
    # K in [2, 8], lags in [1, 8], coint_rank in [1, K], det_mode in [0, 1]
    asm.cmp_imm(25, 2)
    asm.b_cond("hs", "_m1_klo")
    emit_exit(asm, 12)
    asm.label("_m1_klo")
    asm.cmp_imm(25, 8)
    asm.b_cond("ls", "_m1_khi")
    emit_exit(asm, 12)
    asm.label("_m1_khi")
    asm.cmp_imm(26, 1)
    asm.b_cond("hs", "_m1_llo")
    emit_exit(asm, 12)
    asm.label("_m1_llo")
    asm.cmp_imm(26, 8)
    asm.b_cond("ls", "_m1_lhi")
    emit_exit(asm, 12)
    asm.label("_m1_lhi")
    asm.cmp_imm(27, 1)
    asm.b_cond("hs", "_m1_rlo")
    emit_exit(asm, 12)
    asm.label("_m1_rlo")
    asm.cmp(27, 25)
    asm.b_cond("ls", "_m1_rhi")
    emit_exit(asm, 12)
    asm.label("_m1_rhi")
    asm.cmp_imm(28, 1)
    asm.b_cond("ls", "_m1_dok")
    emit_exit(asm, 12)
    asm.label("_m1_dok")

    # M2 = K*(lags-1) + det_mode <= 64, and T_eff - M2 >= 2*K (i.e. T >= M2 + 2*K + lags)
    asm.sub_imm(9, 26, 1)
    asm.mul(9, 25, 9)
    asm.add(9, 9, 28)  # M2
    asm.cmp_imm(9, 64)
    asm.b_cond("ls", "_m1_m2ok")
    emit_exit(asm, 12)
    asm.label("_m1_m2ok")
    asm.add(10, 9, 25, shift_lsl=1)  # M2 + 2*K
    asm.add(10, 10, 26)  # M2 + 2*K + lags
    asm.cmp(24, 10)
    asm.b_cond("hs", "_m1_tok")
    emit_exit(asm, 12)
    asm.label("_m1_tok")

    # Validate file_size >= 64 + T*K*8 and finite inputs
    asm.mul(10, 24, 25)
    asm.lsl_imm(11, 10, 3)
    asm.add_imm(11, 11, 64)
    asm.cmp(22, 11)
    asm.b_cond("hs", "_m1_szok")
    emit_exit(asm, 12)
    asm.label("_m1_szok")
    asm.add_imm(0, 21, 64)
    asm.mov(1, 10)
    asm.bl("_check_finite")

    # Allocate workspace: (5*K + max(M2,1)) * col_stride + SMALL_SCRATCH_SIZE
    asm.add_imm(11, 24, 3)
    asm.mov_imm64(12, ~3)
    asm.and_reg(11, 11, 12)
    asm.lsl_imm(11, 11, 3)  # col_stride
    asm.str(11, SP, 168)

    asm.sub_imm(9, 26, 1)
    asm.mul(9, 25, 9)
    asm.add(9, 9, 28)  # M2
    asm.add_imm(10, 9, 1)  # M2 + 1 safe
    asm.movz(12, 5)
    asm.madd(10, 25, 12, 10)  # 5*K + M2 + 1 cols
    asm.mul(1, 10, 11)
    asm.mov_imm64(12, SMALL_SCRATCH_SIZE)
    asm.add(1, 1, 12)
    emit_mmap_anon(asm, 1, 12, err_code=6)
    asm.str(12, SP, 144)

    # out_floats = 3*K + 2*K*K + 2*K*r + K*M2 + 1 + T_eff*r
    asm.sub_imm(9, 26, 1)
    asm.mul(9, 25, 9)
    asm.add(9, 9, 28)  # M2
    asm.mul(10, 25, 25)  # K*K
    asm.lsl_imm(10, 10, 1)  # 2*K*K
    asm.add(10, 10, 25)
    asm.add(10, 10, 25, shift_lsl=1)  # + 3*K
    asm.mul(11, 25, 27)  # K*r
    asm.add(10, 10, 11, shift_lsl=1)  # + 2*K*r
    asm.mul(11, 25, 9)  # K*M2
    asm.add(10, 10, 11)
    asm.sub(11, 24, 26)  # T_eff
    asm.mul(11, 11, 27)  # T_eff*r
    asm.add(10, 10, 11)
    asm.add_imm(10, 10, 1)
    asm.lsl_imm(10, 10, 3)
    asm.add_imm(10, 10, 64)
    asm.str(10, SP, 136)
    emit_mmap_anon(asm, 10, 13, err_code=6)
    asm.str(13, SP, 128)

    # Populate joh_ctx at SP+0..127
    asm.add_imm(9, 21, 64)
    asm.str(9, SP, 0)  # Y_ptr
    asm.str(24, SP, 8)  # T
    asm.str(25, SP, 16)  # K
    asm.str(26, SP, 24)  # lags
    asm.str(28, SP, 32)  # det_mode
    asm.movz(9, 1)
    asm.str(9, SP, 40)  # full_vecm = 1
    asm.str(27, SP, 48)  # coint_rank
    asm.ldr(11, SP, 168)  # col_stride
    asm.str(11, SP, 56)

    asm.ldr(12, SP, 144)  # work_ptr
    asm.mul(13, 25, 11)  # K * col_stride
    asm.str(12, SP, 64)  # Z0
    asm.add(12, 12, 13)
    asm.str(12, SP, 72)  # Z1
    asm.add(12, 12, 13)
    asm.str(12, SP, 88)  # R0
    asm.add(12, 12, 13)
    asm.str(12, SP, 96)  # R1
    asm.add(12, 12, 13)
    asm.str(12, SP, 104)  # D
    asm.add(12, 12, 13)
    asm.str(12, SP, 80)  # Z2
    asm.sub_imm(9, 26, 1)
    asm.mul(9, 25, 9)
    asm.add(9, 9, 28)
    asm.add_imm(9, 9, 1)
    asm.mul(9, 9, 11)
    asm.add(12, 12, 9)
    asm.str(12, SP, 112)  # small_ptr
    asm.ldr(13, SP, 128)
    asm.add_imm(13, 13, 64)
    asm.str(13, SP, 120)  # out_payload_ptr

    # Timed compute
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, SP, 152)

    asm.add_imm(0, SP, 0)
    asm.bl("_johansen_core")
    asm.cbz(0, "_m1_done")
    asm.movz(16, 1)
    asm.svc(0x80)

    asm.label("_m1_done")
    asm.isb()
    asm.mrs_cntvct(10)
    asm.ldr(9, SP, 152)
    asm.sub(10, 10, 9)
    asm.mrs_cntfrq(11)

    asm.ldr(12, SP, 128)
    asm.mov_imm64(13, OUT_MAGIC)
    asm.str(13, 12, 0)
    asm.str(23, 12, 8)
    asm.str(10, 12, 16)
    asm.str(11, 12, 24)
    asm.str(25, 12, 32)  # dim0 = K
    asm.str(27, 12, 40)  # dim1 = coint_rank
    asm.str(26, 12, 48)  # dim2 = lags
    asm.movz(13, 0)
    asm.str(13, 12, 56)
    asm.b("_finish_and_write")

    # ======================== MODE 2 PREP & EXEC (Monte Carlo Sweep) ========================
    asm.label("_prep_mode2")
    # K in [1, 6], lags in [1, 4], n_reps in [1, 1_000_000], det_mode in [0, 1]
    asm.cmp_imm(25, 1)
    asm.b_cond("hs", "_m2_klo")
    emit_exit(asm, 12)
    asm.label("_m2_klo")
    asm.cmp_imm(25, 6)
    asm.b_cond("ls", "_m2_khi")
    emit_exit(asm, 12)
    asm.label("_m2_khi")
    asm.cmp_imm(26, 1)
    asm.b_cond("hs", "_m2_llo")
    emit_exit(asm, 12)
    asm.label("_m2_llo")
    asm.cmp_imm(26, 4)
    asm.b_cond("ls", "_m2_lhi")
    emit_exit(asm, 12)
    asm.label("_m2_lhi")
    asm.cmp_imm(27, 1)
    asm.b_cond("hs", "_m2_nlo")
    emit_exit(asm, 12)
    asm.label("_m2_nlo")
    asm.mov_imm64(9, 1_000_000)
    asm.cmp(27, 9)
    asm.b_cond("ls", "_m2_nhi")
    emit_exit(asm, 12)
    asm.label("_m2_nhi")
    asm.cmp_imm(28, 1)
    asm.b_cond("ls", "_m2_dok")
    emit_exit(asm, 12)
    asm.label("_m2_dok")

    # Enforce T_eff - M2 >= 2*K (i.e. T >= M2 + 2*K + lags), where M2 = K*(lags-1) + det_mode
    asm.sub_imm(9, 26, 1)
    asm.mul(9, 25, 9)
    asm.add(9, 9, 28)  # M2
    asm.add(9, 9, 25, shift_lsl=1)  # M2 + 2*K
    asm.add(9, 9, 26)  # M2 + 2*K + lags
    asm.cmp(24, 9)
    asm.b_cond("hs", "_m2_tok")
    emit_exit(asm, 12)
    asm.label("_m2_tok")

    # col_stride = ((T + 3) & ~3) * 8
    asm.add_imm(11, 24, 3)
    asm.mov_imm64(12, ~3)
    asm.and_reg(11, 11, 12)
    asm.lsl_imm(11, 11, 3)
    asm.str(11, SP, 168)

    # Workspace: Y_sim (T*K*8 rounded up to 64) + (5*K + M2 + 1)*S + 19*S (if K==1) + SMALL_SCRATCH_SIZE
    asm.mul(9, 24, 25)
    asm.lsl_imm(9, 9, 3)
    asm.add_imm(9, 9, 63)
    asm.mov_imm64(10, ~63)
    asm.and_reg(9, 9, 10)
    asm.str(9, SP, 176)  # y_sim_bytes

    asm.movz(10, 64)  # plenty of columns for both K>=2 (<=37 cols) and K==1 (<=19 cols)
    asm.mul(10, 10, 11)
    asm.add(1, 9, 10)
    asm.mov_imm64(12, SMALL_SCRATCH_SIZE)
    asm.add(1, 1, 12)
    emit_mmap_anon(asm, 1, 12, err_code=6)
    asm.str(12, SP, 144)

    # out_bytes: if K >= 2: 64 + n_reps * 2 * K * 8; if K == 1: 64 + n_reps * 8
    asm.cmp_imm(25, 1)
    asm.b_cond("eq", "_m2_out_k1")
    asm.mul(9, 27, 25)
    asm.lsl_imm(9, 9, 4)  # * 2 * 8
    asm.add_imm(9, 9, 64)
    asm.b("_m2_alloc_out")
    asm.label("_m2_out_k1")
    asm.lsl_imm(9, 27, 3)
    asm.add_imm(9, 9, 64)
    asm.label("_m2_alloc_out")
    asm.str(9, SP, 136)
    emit_mmap_anon(asm, 9, 13, err_code=6)
    asm.str(13, SP, 128)

    # Set up joh_ctx pointers for Mode 2
    asm.ldr(12, SP, 144)  # Y_sim at work_ptr + 0
    asm.str(12, SP, 0)
    asm.str(24, SP, 8)  # T
    asm.str(25, SP, 16)  # K
    asm.str(26, SP, 24)  # lags
    asm.str(28, SP, 32)  # det_mode
    asm.movz(9, 0)
    asm.str(9, SP, 40)  # full_vecm = 0
    asm.movz(9, 1)
    asm.str(9, SP, 48)
    asm.ldr(11, SP, 168)
    asm.str(11, SP, 56)  # col_stride

    asm.ldr(9, SP, 176)  # y_sim_bytes
    asm.add(12, 12, 9)  # base for columns
    asm.mul(13, 25, 11)  # K * col_stride
    asm.str(12, SP, 64)  # Z0
    asm.add(12, 12, 13)
    asm.str(12, SP, 72)  # Z1
    asm.add(12, 12, 13)
    asm.str(12, SP, 88)  # R0
    asm.add(12, 12, 13)
    asm.str(12, SP, 96)  # R1
    asm.add(12, 12, 13)
    asm.str(12, SP, 104)  # D
    asm.add(12, 12, 13)
    asm.str(12, SP, 80)  # Z2
    asm.ldr(12, SP, 144)
    asm.ldr(9, SP, 176)
    asm.add(12, 12, 9)
    asm.movz(10, 64)
    asm.mul(10, 10, 11)
    asm.add(12, 12, 10)
    asm.str(12, SP, 112)  # small_ptr

    # Seed xoshiro256** from header[56] (saved at SP+160; default if 0 -> 0x20261224)
    asm.ldr(1, SP, 160)
    asm.cbnz(1, "_m2_seed_nz")
    asm.mov_imm64(1, 0x20261224C01D5111)
    asm.label("_m2_seed_nz")
    _add_offset(asm, 0, 12, OFF_RNG)
    asm.bl("_rng_seed")

    # Timed Monte Carlo Sweep!
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, SP, 152)

    # Store output cursor at [SP+192] and replication counter at [SP+184] (x20 holds out_path)
    asm.ldr(19, SP, 128)
    asm.add_imm(19, 19, 64)
    asm.str(19, SP, 192)
    asm.movz(9, 0)
    asm.str(9, SP, 184)

    asm.label("_m2_rep_loop")
    asm.ldr(9, SP, 184)
    asm.cmp(9, 27)
    asm.b_cond("hs", "_m2_done")

    # Generate T * K standard normal innovations into Y_sim via register-hot _fill_randn_buf!
    asm.ldr(12, SP, 112)  # small_ptr
    _add_offset(asm, 0, 12, OFF_RNG)
    asm.ldr(1, SP, 0)  # Y_sim
    asm.mul(2, 24, 25)  # total = T * K
    asm.bl("_fill_randn_buf")

    # Cumulative sum along rows t = 1..T-1 (pointer-stepped NEON fadd.2d, zero inner mul!)
    asm.ldr(10, SP, 0)  # Y_sim
    asm.lsl_imm(11, 25, 3)  # row_bytes = K * 8
    asm.mov(12, 10)  # prev_row
    asm.add(13, 10, 11)  # cur_row
    asm.sub_imm(3, 24, 1)  # countdown T - 1
    asm.label("_m2_cs_t")
    asm.mov(4, 12)  # prev_p
    asm.mov(5, 13)  # cur_p
    asm.mov(6, 25)  # rem_c = K
    asm.label("_m2_cs_c2")
    asm.cmp_imm(6, 2)
    asm.b_cond("lo", "_m2_cs_c1")
    asm.ldr_q_post(0, 4, 16)
    asm.ldr_q(1, 5, 0)
    asm.fadd_2d(0, 0, 1)
    asm.str_q_post(0, 5, 16)
    asm.sub_imm(6, 6, 2)
    asm.b("_m2_cs_c2")
    asm.label("_m2_cs_c1")
    asm.cbz(6, "_m2_cs_tnext")
    asm.ldr_d(0, 4, 0)
    asm.ldr_d(1, 5, 0)
    asm.fadd_d(0, 0, 1)
    asm.str_d(0, 5, 0)
    asm.label("_m2_cs_tnext")
    asm.mov(12, 13)
    asm.add(13, 13, 11)
    asm.subs_imm(3, 3, 1)
    asm.b_cond("ne", "_m2_cs_t")

    asm.label("_m2_eval_rep")
    asm.cmp_imm(25, 1)
    asm.b_cond("eq", "_m2_eval_adf")

    # K >= 2: run _johansen_core (full_vecm = 0) and append [trace[0..K-1], maxeig[0..K-1]]
    asm.add_imm(0, SP, 0)
    asm.bl("_johansen_core")
    asm.cbz(0, "_m2_joh_ok")
    asm.movz(16, 1)
    asm.svc(0x80)
    asm.label("_m2_joh_ok")
    asm.ldr(12, SP, 112)  # small_ptr
    asm.ldr(13, SP, 192)  # out_cursor
    asm.mov(0, 13)
    _add_offset(asm, 1, 12, OFF_TR)
    asm.mov(2, 25)
    asm.bl("_copy_f64_neon")
    asm.add(13, 13, 25, shift_lsl=3)
    asm.mov(0, 13)
    _add_offset(asm, 1, 12, OFF_MX)
    asm.mov(2, 25)
    asm.bl("_copy_f64_neon")
    asm.add(13, 13, 25, shift_lsl=3)
    asm.str(13, SP, 192)
    asm.b("_m2_rep_next")

    # K == 1: run single-lag ADF (p = lags - 1, det_mode = x28) via _ols_unit_root
    asm.label("_m2_eval_adf")
    asm.ldr(10, SP, 0)  # y = Y_sim
    asm.ldr(11, SP, 64)  # dy_ptr
    asm.ldr(12, SP, 168)  # col_stride
    asm.mov(4, 10)  # src_y
    asm.mov(5, 11)  # dst_dy
    asm.sub_imm(9, 24, 1)  # T - 1
    asm.subs_imm(9, 9, 2)
    asm.b_cond("lo", "_m2_adf_dy_tail_fix")
    asm.label("_m2_adf_dy2")
    asm.ldur_q(1, 4, 8)  # y[t+1..t+2]
    asm.ldr_q_post(0, 4, 16)  # y[t..t+1]
    asm.fsub_2d(0, 1, 0)
    asm.str_q_post(0, 5, 16)
    asm.subs_imm(9, 9, 2)
    asm.b_cond("hs", "_m2_adf_dy2")
    asm.label("_m2_adf_dy_tail_fix")
    asm.add_imm(9, 9, 2)
    asm.cbz(9, "_m2_adf_buildx")
    asm.ldr_d(0, 4, 0)
    asm.ldr_d(1, 4, 8)
    asm.fsub_d(1, 1, 0)
    asm.str_d(1, 5, 0)

    asm.label("_m2_adf_buildx")
    asm.sub_imm(13, 26, 1)  # p = lags - 1
    asm.sub_imm(14, 24, 1)
    asm.sub(14, 14, 13)  # n_eff = T - 1 - p
    asm.ldr(15, SP, 80)  # X_base = Z2_ptr (has plenty of cols)
    # Col 0: y[p..T-2]
    asm.mov(0, 15)
    asm.add(1, 10, 13, shift_lsl=3)
    asm.mov(2, 14)
    asm.bl("_copy_f64_neon")
    # Cols 1..p: dy[p-j..T-2-j]
    asm.movz(4, 1)
    asm.label("_m2_adf_xlag")
    asm.cmp(4, 13)
    asm.b_cond("hi", "_m2_adf_xdet")
    asm.mul(6, 4, 12)
    asm.add(0, 15, 6)
    asm.sub(7, 13, 4)
    asm.add(1, 11, 7, shift_lsl=3)
    asm.mov(2, 14)
    asm.bl("_copy_f64_neon")
    asm.add_imm(4, 4, 1)
    asm.b("_m2_adf_xlag")
    asm.label("_m2_adf_xdet")
    asm.add_imm(4, 13, 1)  # m = p + 1
    asm.cbz(28, "_m2_adf_call")
    asm.mul(6, 4, 12)
    asm.add(7, 15, 6)
    asm.fmov_d_imm(0, 0x70)  # 1.0
    asm.dup_2d_elem0(0, 0)
    asm.mov(5, 14)
    asm.subs_imm(5, 5, 4)
    asm.b_cond("lo", "_m2_adf_ctail_fix")
    asm.label("_m2_adf_cvec")
    asm.stp_q_post(0, 0, 7, 32)
    asm.subs_imm(5, 5, 4)
    asm.b_cond("hs", "_m2_adf_cvec")
    asm.label("_m2_adf_ctail_fix")
    asm.add_imm(5, 5, 4)
    asm.cbz(5, "_m2_adf_cdone")
    asm.label("_m2_adf_c")
    asm.str_d_post(0, 7, 8)
    asm.subs_imm(5, 5, 1)
    asm.b_cond("ne", "_m2_adf_c")
    asm.label("_m2_adf_cdone")
    asm.add_imm(4, 4, 1)
    asm.label("_m2_adf_call")
    asm.mov(0, 15)
    asm.add(1, 11, 13, shift_lsl=3)
    asm.mov(2, 14)
    asm.mov(3, 12)
    asm.ldr(5, SP, 72)  # res_buf
    asm.ldr(6, SP, 112)  # small_ptr
    asm.bl("_ols_unit_root")
    asm.cbz(0, "_m2_adf_ok")
    emit_exit(asm, 14)
    asm.label("_m2_adf_ok")
    asm.ldr(13, SP, 192)
    asm.str_d_post(0, 13, 8)  # store adf t_stat
    asm.str(13, SP, 192)

    asm.label("_m2_rep_next")
    asm.ldr(9, SP, 184)
    asm.add_imm(9, 9, 1)
    asm.str(9, SP, 184)
    asm.b("_m2_rep_loop")

    asm.label("_m2_done")
    asm.isb()
    asm.mrs_cntvct(10)
    asm.ldr(9, SP, 152)
    asm.sub(10, 10, 9)
    asm.mrs_cntfrq(11)

    asm.ldr(12, SP, 128)
    asm.mov_imm64(13, OUT_MAGIC)
    asm.str(13, 12, 0)
    asm.str(23, 12, 8)
    asm.str(10, 12, 16)
    asm.str(11, 12, 24)
    asm.str(25, 12, 32)  # dim0 = K
    asm.str(27, 12, 40)  # dim1 = n_reps
    asm.str(26, 12, 48)  # dim2 = lags
    asm.movz(13, 0)
    asm.str(13, 12, 56)
    asm.b("_finish_and_write")

    # ======================== MODE 3 PREP & EXEC (Rolling-Window Johansen) ========================
    asm.label("_prep_mode3")
    # K in [2, 8], lags in [1, 8], win_len in [12, T], det_mode in [0, 1], win_step >= 1
    asm.cmp_imm(25, 2)
    asm.b_cond("hs", "_m3_klo")
    emit_exit(asm, 12)
    asm.label("_m3_klo")
    asm.cmp_imm(25, 8)
    asm.b_cond("ls", "_m3_khi")
    emit_exit(asm, 12)
    asm.label("_m3_khi")
    asm.cmp_imm(26, 1)
    asm.b_cond("hs", "_m3_llo")
    emit_exit(asm, 12)
    asm.label("_m3_llo")
    asm.cmp_imm(26, 8)
    asm.b_cond("ls", "_m3_lhi")
    emit_exit(asm, 12)
    asm.label("_m3_lhi")
    asm.cmp_imm(28, 1)
    asm.b_cond("ls", "_m3_dok")
    emit_exit(asm, 12)
    asm.label("_m3_dok")
    asm.ldr(9, SP, 160)  # win_step
    asm.cmp_imm(9, 1)
    asm.b_cond("hs", "_m3_sok")
    emit_exit(asm, 12)
    asm.label("_m3_sok")
    # win_len <= T and win_len - lags - M2 >= 2*K (i.e. win_len >= M2 + 2*K + lags)
    asm.cmp(27, 24)
    asm.b_cond("ls", "_m3_wle")
    emit_exit(asm, 12)
    asm.label("_m3_wle")
    asm.sub_imm(9, 26, 1)
    asm.mul(9, 25, 9)
    asm.add(9, 9, 28)  # M2
    asm.cmp_imm(9, 64)
    asm.b_cond("ls", "_m3_m2ok")
    emit_exit(asm, 12)
    asm.label("_m3_m2ok")
    asm.add(10, 9, 25, shift_lsl=1)  # M2 + 2*K
    asm.add(10, 10, 26)  # M2 + 2*K + lags
    asm.cmp(27, 10)
    asm.b_cond("hs", "_m3_wok")
    emit_exit(asm, 12)
    asm.label("_m3_wok")

    # Check file_size and finite inputs
    asm.mul(10, 24, 25)
    asm.lsl_imm(11, 10, 3)
    asm.add_imm(11, 11, 64)
    asm.cmp(22, 11)
    asm.b_cond("hs", "_m3_szok")
    emit_exit(asm, 12)
    asm.label("_m3_szok")
    asm.add_imm(0, 21, 64)
    asm.mov(1, 10)
    asm.bl("_check_finite")

    # n_windows = (T - win_len) / win_step + 1
    asm.sub(9, 24, 27)
    asm.ldr(10, SP, 160)
    asm.udiv(9, 9, 10)
    asm.add_imm(9, 9, 1)
    asm.str(9, SP, 176)  # n_windows

    # col_stride based on win_len
    asm.add_imm(11, 27, 3)
    asm.mov_imm64(12, ~3)
    asm.and_reg(11, 11, 12)
    asm.lsl_imm(11, 11, 3)
    asm.str(11, SP, 168)

    # Workspace for one window
    asm.sub_imm(9, 26, 1)
    asm.mul(9, 25, 9)
    asm.add(9, 9, 28)
    asm.add_imm(10, 9, 1)
    asm.movz(12, 5)
    asm.madd(10, 25, 12, 10)
    asm.mul(1, 10, 11)
    asm.mov_imm64(12, SMALL_SCRATCH_SIZE)
    asm.add(1, 1, 12)
    emit_mmap_anon(asm, 1, 12, err_code=6)
    asm.str(12, SP, 144)

    # out_bytes = 64 + n_windows * 3 * K * 8
    asm.ldr(9, SP, 176)
    asm.mul(9, 9, 25)
    asm.movz(10, 24)
    asm.mul(9, 9, 10)
    asm.add_imm(9, 9, 64)
    asm.str(9, SP, 136)
    emit_mmap_anon(asm, 9, 13, err_code=6)
    asm.str(13, SP, 128)

    # Populate joh_ctx (Y_ptr updated per window!)
    asm.str(27, SP, 8)  # T_win = win_len
    asm.str(25, SP, 16)  # K
    asm.str(26, SP, 24)  # lags
    asm.str(28, SP, 32)  # det_mode
    asm.movz(9, 0)
    asm.str(9, SP, 40)  # full_vecm = 0
    asm.movz(9, 1)
    asm.str(9, SP, 48)
    asm.ldr(11, SP, 168)
    asm.str(11, SP, 56)

    asm.ldr(12, SP, 144)
    asm.mul(13, 25, 11)
    asm.str(12, SP, 64)  # Z0
    asm.add(12, 12, 13)
    asm.str(12, SP, 72)  # Z1
    asm.add(12, 12, 13)
    asm.str(12, SP, 88)  # R0
    asm.add(12, 12, 13)
    asm.str(12, SP, 96)  # R1
    asm.add(12, 12, 13)
    asm.str(12, SP, 104)  # D
    asm.add(12, 12, 13)
    asm.str(12, SP, 80)  # Z2
    asm.sub_imm(9, 26, 1)
    asm.mul(9, 25, 9)
    asm.add(9, 9, 28)
    asm.add_imm(9, 9, 1)
    asm.mul(9, 9, 11)
    asm.add(12, 12, 9)
    asm.str(12, SP, 112)  # small_ptr

    # Timed rolling sweep
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str(9, SP, 152)

    asm.ldr(13, SP, 128)
    asm.add_imm(13, 13, 64)
    asm.str(13, SP, 192)  # out_cursor
    asm.movz(9, 0)
    asm.str(9, SP, 184)  # w = 0

    asm.label("_m3_w_loop")
    asm.ldr(9, SP, 184)
    asm.ldr(10, SP, 176)  # n_windows
    asm.cmp(9, 10)
    asm.b_cond("hs", "_m3_done")

    # Y_win = in_ptr + 64 + (w * win_step * K) * 8
    asm.ldr(11, SP, 160)  # win_step
    asm.mul(11, 9, 11)  # start_row
    asm.mul(11, 11, 25)  # start_elem
    asm.add_imm(12, 21, 64)
    asm.add(12, 12, 11, shift_lsl=3)
    asm.str(12, SP, 0)

    asm.add_imm(0, SP, 0)
    asm.bl("_johansen_core")
    asm.cbz(0, "_m3_joh_ok")
    asm.movz(16, 1)
    asm.svc(0x80)
    asm.label("_m3_joh_ok")

    asm.ldr(12, SP, 112)  # small_ptr
    asm.ldr(13, SP, 192)  # out_cursor
    for off in (OFF_EIG, OFF_TR, OFF_MX):
        asm.mov(0, 13)
        _add_offset(asm, 1, 12, off)
        asm.mov(2, 25)
        asm.bl("_copy_f64_neon")
        asm.add(13, 13, 25, shift_lsl=3)
    asm.str(13, SP, 192)

    asm.ldr(9, SP, 184)
    asm.add_imm(9, 9, 1)
    asm.str(9, SP, 184)
    asm.b("_m3_w_loop")

    asm.label("_m3_done")
    asm.isb()
    asm.mrs_cntvct(10)
    asm.ldr(9, SP, 152)
    asm.sub(10, 10, 9)
    asm.mrs_cntfrq(11)

    asm.ldr(12, SP, 128)
    asm.mov_imm64(13, OUT_MAGIC)
    asm.str(13, 12, 0)
    asm.str(23, 12, 8)
    asm.str(10, 12, 16)
    asm.str(11, 12, 24)
    asm.str(25, 12, 32)  # dim0 = K
    asm.ldr(13, SP, 176)
    asm.str(13, 12, 40)  # dim1 = n_windows
    asm.str(26, 12, 48)  # dim2 = lags
    asm.movz(13, 0)
    asm.str(13, 12, 56)

    # ======================== WRITE OUTPUT & PRINT SUMMARY ========================
    asm.label("_finish_and_write")
    asm.mov(0, 20)  # out_path
    asm.ldr(1, SP, 128)  # out_buf
    asm.ldr(2, SP, 136)  # out_bytes
    asm.bl("_write_file")

    # Print brief one-line status using hardened safe printer
    emit_write_literal(asm, "_msg_m", b"coint_arm64 mode=")
    asm.mov(0, 23)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_t", b" ticks=")
    asm.ldr(12, SP, 128)
    asm.ldr(0, 12, 16)
    asm.bl("_print_u64")
    emit_write_literal(asm, "_msg_s", b" stat0=")
    asm.ldr(12, SP, 128)
    asm.ldr_d(0, 12, 64)
    asm.bl("_print_f64_safe")
    emit_write_literal(asm, "_msg_nl", b"\n")

    asm.add_imm(SP, SP, 256)
    asm.ldp_post(FP, LR, SP, 16)
    emit_exit(asm, 0)

    # ---------------- Finite-Input Validator Subroutine ----------------
    asm.label("_check_finite")
    # x0 = ptr, x1 = count; exits with code 13 if any FP64 is NaN or Inf
    asm.mov_imm64(9, 0x7FF0000000000000)
    asm.label("_cf_loop")
    asm.cbz(1, "_cf_ok")
    asm.ldr(10, 0, 0)
    asm.add_imm(0, 0, 8)
    asm.and_reg(10, 10, 9)
    asm.cmp(10, 9)
    asm.b_cond("ne", "_cf_next")
    emit_exit(asm, 13)
    asm.label("_cf_next")
    asm.sub_imm(1, 1, 1)
    asm.b("_cf_loop")
    asm.label("_cf_ok")
    asm.ret()

    # ---------------- Emit All Subroutines ----------------
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_u64_subroutine(asm)
    emit_print_f64_safe(asm)
    emit_log_f64(asm)
    emit_dot_neon(asm)
    emit_axpy_neon(asm)
    emit_copy_f64_neon(asm)
    emit_chol_decomp(asm)
    emit_chol_solve_vec(asm)
    emit_chol_inv_lower(asm)
    emit_lu_inv_general(asm)
    emit_jacobi_sym_eig(asm)
    emit_rng_subroutines(asm)
    emit_ols_unit_root(asm)
    emit_johansen_core(asm)
    emit_mode0_unit_root(asm)

    machine_bytes, code_len = asm.assemble()
    target = out_path or (ROOT / "dist" / "coint_arm64")
    return emit_macho_arm64(machine_bytes, code_len, target, identifier="coint_arm64")


if __name__ == "__main__":
    info = build_coint_binary()
    print(json.dumps(info, indent=2))

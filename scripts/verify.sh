#!/usr/bin/env bash
# 6-Gate Local CI Verification Pipeline for coint-silicon
# Works identically on local developer machines and external Apple Silicon clones.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Select Python 3.11+ with numpy/statsmodels/pytest
PYTHON=""
for cand in "${PYTHON_BIN:-}" /usr/local/bin/python3.13 "$(command -v python3 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
        if "$cand" -c "import numpy, statsmodels, pandas, matplotlib, pytest" 2>/dev/null; then
            PYTHON="$cand"
            break
        fi
    fi
done
if [[ -z "$PYTHON" ]]; then
    echo "ERROR: No Python 3.11+ found with numpy, statsmodels, pandas, matplotlib, pytest." >&2
    exit 1
fi
echo "Using Python: $PYTHON ($("$PYTHON" --version))"

echo "=== Gate 1/6: Read-Only Pinned Data Manifest SHA-256 Verification ==="
"$PYTHON" scripts/fetch_data.py --verify

echo "=== Gate 2/6: Raw ARM64+NEON Binary Rebuild, Size, Symbols & Codesign ==="
"$PYTHON" silicon/build_coint.py
SIZE=$(stat -f%z dist/coint_arm64)
echo "Binary size: ${SIZE} bytes (cap: 65536)"
if (( SIZE > 65536 )); then
    echo "FAIL: dist/coint_arm64 exceeds 65,536 B cap" >&2
    exit 1
fi
NM_OUT=$(nm -u dist/coint_arm64)
if [[ -n "$NM_OUT" ]]; then
    echo "FAIL: non-empty nm -u output: $NM_OUT" >&2
    exit 1
fi
codesign -vvv dist/coint_arm64

echo "=== Gate 3/6: Compile Matched Scalar-C and NEON-Intrinsics C Baselines ==="
mkdir -p build
clang -O3 -mcpu=native -fno-vectorize -fno-slp-vectorize -Wall -Wextra baselines/c/coint_c.c -lm -o build/coint_c
clang -O3 -mcpu=native -Wall -Wextra baselines/c/coint_c_simd.c -lm -o build/coint_c_simd

echo "=== Gate 4/6: Binary Hygiene, REG-31 Scan, Zero-Leak, Parity & Safety Tests ==="
"$PYTHON" -m pytest -v tests/test_binary_hygiene.py tests/test_parity.py

echo "=== Gate 5/6: Benchmark Artifact, Valid PNG Check & Ruff Lint ==="
test -s data/benchmark_results.json
test -s assets/coint_benchmark.png
test -s assets/header.jpg
"$PYTHON" -c '
import pathlib, struct
p = pathlib.Path("assets/coint_benchmark.png").read_bytes()
assert p[:8] == b"\x89PNG\r\n\x1a\n", "coint_benchmark.png missing PNG signature"
w, h = struct.unpack(">II", p[16:24])
assert w >= 1200 and h >= 600, f"Unexpected figure size {w}x{h}"
print(f"OK   assets/coint_benchmark.png ({w}x{h} PNG, {len(p):,} bytes)")
'
if command -v ruff >/dev/null 2>&1; then
    ruff check silicon/ scripts/ tests/
elif command -v uvx >/dev/null 2>&1; then
    uvx ruff check silicon/ scripts/ tests/
else
    echo "FAIL: neither ruff nor uvx found on PATH (lint gate cannot be skipped)" >&2
    exit 1
fi

echo "=== Gate 6/6: Zero Hosted Workflows & Cost Guard ==="
if [[ -d .github/workflows ]] && [[ -n "$(ls -A .github/workflows 2>/dev/null)" ]]; then
    echo "FAIL: .github/workflows must be empty (local CI policy)" >&2
    exit 1
fi
if [[ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" .
fi

echo "=== ALL 6 GATES PASSED ==="

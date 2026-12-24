"""Binary hygiene, disassembly REG-31/SP guard, codesign, and zero-leak tests."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BIN_ARM64 = ROOT / "dist" / "coint_arm64"

TEXT_SUFFIXES = {".py", ".c", ".h", ".md", ".toml", ".json", ".sh", ".do"}
LEAK_PATTERN = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+|@gmail\.com")

# Allowed instructions referencing `sp`:
#   - stack frame ops: `sub sp, sp, #imm` / `add sp, sp, #imm`
#   - stack memory ops: `ldr/str/ldp/stp/ldur/stur ... [sp...]`
#   - address-of-stack-slot: `add xN, sp, #imm` or `mov xN, sp` (which is `add xN, sp, #0`)
ALLOWED_SP_RE = re.compile(
    r"^\s*[0-9a-f]+\s+[0-9a-f]+\s+"
    r"(?:"
    r"(?:sub|add)\s+sp,\s+sp,\s+#0x[0-9a-f]+"
    r"|(?:stp|ldp|str|ldr|stur|ldur|strb|ldrb)\s+.*\[sp(?:,\s*#[^\]]+)?\]"
    r"|add\s+x\d+,\s+sp,\s+#0x[0-9a-f]+"
    r"|mov\s+x\d+,\s+sp$"
    r")"
)

# Forbidden REG-31 hazards in disassembly
FORBIDDEN_OPCODES = [
    re.compile(r"\bfmaxnm\b"),
    re.compile(r"\bsub\s+x\d+,\s+x\d+,\s+sp\b"),
]


def test_binary_exists_and_size_cap() -> None:
    assert BIN_ARM64.exists(), f"Missing binary {BIN_ARM64}"
    size = BIN_ARM64.stat().st_size
    assert 4096 <= size <= 65536, f"Binary size {size} exceeds 65,536 B cap"


def test_zero_undefined_symbols() -> None:
    proc = subprocess.run(["nm", "-u", str(BIN_ARM64)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"nm -u failed: {proc.stderr}"
    assert proc.stdout.strip() == "", f"Unexpected undefined symbols:\n{proc.stdout}"


def test_valid_adhoc_codesign() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(BIN_ARM64)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"codesign -vvv failed:\n{proc.stdout}\n{proc.stderr}"
    combined = proc.stdout + proc.stderr
    assert "valid on disk" in combined and "satisfies its Designated Requirement" in combined


def test_disassembly_neon_and_reg31_hygiene() -> None:
    disasm = subprocess.check_output(["otool", "-tvj", str(BIN_ARM64)], text=True)
    lines = disasm.splitlines()
    neon_2d = [ln for ln in lines if ".2d" in ln]
    assert len(neon_2d) >= 12, f"Expected >= 12 genuine 128-bit NEON .2d opcodes, found {len(neon_2d)}"
    assert any("fmla.2d" in ln for ln in neon_2d), "Missing FMLA.2D NEON vector multiply-accumulate"
    assert any("svc\t#0x80" in ln or "svc #0x80" in ln for ln in lines), "Missing direct XNU svc #0x80"
    assert any("CNTVCT_EL0" in ln for ln in lines), "Missing CNTVCT_EL0 hardware timer"

    bad_sp = []
    bad_zr = []
    for ln in lines:
        for pat in FORBIDDEN_OPCODES:
            assert not pat.search(ln), f"Forbidden instruction in disassembly: {ln}"
        if re.search(r"\bsp\b", ln, flags=re.IGNORECASE) and not ALLOWED_SP_RE.match(ln):
            bad_sp.append(ln)
        if re.search(r"\b[xw]zr\b", ln, flags=re.IGNORECASE):
            bad_zr.append(ln)
    assert not bad_sp, "Unexpected SP / REG-31 instructions:\n" + "\n".join(bad_sp)
    assert not bad_zr, "Unexpected XZR/WZR REG-31 operands in disassembly:\n" + "\n".join(bad_zr)


def test_manifest_verify_fails_closed() -> None:
    from scripts.fetch_data import verify_manifest

    with tempfile.TemporaryDirectory() as td_s:
        td = pathlib.Path(td_s)
        # Missing manifest
        assert verify_manifest(td / "missing.json", td) == 1
        # Empty object (no datasets key)
        m_empty = td / "empty.json"
        m_empty.write_text("{}", encoding="utf-8")
        assert verify_manifest(m_empty, td) == 1
        # Empty datasets mapping
        m_nods = td / "nods.json"
        m_nods.write_text(json.dumps({"datasets": {}}), encoding="utf-8")
        assert verify_manifest(m_nods, td) == 1
        # Real pinned manifest passes
        assert verify_manifest() == 0


def test_zero_github_workflows() -> None:
    wf_dir = ROOT / ".github" / "workflows"
    assert not wf_dir.exists() or list(wf_dir.iterdir()) == [], "Billable .github/workflows found"


def test_zero_local_path_or_email_leaks() -> None:
    tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    # Also scan working tree files in key directories before first commit
    candidates: set[pathlib.Path] = {ROOT / p for p in tracked if p}
    for sub in ("silicon", "baselines", "scripts", "tests", "data"):
        d = ROOT / sub
        if d.exists():
            for p in d.rglob("*"):
                if p.is_file():
                    candidates.add(p)
    for top in ("README.md", "pyproject.toml"):
        p = ROOT / top
        if p.exists():
            candidates.add(p)

    leaks: list[str] = []
    for p in sorted(candidates):
        if p.suffix.lower() not in TEXT_SUFFIXES or not p.exists():
            continue
        if p.resolve() == pathlib.Path(__file__).resolve():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for idx, line in enumerate(text.splitlines(), start=1):
            m = LEAK_PATTERN.search(line)
            if m:
                leaks.append(f"{p.relative_to(ROOT)}:{idx}: {m.group(0)}")
    assert not leaks, "Found local path / personal email leaks:\n" + "\n".join(leaks)

#!/usr/bin/env python3
"""Download and verify primary-source cointegration datasets.

Datasets:
  1. Johansen & Juselius (1990, OBES) Danish Money Demand (`denmark`):
     55 quarterly observations (1974Q1-1987Q3) of LRM, LRY, LPY, IBO, IDE
     downloaded from the official CRAN `urca` GitHub mirror.
  2. King, Plosser, Stock & Watson (1991, AER) US Balanced-Growth System:
     Real quarterly GDPC1 (Real GDP), PCECC96 (Real PCE), GPDIC1 (Real Gross
     Private Domestic Investment), downloaded live from FRED (fred.stlouisfed.org).

Usage:
  python3 scripts/fetch_data.py --download   # Fetch live data and write CSVs + manifest
  python3 scripts/fetch_data.py --verify     # Read-only SHA-256 verification against manifest
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import pathlib
import shutil
import struct
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"

DENMARK_URL = "https://raw.githubusercontent.com/cran/urca/master/data/denmark.rda"
FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
FRED_SERIES = ("GDPC1", "PCECC96", "GPDIC1")


class _Rdx2Reader:
    """Minimal spec-compliant R RDX2 (XDR big-endian) deserializer for CRAN .rda files."""

    NILSXP = 0
    SYMSXP = 1
    LISTSXP = 2
    CHARSXP = 9
    LGLSXP = 10
    INTSXP = 13
    REALSXP = 14
    STRSXP = 16
    VECSXP = 19
    NILVALUE_SXP = 254
    REFSXP = 255
    PACKED_REF_SHIFT = 8

    def __init__(self, raw: bytes) -> None:
        self.buf = raw
        self.pos = 0
        self.ref_table: list[object] = []

    def read_bytes(self, n: int) -> bytes:
        out = self.buf[self.pos : self.pos + n]
        if len(out) != n:
            raise ValueError(f"Unexpected EOF at {self.pos} (wanted {n} bytes)")
        self.pos += n
        return out

    def read_u32(self) -> int:
        return struct.unpack(">I", self.read_bytes(4))[0]

    def read_i32(self) -> int:
        return struct.unpack(">i", self.read_bytes(4))[0]

    def read_f64(self) -> float:
        return struct.unpack(">d", self.read_bytes(8))[0]

    def parse(self) -> object:
        magic = self.read_bytes(5)
        if magic != b"RDX2\n":
            raise ValueError(f"Unsupported RData header: {magic!r}")
        fmt = self.read_bytes(2)
        if fmt != b"X\n":
            raise ValueError(f"Unsupported RData format: {fmt!r}")
        _version = self.read_u32()
        _writer_ver = self.read_u32()
        _min_ver = self.read_u32()
        if _version >= 3:
            enc_len = self.read_u32()
            self.read_bytes(enc_len)
        return self._read_item()

    def _read_item(self) -> object:
        flags = self.read_u32()
        sxtype = flags & 0xFF
        has_attr = bool(flags & (1 << 9))
        has_tag = bool(flags & (1 << 10))

        if sxtype == self.NILVALUE_SXP or sxtype == self.NILSXP:
            return None

        if sxtype == self.REFSXP:
            idx = flags >> self.PACKED_REF_SHIFT
            if idx == 0:
                idx = self.read_u32()
            return self.ref_table[idx - 1]

        if sxtype == self.SYMSXP:
            sym = self._read_item()
            self.ref_table.append(sym)
            return sym

        if sxtype == self.CHARSXP:
            n = self.read_i32()
            if n < 0:
                return None
            return self.read_bytes(n).decode("utf-8", errors="replace")

        if sxtype == self.LISTSXP:
            attr = self._read_item() if has_attr else None
            tag = self._read_item() if has_tag else None
            car = self._read_item()
            cdr = self._read_item()
            return {"_type": "pairlist", "tag": tag, "car": car, "cdr": cdr, "attr": attr}

        if sxtype == self.INTSXP or sxtype == self.LGLSXP:
            n = self.read_i32()
            vals = [self.read_i32() for _ in range(n)]
            attr = self._read_item() if has_attr else None
            return {"_type": "int", "values": vals, "attr": attr}

        if sxtype == self.REALSXP:
            n = self.read_i32()
            vals = [self.read_f64() for _ in range(n)]
            attr = self._read_item() if has_attr else None
            return {"_type": "real", "values": vals, "attr": attr}

        if sxtype == self.STRSXP:
            n = self.read_i32()
            vals = [self._read_item() for _ in range(n)]
            attr = self._read_item() if has_attr else None
            return {"_type": "str", "values": vals, "attr": attr}

        if sxtype == self.VECSXP:
            n = self.read_i32()
            vals = [self._read_item() for _ in range(n)]
            attr = self._read_item() if has_attr else None
            return {"_type": "vec", "values": vals, "attr": attr}

        raise ValueError(f"Unsupported SEXP type {sxtype} at offset {self.pos - 4}")


def _pairlist_to_dict(node: object) -> dict[str, object]:
    out: dict[str, object] = {}
    cur = node
    while isinstance(cur, dict) and cur.get("_type") == "pairlist":
        tag = cur.get("tag")
        if isinstance(tag, str):
            out[tag] = cur.get("car")
        cur = cur.get("cdr")
    return out


def _fetch_bytes(url: str) -> bytes:
    if shutil.which("curl"):
        return subprocess.check_output(["curl", "-fsSL", "--max-time", "25", url])
    req = urllib.request.Request(url, headers={"User-Agent": "coint-silicon/1.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return resp.read()


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_denmark() -> dict:
    raw_gz = _fetch_bytes(DENMARK_URL)
    raw_rda_sha = hashlib.sha256(raw_gz).hexdigest()
    raw = gzip.decompress(raw_gz)
    root = _Rdx2Reader(raw).parse()
    objs = _pairlist_to_dict(root)
    if "denmark" not in objs:
        raise RuntimeError(f"Expected 'denmark' object in RDA, found {list(objs)}")
    df = objs["denmark"]
    assert isinstance(df, dict) and df.get("_type") == "vec"
    attrs = _pairlist_to_dict(df.get("attr"))
    col_names = attrs["names"]["values"]  # type: ignore[index]
    cols = df["values"]
    assert isinstance(cols, list) and len(cols) == len(col_names)

    parsed_cols: dict[str, list] = {}
    for name, col in zip(col_names, cols):
        if col["_type"] == "int":
            col_attrs = _pairlist_to_dict(col.get("attr"))
            if "levels" in col_attrs:
                levels = col_attrs["levels"]["values"]
                parsed_cols[name] = [levels[v - 1] for v in col["values"]]
            else:
                parsed_cols[name] = col["values"]
        else:
            parsed_cols[name] = col["values"]

    n_rows = len(parsed_cols["ENTRY"])
    if n_rows != 55:
        raise RuntimeError(f"Expected 55 rows in denmark, got {n_rows}")

    out_path = DATA_DIR / "denmark_jj1990.csv"
    out_cols = ["period", "LRM", "LRY", "LPY", "IBO", "IDE"]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(out_cols)
        for i in range(n_rows):
            writer.writerow(
                [
                    parsed_cols["ENTRY"][i],
                    repr(float(parsed_cols["LRM"][i])),
                    repr(float(parsed_cols["LRY"][i])),
                    repr(float(parsed_cols["LPY"][i])),
                    repr(float(parsed_cols["IBO"][i])),
                    repr(float(parsed_cols["IDE"][i])),
                ]
            )

    return {
        "file": "data/denmark_jj1990.csv",
        "sha256": sha256_file(out_path),
        "rows": n_rows,
        "columns": out_cols,
        "date_range": f"{parsed_cols['ENTRY'][0]} to {parsed_cols['ENTRY'][-1]}",
        "source_url": DENMARK_URL,
        "source_rda_sha256": raw_rda_sha,
        "citation": "Johansen, S. & Juselius, K. (1990), Oxford Bulletin of Economics and Statistics 52(2), 169-210; via CRAN urca.",
    }


def download_fred_kpsw() -> dict:
    series_maps: dict[str, dict[str, float]] = {}
    source_urls: dict[str, str] = {}
    raw_csv_sha256: dict[str, str] = {}
    vintage_utc = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for code in FRED_SERIES:
        url = FRED_BASE + code
        source_urls[code] = url
        raw_bytes = _fetch_bytes(url)
        raw_csv_sha256[code] = hashlib.sha256(raw_bytes).hexdigest()
        text = raw_bytes.decode("utf-8")
        reader = csv.DictReader(io.StringIO(text))
        m: dict[str, float] = {}
        for row in reader:
            d = row["observation_date"].strip()
            val_s = row[code].strip()
            if not val_s or val_s == ".":
                continue
            v = float(val_s)
            if math.isfinite(v) and v > 0.0:
                m[d] = v
        series_maps[code] = m

    common_dates = sorted(set(series_maps["GDPC1"]) & set(series_maps["PCECC96"]) & set(series_maps["GPDIC1"]))
    if len(common_dates) < 250:
        raise RuntimeError(f"Expected >= 250 quarterly US FRED observations, got {len(common_dates)}")

    out_path = DATA_DIR / "fred_kpsw1991.csv"
    out_cols = ["observation_date", "GDPC1", "PCECC96", "GPDIC1", "log_y", "log_c", "log_i"]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(out_cols)
        for d in common_dates:
            y = series_maps["GDPC1"][d]
            c = series_maps["PCECC96"][d]
            inv = series_maps["GPDIC1"][d]
            writer.writerow(
                [
                    d,
                    f"{y:.3f}",
                    f"{c:.3f}",
                    f"{inv:.3f}",
                    f"{math.log(y):.15f}",
                    f"{math.log(c):.15f}",
                    f"{math.log(inv):.15f}",
                ]
            )

    return {
        "file": "data/fred_kpsw1991.csv",
        "sha256": sha256_file(out_path),
        "rows": len(common_dates),
        "columns": out_cols,
        "date_range": f"{common_dates[0]} to {common_dates[-1]}",
        "vintage_utc": vintage_utc,
        "source_urls": source_urls,
        "raw_csv_sha256": raw_csv_sha256,
        "citation": "King, R. G., Plosser, C. I., Stock, J. H. & Watson, M. W. (1991), American Economic Review 81(4), 819-840; BEA/FRED live quarterly series.",
    }


REQUIRED_DATASETS = ("denmark_jj1990", "fred_kpsw1991")


def verify_manifest(manifest_path: pathlib.Path | None = None, root_dir: pathlib.Path | None = None) -> int:
    mpath = manifest_path or MANIFEST_PATH
    rdir = root_dir or ROOT
    if not mpath.exists():
        print(f"ERROR: missing manifest {mpath}", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: invalid manifest JSON {mpath}: {exc}", file=sys.stderr)
        return 1
    if not isinstance(manifest, dict):
        print("ERROR: manifest root must be a JSON object", file=sys.stderr)
        return 1
    datasets = manifest.get("datasets")
    if not isinstance(datasets, dict) or len(datasets) == 0:
        print("ERROR: manifest missing non-empty 'datasets' mapping (fail-closed)", file=sys.stderr)
        return 1
    missing_req = [k for k in REQUIRED_DATASETS if k not in datasets]
    if missing_req:
        print(f"ERROR: manifest missing required datasets: {missing_req}", file=sys.stderr)
        return 1

    ok = True
    for name, entry in datasets.items():
        if not isinstance(entry, dict) or "file" not in entry or "sha256" not in entry or "rows" not in entry:
            print(f"FAIL [{name}]: malformed dataset entry", file=sys.stderr)
            ok = False
            continue
        p = rdir / entry["file"]
        if not p.exists():
            print(f"FAIL [{name}]: missing file {entry['file']}", file=sys.stderr)
            ok = False
            continue
        actual = sha256_file(p)
        expected = entry["sha256"]
        with p.open("r", encoding="utf-8", newline="") as f:
            row_count = sum(1 for _ in csv.reader(f)) - 1
        if actual != expected:
            print(f"FAIL [{name}]: sha256 mismatch\n  expected: {expected}\n  actual:   {actual}", file=sys.stderr)
            ok = False
        elif row_count != int(entry["rows"]):
            print(f"FAIL [{name}]: row count mismatch (expected {entry['rows']}, got {row_count})", file=sys.stderr)
            ok = False
        else:
            print(f"OK   [{name}]: {entry['file']} ({entry['rows']} rows, sha256={actual[:16]}...)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--download",
        action="store_true",
        help="Download primary sources (refuses to overwrite existing pinned manifest unless --update-manifest is set)",
    )
    mode.add_argument("--verify", action="store_true", help="Read-only SHA-256 verification against pinned manifest")
    ap.add_argument(
        "--update-manifest",
        action="store_true",
        help="Explicitly allow overwriting an existing pinned data/manifest.json during --download",
    )
    args = ap.parse_args()

    if args.verify:
        return verify_manifest()

    if MANIFEST_PATH.exists() and not args.update_manifest:
        print(
            f"REFUSED: {MANIFEST_PATH} already exists with pinned reference hashes. "
            "Pass --update-manifest explicitly to refresh live FRED/CRAN vintages and rewrite hashes.",
            file=sys.stderr,
        )
        return 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    denmark_meta = download_denmark()
    fred_meta = download_fred_kpsw()
    manifest = {
        "generated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datasets": {
            "denmark_jj1990": denmark_meta,
            "fred_kpsw1991": fred_meta,
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

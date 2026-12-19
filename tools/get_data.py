"""Fetch the HEEW inputs into data/ and check them. Nothing here is committed (see .gitignore).

  data/raw/HEEW-20250912.zip            figshare archive, checked against SHA-256 and MD5 below
  data/raw/HEEW-20250912/{cleaned data,raw data}/   extracted CSV files (153 per folder)
  data/external/HEEW-dataset-github/    the authors' code, git clone checked out at commit 3d8575f
  data/external/s41597-025-06010-8.pdf  the HEEW data paper (only for src/audit/a_paper_tables.py)
  data/raw/bdg2/building-data-genome-project-2-v1.0.zip   BDG2 Zenodo v1.0 release (D12), checked against size, MD5
                                        and SHA-256
  data/raw/bdg2/v1.0/                   its extracted files (only with --bdg2)

Usage (from the repository root):
  python tools/get_data.py                      # download everything
  python tools/get_data.py --zip PATH --code PATH --paper PATH   # copy local copies instead (still hash-checked)
  python tools/get_data.py --bdg2-only [--bdg2-zip PATH]          # only the BDG2 release (D12)

Extraction is all-or-nothing: files go to a temporary folder that is renamed only after every check passes.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
EXT = REPO / "data" / "external"

ZIP_NAME = "HEEW-20250912.zip"
ZIP_URL = "https://ndownloader.figshare.com/files/57947407"   # figshare API, article 28425647 v1
ZIP_SIZE = 244_469_660
ZIP_SHA256 = "6e206eec75566888b80e29cb254fd3214ac16b8675099c2f493a2dcab9032726"   # docs/HEEW_audit.md header
ZIP_MD5 = "b3ad8aa2ba8c40d74f001d483963cea9"                                    # figshare computed_md5
CODE_URL = "https://github.com/hanjiang98/HEEW-dataset.git"
CODE_COMMIT = "3d8575f"
PAPER_NAME = "s41597-025-06010-8.pdf"
PAPER_URL = "https://www.nature.com/articles/s41597-025-06010-8.pdf"
N_CSV_PER_FOLDER = 153
# BDG2, Zenodo v1.0 release (10.5281/zenodo.3887306; CC BY 4.0; D12). Size and MD5 from the Zenodo API, 2026-12-05.
BDG2_NAME = "building-data-genome-project-2-v1.0.zip"
BDG2_URL = ("https://zenodo.org/api/records/3887306/files/"
            "buds-lab/building-data-genome-project-2-v1.0.zip/content")
BDG2_SIZE = 595_266_464
BDG2_MD5 = "44393dc4cf61e84dec105e955368c890"
# SHA-256 of the same file, computed 2026-12-18 from the local copy whose size and MD5 match the Zenodo API values above
BDG2_SHA256 = "50ef5178c5d4ce18b0d0480140e83349d1b058f10b4b1e59b9e8698a7b8e417b"


def digests(path: Path) -> tuple[str, str]:
    s, m = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            s.update(chunk)
            m.update(chunk)
    return s.hexdigest(), m.hexdigest()


def get_zip(src: str | None) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    dst = RAW / ZIP_NAME
    if not dst.exists():
        tmp = dst.with_suffix(".part")
        if src:
            shutil.copy2(src, tmp)                      # keeps the file time (the audit reports it)
        else:
            print("downloading", ZIP_URL)
            urllib.request.urlretrieve(ZIP_URL, tmp)
        tmp.rename(dst)
    size = dst.stat().st_size
    sha, md5 = digests(dst)
    ok = size == ZIP_SIZE and sha == ZIP_SHA256 and md5 == ZIP_MD5
    print(f"{dst.name}: {size:,} bytes, sha256 {sha}, md5 {md5} -> {'OK' if ok else 'MISMATCH'}")
    if not ok:
        sys.exit("archive does not match the audited version; nothing extracted")
    return dst


def extract(zpath: Path) -> None:
    out = RAW / zpath.stem
    if out.exists():
        print("already extracted:", out.relative_to(REPO))
    else:
        tmp = RAW / (zpath.stem + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp)
        tmp.rename(out)
    for folder in ("cleaned data", "raw data"):
        n = len(list((out / folder).glob("*.csv")))
        print(f"{folder}: {n} CSV files")
        if n != N_CSV_PER_FOLDER:
            sys.exit(f"expected {N_CSV_PER_FOLDER} CSV files in {folder}")


def get_code(src: str | None) -> None:
    dst = EXT / "HEEW-dataset-github"
    if not dst.exists():
        EXT.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", src or CODE_URL, str(dst)], check=True)
        subprocess.run(["git", "-C", str(dst), "remote", "set-url", "origin", CODE_URL], check=True)
    subprocess.run(["git", "-C", str(dst), "checkout", "--quiet", CODE_COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(dst), "log", "-1", "--format=%h %ad", "--date=short"],
                          capture_output=True, text=True, check=True).stdout.strip()
    print("authors' code:", head)


def get_paper(src: str | None) -> None:
    dst = EXT / PAPER_NAME
    if not dst.exists():
        EXT.mkdir(parents=True, exist_ok=True)
        if src:
            shutil.copy2(src, dst)
        else:
            req = urllib.request.Request(PAPER_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f)
    print("paper:", dst.name, f"{dst.stat().st_size:,} bytes")


def get_bdg2(src: str | None) -> Path:
    """Download (or copy) the BDG2 v1.0 archive, check size, MD5 and SHA-256, extract it to data/raw/bdg2/v1.0/."""
    root = RAW / "bdg2"
    dst = root / BDG2_NAME
    if not dst.exists():
        root.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        if src:
            shutil.copy2(src, tmp)
        else:
            print("downloading", BDG2_URL)
            urllib.request.urlretrieve(BDG2_URL, tmp)
        tmp.rename(dst)
    size = dst.stat().st_size
    sha, md5 = digests(dst)
    ok = size == BDG2_SIZE and md5 == BDG2_MD5 and sha == BDG2_SHA256
    print(f"{dst.name}: {size:,} bytes, sha256 {sha}, md5 {md5} -> {'OK' if ok else 'MISMATCH'}")
    if not ok:
        sys.exit("BDG2 archive does not match the pinned Zenodo v1.0 release; nothing extracted")
    out = root / "v1.0"
    if not out.exists():
        tmp = root / "v1.0.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(dst) as z:
            z.extractall(tmp)
        tmp.rename(out)
    print("BDG2 extracted:", out.relative_to(REPO))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", help="local copy of HEEW-20250912.zip")
    ap.add_argument("--code", help="local clone of hanjiang98/HEEW-dataset (or a git URL)")
    ap.add_argument("--paper", help="local copy of the HEEW paper PDF")
    ap.add_argument("--bdg2", action="store_true", help="also fetch the BDG2 Zenodo v1.0 release (D12)")
    ap.add_argument("--bdg2-only", action="store_true", help="fetch only the BDG2 release")
    ap.add_argument("--bdg2-zip", help="local copy of the BDG2 v1.0 zip")
    a = ap.parse_args()
    if a.bdg2_only:
        get_bdg2(a.bdg2_zip)
        sys.exit(0)
    extract(get_zip(a.zip))
    get_code(a.code)
    get_paper(a.paper)
    if a.bdg2:
        get_bdg2(a.bdg2_zip)

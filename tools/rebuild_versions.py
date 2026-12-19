"""NB2 gate: rebuild every data version from the HEEW archive and compare its content hashes with the manifest.

Steps: (1) the archive's SHA-256 must equal the audited hash; (2) every extracted CSV must match the CRC-32 of its
archive member; (3) the CSV files are parsed again (the parsed-array cache is bypassed and rewritten); (4) V0-V3 and
the flags are rebuilt in memory with `src/versions.py::build_all`; (5) the SHA-256 of every array is compared with
`results/nb2_versions/versions_manifest.json` (written by NB2). Result: `results/nb2_versions/rebuild_check.json`.

Run from the repository root (about 15 min):  python -E -P -X utf8 tools/rebuild_versions.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import zipfile
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from heew_io import ARCHIVE_SHA256, DATA, load_energy, load_weather  # noqa: E402
import versions as vs  # noqa: E402

ZIP = REPO / "data" / "raw" / "HEEW-20250912.zip"
OUT = REPO / "results" / "nb2_versions"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def crc32_file(p: Path) -> int:
    c = 0
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            c = zlib.crc32(chunk, c)
    return c & 0xFFFFFFFF


def main() -> int:
    t0 = time.time()
    res = dict(archive=ZIP.name)
    res["archive_sha256_ok"] = ZIP.exists() and sha256_file(ZIP) == ARCHIVE_SHA256
    bad = []
    with zipfile.ZipFile(ZIP) as z:
        members = [i for i in z.infolist() if i.filename.endswith(".csv")]
        for i in members:
            p = DATA / i.filename
            if not p.exists() or crc32_file(p) != i.CRC:
                bad.append(i.filename)
    res["csv_files_checked"] = len(members)
    res["csv_files_not_matching_archive"] = bad
    print("archive", res["archive_sha256_ok"], "| CSV files", len(members), "mismatching", len(bad), flush=True)

    raw, pub = load_energy("raw", refresh=True), load_energy("published", refresh=True)
    out = vs.build_all(raw, pub, load_weather("raw"), load_weather("published"), out_dir=None)
    man = json.loads((OUT / "versions_manifest.json").read_text(encoding="utf-8"))
    ref, new = man["files"], out["hashes"]
    keys = {(f, k) for f in ref for k in ref[f]} | {(f, k) for f in new for k in new[f]}
    diff = sorted(f"{f}:{k}" for f, k in keys if ref.get(f, {}).get(k) != new.get(f, {}).get(k))
    res.update(manifest_archive_sha256_ok=man["archive_sha256"] == ARCHIVE_SHA256, arrays_compared=len(keys),
               arrays_differing=diff, runtime_s=round(time.time() - t0, 1))
    res["rebuild_identical"] = bool(res["archive_sha256_ok"] and not bad and res["manifest_archive_sha256_ok"] and not diff)
    (OUT / "rebuild_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0 if res["rebuild_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())

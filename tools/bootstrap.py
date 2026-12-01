# -*- coding: utf-8 -*-
"""bootstrap.py -- rebuild the gitignored working copy ``AirCombat_Train_Test/``
on a new machine / fresh clone.

Motivation: ``AirCombat_Train_Test/`` (the *working* copy arena/tests/tools
actually run against, see ``arena/paths.py``) is gitignored -- the repo only
tracks the official zip it came from -- so a fresh ``git clone`` of this repo
has ``official/`` but no ``AirCombat_Train_Test/`` at all, and nothing will
run until it's re-extracted. This script does that extraction plus the
sha256 sanity check TASK-STATE.md's version-snapshot log records doing by
hand after every previous re-extraction.

Source selection (checked once, see below): there are two zips that both
contain the official ``AirCombat_Train_Test/`` tree --

- ``official/ai-pilot-materials.zip`` (the outer, as-downloaded zip; its
  root entry ``AI空戰競賽系統安裝及測試指引.zip`` is the inner zip below,
  byte-identical -- verified via sha256 when this script was written).
- ``official/ai-pilot-extracted/AI空戰競賽系統安裝及測試指引.zip`` (that
  same inner zip, already pulled out and tracked directly one level up).

This script prefers the second (fewer unzip levels, one less thing that can
go missing) and falls back to reading the first's nested entry straight into
memory (no temp file) if the direct copy isn't there. Both zips carry the
UTF-8 filename flag (verified: ``info.flag_bits & 0x800`` is set on every
entry), so Python's ``zipfile`` decodes the Chinese path segments (folder
name, the "D.比賽用主辦方連線程式..." subfolder) correctly on its own --
no cp437/cp950 workaround needed, and extracted filenames were spot-checked
to come out correct on this NTFS filesystem.

Usage::

    .venv/Scripts/python.exe tools/bootstrap.py [--force]

Idempotent: if ``AirCombat_Train_Test/`` already exists, extraction is
skipped (verification still runs) unless ``--force`` is passed, in which
case the existing directory is removed and re-extracted from scratch.
Verification always runs (whether or not extraction happened) and is what
determines the exit code: sha256 of each of the 8 tracked ``.py`` files
(``envs/jsbsimEnv/*.py`` x4, ``test.py``, ``train.py``,
``player1_Loadmodel.py`` -- the same 8 the 2026-09-18 fresh-verifier pass
diffed) computed directly from the official zip's bytes (no dependency on
any other extracted-to-disk copy of the official original) must match the
working copy's on-disk files, and the SAC weight
(``model/jsbsim_sac_314400000_steps.zip``) must exist and be non-empty.
Prints ``PASS``/``FAIL`` per check and an overall verdict; exits non-zero on
any FAIL.

Never touches ``arena/agents/*.py`` or anything under ``official/`` --
read-only against both.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import zipfile
from pathlib import Path
from typing import List, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from arena.paths import AIRCOMBAT_DIR, OFFICIAL_MODEL_PATH, PROJECT_ROOT  # noqa: E402

_DIRECT_ZIP = PROJECT_ROOT / "official" / "ai-pilot-extracted" / "AI空戰競賽系統安裝及測試指引.zip"
_OUTER_ZIP = PROJECT_ROOT / "official" / "ai-pilot-materials.zip"
_INNER_ZIP_NAME_SUFFIX = "AI空戰競賽系統安裝及測試指引.zip"

# The 8 .py files under AirCombat_Train_Test/ that TASK-STATE.md's version
# snapshots (§2/§0) have historically sha256-diffed against the official
# original after every re-extraction; relative to AirCombat_Train_Test/,
# using zip-style '/' separators (matches both a Path(rel) join on Windows
# and the zip entry name once the shared prefix is stripped).
PY_FILES_TO_VERIFY: Tuple[str, ...] = (
    "test.py",
    "train.py",
    "player1_Loadmodel.py",
    "envs/jsbsimEnv/__init__.py",
    "envs/jsbsimEnv/jsbsimEnv.py",
    "envs/jsbsimEnv/jsbsimFdm.py",
    "envs/jsbsimEnv/utils/__init__.py",
    "envs/jsbsimEnv/utils/utils.py",
)


def _open_source_zip() -> zipfile.ZipFile:
    """Prefer the direct, already-extracted-one-level copy; fall back to
    reading the nested zip straight out of the outer materials zip's bytes
    (in memory, nothing written to disk) if that copy is missing."""
    if _DIRECT_ZIP.exists():
        return zipfile.ZipFile(_DIRECT_ZIP)
    if not _OUTER_ZIP.exists():
        raise SystemExit(
            f"[bootstrap] neither {_DIRECT_ZIP} nor {_OUTER_ZIP} exist -- "
            "cannot rebuild AirCombat_Train_Test/ (official/ itself looks incomplete)"
        )
    with zipfile.ZipFile(_OUTER_ZIP) as outer:
        inner_name = next((n for n in outer.namelist() if n.endswith(_INNER_ZIP_NAME_SUFFIX)), None)
        if inner_name is None:
            raise SystemExit(
                f"[bootstrap] {_OUTER_ZIP} does not contain a "
                f"'*{_INNER_ZIP_NAME_SUFFIX}' entry -- cannot rebuild AirCombat_Train_Test/"
            )
        data = outer.read(inner_name)
    return zipfile.ZipFile(io.BytesIO(data))


def _find_prefix(names: List[str]) -> str:
    """Return the zip-internal path prefix (ending in '/') whose subtree is
    the AirCombat_Train_Test/ package, e.g.
    ``'AI空戰競賽系統安裝及測試指引/AirCombat_Train_Test/'``."""
    for n in names:
        idx = n.find("AirCombat_Train_Test/")
        if idx != -1 and (idx == 0 or n[idx - 1] == "/"):
            return n[: idx + len("AirCombat_Train_Test/")]
    raise SystemExit("[bootstrap] could not find an AirCombat_Train_Test/ subtree inside the source zip")


def _extract_subtree(zf: zipfile.ZipFile, prefix: str, dest: Path) -> int:
    count = 0
    for info in zf.infolist():
        if not info.filename.startswith(prefix):
            continue
        rel = info.filename[len(prefix):]
        if not rel:
            continue  # the AirCombat_Train_Test/ dir entry itself
        target = dest / rel
        if info.filename.endswith("/"):
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        count += 1
    return count


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract(dest: Path, force: bool) -> bool:
    """Returns True if extraction ran, False if skipped (already existed, no --force)."""
    if dest.exists() and not force:
        print(f"[bootstrap] {dest} already exists -- skipping extraction (pass --force to rebuild)")
        return False
    if dest.exists():
        print(f"[bootstrap] --force: removing existing {dest}")
        shutil.rmtree(dest)
    print(f"[bootstrap] extracting AirCombat_Train_Test/ into {dest} ...")
    with _open_source_zip() as zf:
        prefix = _find_prefix(zf.namelist())
        n = _extract_subtree(zf, prefix, dest)
    print(f"[bootstrap] extracted {n} file(s)")
    return True


def verify(dest: Path) -> bool:
    """sha256-compares the 8 tracked .py files (working copy vs. bytes read
    straight from the official zip) and checks the SAC weight file exists.
    Prints one PASS/FAIL line per check; returns True iff everything passed.
    """
    ok = True
    with _open_source_zip() as zf:
        prefix = _find_prefix(zf.namelist())
        for rel in PY_FILES_TO_VERIFY:
            local_path = dest / rel
            zip_name = prefix + rel
            if not local_path.exists():
                print(f"[bootstrap] FAIL  missing working-copy file: {local_path}")
                ok = False
                continue
            try:
                official_bytes = zf.read(zip_name)
            except KeyError:
                print(f"[bootstrap] FAIL  official zip is missing expected entry: {zip_name}")
                ok = False
                continue
            local_hash = _sha256_file(local_path)
            official_hash = hashlib.sha256(official_bytes).hexdigest()
            if local_hash == official_hash:
                print(f"[bootstrap] PASS  sha256 match: {rel}")
            else:
                print(
                    f"[bootstrap] FAIL  sha256 MISMATCH: {rel} "
                    f"(working copy={local_hash[:12]}... official={official_hash[:12]}...)"
                )
                ok = False

    if OFFICIAL_MODEL_PATH.exists() and OFFICIAL_MODEL_PATH.stat().st_size > 0:
        size = OFFICIAL_MODEL_PATH.stat().st_size
        print(f"[bootstrap] PASS  weight file present: {OFFICIAL_MODEL_PATH} ({size:,} bytes)")
    else:
        print(f"[bootstrap] FAIL  weight file missing or empty: {OFFICIAL_MODEL_PATH}")
        ok = False

    return ok


def bootstrap(dest: Path = AIRCOMBAT_DIR, force: bool = False) -> bool:
    extract(dest, force)
    print("[bootstrap] verifying working copy against the official zip...")
    ok = verify(dest)
    if ok:
        print(f"[bootstrap] PASS: {dest} matches the official original (8/8 .py sha256) and the SAC weight is present")
    else:
        print(f"[bootstrap] FAIL: {dest} did not pass verification -- see FAIL lines above")
    return ok


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bootstrap",
        description="Rebuild AirCombat_Train_Test/ (gitignored) from the tracked official zip, then verify it.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="remove and re-extract AirCombat_Train_Test/ even if it already exists (default: leave it alone)",
    )
    args = parser.parse_args(argv)
    ok = bootstrap(force=args.force)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

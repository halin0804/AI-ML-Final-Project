"""One row per clip. Validate the full manifest before selecting a split."""
import os
import csv
import re
import hashlib
from pathlib import Path

ROOT = Path(os.environ.get("HAR_FOLEY_ROOT") or Path(__file__).resolve().parents[1]).resolve()
LABELS = ["Walking", "Running", "Jumping", "Clapping", "Arm_Swinging"]
SPLITS = ("train", "val", "test")
FIELDS = ("clip_id", "action", "split", "status", "source_group_id", "local_filename",
          "subject", "session_id", "location_id", "source_credit")


def safe_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Invalid clip/run ID {value!r}")
    return value


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


def validate(rows):
    seen, files, groups = set(), set(), {}
    for r in rows:
        if any(k not in r for k in FIELDS):
            raise ValueError(f"Check manifest columns {FIELDS}")
        name = safe_id(r["clip_id"])
        if name.casefold() in seen:
            raise ValueError(f"Duplicate clip_id {name}")
        seen.add(name.casefold())
        if r["status"] not in ("planned", "ready", "excluded"):
            raise ValueError(f"{name} status must be planned, ready or excluded")
        if r["split"] not in SPLITS or r["action"] not in LABELS:
            raise ValueError(f"{name} unknown split or action")
        if r["status"] != "ready":
            continue
        missing = [k for k in FIELDS if not r[k]]
        if missing:
            raise ValueError(f"{name} missing {missing}")
        src = Path(r["local_filename"])
        if src.is_absolute() or ".." in src.parts or not src.name:
            raise ValueError(f"{name} needs a relative filename within data/raw_videos")
        key = src.as_posix().casefold()
        if key in files:
            raise ValueError(f"Duplicate video path {src}")
        files.add(key)
        g = r["source_group_id"].casefold()
        if groups.setdefault(g, r["split"]) != r["split"]:
            raise ValueError(f"Split leakage: source group {g}")
    return rows


def get_rows(splits=("train", "val"), path=None):
    if isinstance(splits, str):
        splits = (splits,)
    if set(splits) - set(SPLITS):
        raise ValueError(f"Unknown split {splits}")
    rows = validate(read_csv(path or ROOT / "planning/manifest.csv"))
    return [r for r in rows if r["status"] == "ready" and r["split"] in splits]

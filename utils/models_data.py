"""Window construction and provenance shared by training and offline prediction."""
import hashlib
import json

import numpy as np

from utils.manifest import LABELS, ROOT, safe_id

SEQ_LENGTH = 30
STRIDE = 15
FPS = 30
FEATURES = ("xyz", "velocity", "hands", "travel", "full")
PROCESSED = ROOT / "data" / "processed"
DATASET = ROOT / "data" / "dataset"
RUNS = ROOT / "runs"


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split_record(rows, splits):
    """Keep only fields defining the experiment, never local video paths."""
    for split in splits:
        present = {r["action"] for r in rows if r["split"] == split}
        missing = set(LABELS) - present
        if missing:
            raise ValueError(f"No ready {split} clips for {sorted(missing)}")
    return {r["clip_id"]: [r["action"], r["split"], r["source_group_id"]]
            for r in rows if r["split"] in splits}


def create_sequences(motion, stride=STRIDE):
    """Return finite (N,30,D) windows and their original 30 Hz indices."""
    if motion.ndim != 2 or stride <= 0:
        raise ValueError("Expected (time, features) and positive stride.")
    starts = np.arange(0, len(motion) - SEQ_LENGTH + 1, stride, dtype=np.int64)
    indices = starts[:, None] + np.arange(SEQ_LENGTH)
    valid = np.isfinite(motion).all(axis=1)[indices].all(axis=1)
    return motion[indices[valid]], starts[valid]


def read_clip(clip_id, features):
    path = PROCESSED / f"{safe_id(clip_id)}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Run p1_2_post_processing first.")
    with np.load(path, allow_pickle=False) as z:
        if "clip_id" in z and str(z["clip_id"]) != clip_id:
            raise ValueError(f"clip_id does not match file: {path}")
        motion = z[f"features_{features}"].astype(np.float32)
        grid, time = z["grid"].astype(np.float64), z["time"].astype(np.float64)
        source_hash = str(z["video_sha256"]) if "video_sha256" in z else ""
    expected = {"xyz": 99, "velocity": 198, "hands": 100, "travel": 100}
    if (motion.ndim != 2 or len(motion) != len(grid) or motion.shape[1] < 99
            or (features in expected and motion.shape[1] != expected[features])):
        raise ValueError(f"{clip_id}: invalid {features} shape {motion.shape}")
    if (time.ndim != 1 or not len(time) or not np.isfinite(time).all()
            or not np.all(np.diff(time) > 0) or abs(time[0]) > 1e-6
            or grid.ndim != 1 or not np.allclose(grid, np.arange(len(grid)) / FPS)):
        raise ValueError(f"{clip_id}: expected ordered PTS from zero and a 30 Hz grid")
    # Track the shared input independently of the experiment's extra columns.
    digest = hashlib.sha256(time.tobytes())
    digest.update(motion[:, :99].tobytes())
    identity = {"video_sha256": source_hash, "pose_sha256": digest.hexdigest()}
    return motion, grid, time, identity


def check_duplicates(identities):
    seen = {}
    for clip_id, identity in identities.items():
        # Different videos can yield identical all-missing poses. Prefer video hashes.
        key = "video_sha256" if identity.get("video_sha256") else "pose_sha256"
        previous = seen.setdefault((key, identity[key]), clip_id)
        if previous != clip_id:
            raise ValueError(f"Duplicate {key}: {previous} and {clip_id}")


def extra_scaler(x_train):
    """Keep course XYZ in original units. Scale only added channels."""
    mean = np.zeros(x_train.shape[2], dtype=np.float32)
    scale = np.ones_like(mean)
    if len(mean) > 99:
        extra = x_train[:, :, 99:].astype(np.float64)
        mean[99:] = extra.mean(axis=(0, 1))
        std = extra.std(axis=(0, 1))
        scale[99:] = np.where(std > 1e-6, std, 1.0)
    return mean, scale

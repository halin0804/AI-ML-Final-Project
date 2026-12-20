"""Course p2 adapted to fixed, group-disjoint clips and selectable features."""
import argparse
import csv
from hashlib import sha256

import numpy as np

from utils.manifest import LABELS, get_rows
from utils.models_data import (
    DATASET, FEATURES, FPS, SEQ_LENGTH, STRIDE, check_duplicates,
    create_sequences, read_clip, save_json, split_record,
)


def build_dataset(features="xyz"):
    rows = get_rows(splits=("train", "val"))
    split_map = split_record(rows, ("train", "val"))
    labels = {name: i for i, name in enumerate(LABELS)}
    parts = {"train": [], "val": []}
    targets = {"train": [], "val": []}
    identities, feature_hashes, window_index = {}, {}, []
    for row in rows:
        cid, action, split = row["clip_id"], row["action"], row["split"]
        motion, grid, _, identities[cid] = read_clip(cid, features)
        feature_hashes[cid] = sha256(motion.tobytes()).hexdigest()
        windows, starts = create_sequences(motion)
        if not len(starts):
            raise ValueError(f"{cid}: no valid 30-frame windows. Check length and pose gaps.")
        parts[split].append(windows)
        targets[split].extend([labels[action]] * len(windows))
        offset = len(targets[split]) - len(windows)
        for j, start in enumerate(starts):
            window_index.append([split, offset + j, cid, action, start,
                                 grid[start], grid[start] + SEQ_LENGTH / FPS])

    check_duplicates(identities)
    x = {s: np.concatenate(w) for s, w in parts.items()}
    if x["train"].shape[2] != x["val"].shape[2]:
        raise ValueError("Mismatched train/validation dimensions. Regenerate p1_2 outputs.")

    out = DATASET / features
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        np.save(out / f"X_{split}.npy", x[split])
        np.save(out / f"y_{split}.npy", np.asarray(targets[split], dtype=np.int64))
        print(split, len(parts[split]), "clips,", x[split].shape, "windows")
    with (out / "windows.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "index", "clip_id", "action", "start_grid",
                         "start_sec", "end_sec_exclusive"])
        writer.writerows(window_index)
    save_json(out / "labels.json", labels)
    save_json(out / "dataset.json", dict(features=features, fps=FPS, length=SEQ_LENGTH,
                                        stride=STRIDE, split_map=split_map, identities=identities,
                                        feature_hashes=feature_hashes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", choices=FEATURES, default="xyz")
    build_dataset(parser.parse_args().features)

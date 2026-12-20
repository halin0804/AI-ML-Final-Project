"""Inventory, grouped split check and optional exact-source duplicate check."""
import argparse
import numpy as np
from utils.manifest import ROOT, SPLITS, LABELS, get_rows, read_csv, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=["videos", "keypoints"])
    parser.add_argument("--require", choices=["dev", "final"])
    args = parser.parse_args()
    rows = get_rows(SPLITS)
    all_rows = read_csv(ROOT / "planning/manifest.csv")
    print("Ready originals by group (counts across splits are disjoint)")
    print(f"{'Class':16} {'train':>6} {'val':>6} {'test':>6} {'planned':>8}")
    errors = []
    for label in LABELS:
        n = [len({r["source_group_id"].casefold() for r in rows
                  if r["split"] == split and r["action"] == label}) for split in SPLITS]
        planned = sum(r["action"] == label and r["status"] == "planned" for r in all_rows)
        print(f"{label:16} {n[0]:6d} {n[1]:6d} {n[2]:6d} {planned:8d}")
        if args.require and (not n[0] or not n[1]):
            errors.append(f"{label} needs both train and validation clips")
        if args.require == "final" and (sum(n) < 5 or n[2] == 0):
            errors.append(f"{label} needs 5 distinct videos overall and independent test data")
    for field in ("subject", "session_id", "location_id"):
        dev = {r[field] for r in rows if r["split"] != "test"}
        test = {r[field] for r in rows if r["split"] == "test"}
        if dev & test:
            print("Disclose shared", field, sorted(dev & test))
    digests = {}
    if args.check:
        for r in rows:
            if args.require == "dev" and r["split"] == "test":
                continue
            clip = r["clip_id"]
            if args.check == "videos":
                p = ROOT / "data/raw_videos" / r["local_filename"]
                digest = sha256(p) if p.is_file() else None
            else:
                p = ROOT / "data/raw_keypoints" / (clip + ".npz")
                digest = None
                if p.is_file():
                    with np.load(p, allow_pickle=False) as z:
                        digest = str(z["video_sha256"]) if "video_sha256" in z else sha256(p)
                        if "detected" in z:
                            print(clip, f'pose coverage {z["detected"].mean():.1%}')
            if not digest:
                errors.append(f"Missing {p}")
            elif digest in digests:
                errors.append(f"Identical source in {clip} and {digests[digest]}")
            else:
                digests[digest] = clip
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"{len(rows)} ready clips. Manual review is still needed for related takes.")


if __name__ == "__main__":
    main()

"""Predict offline at stride 1, compare clips, and lock models before testing."""
import argparse
from dataclasses import asdict
from pathlib import Path
from utils.foley import Settings
from utils.manifest import sha256 as file_hash
import csv
from hashlib import sha256

import numpy as np
import torch

from scripts.p3_train_mlp import make_model
from utils import models_data
from utils.manifest import LABELS, ROOT, get_rows, read_csv, safe_id
from utils.models_data import (
    FPS, RUNS, SEQ_LENGTH, check_duplicates, create_sequences, load_json,
    read_clip, save_json, split_record,
)
from utils.models_eval import UNKNOWN, frame_average, save_evaluation


def signature(path):
    digest = sha256((path / "config.json").read_bytes())
    digest.update((path / "best.pth").read_bytes())
    return digest.hexdigest()


def load_configs(runs):
    if not runs or len(set(runs)) != len(runs):
        raise ValueError("Specify unique --run IDs")
    configs = {}
    for run in runs:
        path = RUNS / safe_id(run)
        config = load_json(path / "config.json")
        if config["labels"] != list(LABELS) or config["length"] != SEQ_LENGTH or config["fps"] != FPS:
            raise ValueError(f"{run}: label order, window length or grid changed")
        if configs:
            first = next(iter(configs.values()))
            for key in ("split_map", "identities"):
                if first[key] != config[key]:
                    raise ValueError(f"{run}: development data differs between runs ({key})")
        configs[run] = config
    return configs


def lock(path, record):
    """Identical replays are allowed. Different experiments require a new project copy."""
    if path.exists():
        if load_json(path) != record:
            raise ValueError(f"{path.name} already records different settings or data")
    else:
        save_json(path, record)


def load_model(path, config):
    model = make_model(config["model"], config["dim"], len(LABELS))
    model.load_state_dict(torch.load(path / "best.pth", map_location="cpu", weights_only=True))
    return model.eval()


@torch.inference_mode()
def predict_clip(model, config, motion, grid, time):
    windows, indices = create_sequences(motion, stride=1)
    starts = grid[indices]
    ends = starts + SEQ_LENGTH / FPS
    if len(windows):
        mean = np.asarray(config["mean"], dtype=np.float32)
        scale = np.asarray(config["scale"], dtype=np.float32)
        normalized = torch.from_numpy((windows - mean) / scale)
        window_probs = torch.cat([model(x).softmax(dim=1) for x in normalized.split(128)]).numpy()
        if not np.isfinite(window_probs).all():
            raise ValueError("Non-finite prediction")
        video_probs = window_probs.mean(axis=0)
    else:
        window_probs = np.zeros((0, len(LABELS)), dtype=np.float32)
        video_probs = np.zeros(len(LABELS), dtype=np.float32)
    probs, counts = frame_average(time, starts, ends, window_probs)
    return dict(time=time, probs=probs, video_probs=video_probs, coverage_count=counts,
                window_start=starts, window_end=ends, window_probs=window_probs,
                labels=np.array(LABELS))


def evaluate(run, config, rows, split, model_signature):
    path = RUNS / run
    model = load_model(path, config)
    dest = path / "predictions"
    dest.mkdir(parents=True, exist_ok=True)
    summaries = []
    for row in rows:
        cid = row["clip_id"]
        motion, grid, time, identity = read_clip(cid, config["features"])
        if split == "val" and identity != config["identities"][cid]:
            raise ValueError(f"{cid}: validation input changed since p2")
        if split == "val" and sha256(motion.tobytes()).hexdigest() != config["feature_hashes"][cid]:
            raise ValueError(f"{cid}: selected validation channels changed since p2")
        result = predict_clip(model, config, motion, grid, time)
        result["processed_sha256"] = file_hash(models_data.PROCESSED / f"{cid}.npz")
        np.savez_compressed(dest / f"{cid}.npz", **result, model_signature=model_signature)
        p = result["video_probs"]
        pred = LABELS[int(p.argmax())] if p.sum() > 0 else UNKNOWN
        coverage = float(np.mean(result["coverage_count"] > 0))
        if split is None:
            print(f"{run} {cid}: {pred} | top score {p.max():.3f} | coverage {coverage:.1%}")
            continue
        summaries.append(dict(clip_id=cid, true_label=row["action"], predicted_label=pred,
                              confidence=float(p.max()), correct=int(pred == row["action"]),
                              windows=len(result["window_start"]), coverage=coverage))
    if summaries:
        metrics = save_evaluation(path, split, summaries, model_signature)
        return metrics, {r["clip_id"] for r in summaries if not r["correct"]}


def compare(runs, configs, results, split):
    """Count paired corrections and regressions relative to the first run."""
    lines = []
    reference = results[runs[0]][1]
    for run in runs:
        metrics, errors = results[run]
        config = configs[run]
        line = dict(run=run, model=config["model"], features=config["features"],
                    dim=config["dim"], parameters=config["parameters"],
                    clips=metrics["n_clips"], accuracy=metrics["accuracy"],
                    macro_f1=metrics["macro_f1"], reference=runs[0],
                    corrected_ids=" ".join(sorted(reference - errors)),
                    regressed_ids=" ".join(sorted(errors - reference)))
        line.update({f"recall_{label}": metrics["per_class"][label]["recall"] for label in LABELS})
        lines.append(line)
    folder = RUNS / "comparisons"
    folder.mkdir(exist_ok=True)
    path = folder / f"{split}_{'_'.join(runs)}.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    print(f"Paired comparison: {path}")


def run_prediction(runs, split=None, clip_id=None, freeze=False, foley_config=None):
    if sum([bool(split), bool(clip_id), freeze]) != 1:
        raise ValueError("Choose exactly one mode: --split, --clip-id or --freeze")
    configs = load_configs(runs)
    first = configs[runs[0]]
    signatures = {run: signature(RUNS / run) for run in runs}
    frozen = RUNS / "freeze.json"

    if clip_id:
        # A pilot must not be a reserved test clip, including unprocessed rows.
        manifest = ROOT / "planning" / "manifest.csv"
        if any(r["clip_id"].casefold() == clip_id.casefold() and r["split"] == "test"
               for r in read_csv(manifest)):
            raise ValueError("Reserved test clip. Use --freeze, then --split test.")
        rows = [{"clip_id": safe_id(clip_id)}]
    else:
        dev = get_rows(splits=("train", "val"))
        if split_record(dev, ("train", "val")) != first["split_map"]:
            raise ValueError("Train/validation membership changed. Rebuild p2 and retrain.")
        if freeze:
            for run in runs:
                val_path = RUNS / run / "val" / "metrics.json"
                if not val_path.exists() or load_json(val_path)["model_signature"] != signatures[run]:
                    raise ValueError(f"Validate {run} with --split val before freezing")
            settings = Settings(**load_json(foley_config)) if foley_config else Settings()
            record = dict(settings=asdict(settings), tolerance_ms=2000/30)
            if frozen.exists() and load_json(frozen) != signatures:
                raise ValueError("Frozen models differ from requested models")
            lock(RUNS / "foley_freeze.json", record)
            lock(frozen, signatures)
            print(f"Frozen models: {', '.join(runs)}")
            return
        if split == "val":
            rows = [r for r in dev if r["split"] == "val"]
        elif split == "test":
            if not frozen.is_file() or load_json(frozen) != signatures:
                raise ValueError("Freeze the same validated --run IDs before opening the test split")
            rows = get_rows(splits=("test",))
            test_split = split_record(rows, ("test",))
            identities = {r["clip_id"]: read_clip(r["clip_id"], "xyz")[3] for r in rows}
            check_duplicates({**first["identities"], **identities})
            hashes = {cid:file_hash(models_data.PROCESSED / f"{cid}.npz") for cid in test_split}
            lock(RUNS / "test_inputs.json", dict(split_map=test_split, identities=identities,
                                                  processed_sha256=hashes))
        else:
            raise ValueError(split)

    results = {run: evaluate(run, configs[run], rows, split, signatures[run]) for run in runs}
    if split and len(runs) > 1:
        compare(runs, configs, results, split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", nargs="+", required=True, help="One or more trained run IDs")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--clip-id", help="Predict a development pilot with no scoring")
    mode.add_argument("--split", choices=("val", "test"))
    mode.add_argument("--freeze", action="store_true", help="Lock validated weights before test")
    parser.add_argument("--foley-config", type=Path, help="p5 detector settings to lock with --freeze")
    args = parser.parse_args()
    if args.foley_config and not args.freeze:
        parser.error("--foley-config must be used with --freeze")
    run_prediction(args.run, args.split, args.clip_id, args.freeze, args.foley_config)

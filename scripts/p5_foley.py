"""Schedule Foley from keypoints and frame probabilities, optionally score annotations."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from utils.foley import ACTIONS, SR, Settings, detect
from utils.foley_audio import render
from utils.foley_eval import annotations, evaluate, summarize
from utils.manifest import ROOT, read_csv, get_rows, safe_id, sha256

FIELDS = ("clip_id", "event_type", "onset_frame_0based", "onset_sec", "offset_sec",
          "onset_sample", "action", "confidence", "gain", "mode")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def process(clip_id, run, settings, pilot_action=None, samples=None):
    """Only the keypoints and classifier output affect the generated audio."""
    pose_path = ROOT / "data" / "processed" / f"{clip_id}.npz"
    pred_path = run / "predictions" / f"{clip_id}.npz"
    mode = "pilot" if pilot_action else "model"
    digest = None
    with np.load(pose_path, allow_pickle=False) as pose:
        time = pose["time"]
        if "clip_id" in pose and str(pose["clip_id"]) != clip_id:
            raise ValueError(f"Wrong clip in {pose_path}")
        if pilot_action:
            probs = np.zeros((len(time), len(ACTIONS)))
            probs[:, ACTIONS.index(pilot_action)] = 1
        else:
            with np.load(pred_path, allow_pickle=False) as pred:
                if pred["time"].shape != time.shape or not np.allclose(
                        pred["time"], time, rtol=0, atol=1e-6):
                    raise ValueError(f"{clip_id}: prediction and pose timestamps differ")
                if "labels" in pred and tuple(pred["labels"]) != ACTIONS:
                    raise ValueError(f"{clip_id}: prediction label order differs")
                if str(pred["processed_sha256"]) != sha256(pose_path):
                    raise ValueError(f"{clip_id}: processed inputs changed. Re-run p4 first.")
                probs = pred["probs"]
            digest = sha256(pred_path)
        events, env, duration = detect(pose, probs, settings)
    pcm, details = render(events, time, env, duration, samples)
    out = run / "foley" / clip_id
    out.mkdir(parents=True, exist_ok=True)
    wavfile.write(out / "audio.wav", SR, pcm)
    with (out / "events.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in events:
            row.update(clip_id=clip_id, mode=mode)
            if pilot_action:
                row["confidence"] = ""
            writer.writerow(row)
    metadata = dict(clip_id=clip_id, mode=mode, pilot_action=pilot_action, run=run.name,
                    sample_rate=SR, duration_sec=duration, settings=asdict(settings),
                    prediction_sha256=digest, pose_sha256=sha256(pose_path),
                    **details)
    write_json(out / "metadata.json", metadata)
    # Never leave scores beside newly rendered events when no evaluation was requested.
    (out / "metrics.json").unlink(missing_ok=True)
    print(f"{clip_id} [{mode}] {len(events)} events -> {out}")
    return events, time, duration


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="p4 run name, or pilot for a manual action")
    select = p.add_mutually_exclusive_group(required=True)
    select.add_argument("--clip", "--clip-id")
    select.add_argument("--split", choices=["train", "val", "test"])
    p.add_argument("--manifest", type=Path, default=ROOT / "planning" / "manifest.csv")
    p.add_argument("--pilot-action", choices=ACTIONS, help="Bypass classifier for one pilot clip")
    p.add_argument("--samples", type=Path, help="Optional directory of onset-trimmed WAVs")
    p.add_argument("--config", type=Path, help="JSON object overriding Settings thresholds")
    p.add_argument("--evaluate", action="store_true", help="Score scheduled events against annotations")
    p.add_argument("--annotations", type=Path, default=ROOT / "planning" / "events.csv")
    p.add_argument("--tolerance-ms", type=float, default=2000/30)
    args = p.parse_args(argv)
    if args.pilot_action and (args.run != "pilot" or not args.clip):
        p.error("--pilot-action requires --run pilot and one --clip")
    settings = Settings(**json.loads(args.config.read_text(encoding="utf-8"))) if args.config else Settings()
    run = ROOT / "runs" / safe_id(args.run)
    clips = [safe_id(args.clip)] if args.clip else [
        row["clip_id"] for row in get_rows(args.split, path=args.manifest)]
    if not clips:
        p.error(f"No ready clips in {args.split}")
    if args.pilot_action and any(r["split"] == "test" and r["clip_id"].casefold() ==
                                 args.clip.casefold() for r in read_csv(args.manifest)):
        p.error("Reserved test clips cannot be forced to a pilot action")
    test_ids = {r["clip_id"] for r in read_csv(args.manifest) if r["split"] == "test"}
    if test_ids.intersection(clips):
        frozen = json.loads((run.parent / "foley_freeze.json").read_text(encoding="utf-8"))
        if not args.config:
            settings = Settings(**frozen["settings"])
        if asdict(settings) != frozen["settings"] or args.tolerance_ms != frozen["tolerance_ms"]:
            p.error("Test detector settings or tolerance differ from the frozen protocol")
        models = json.loads((run.parent / "freeze.json").read_text(encoding="utf-8"))
        inputs = json.loads((run.parent / "test_inputs.json").read_text(encoding="utf-8"))
        for cid in test_ids.intersection(clips):
            with np.load(run / "predictions" / f"{cid}.npz") as pred:
                if (str(pred["model_signature"]) != models.get(run.name)
                        or str(pred["processed_sha256"]) != inputs["processed_sha256"].get(cid)):
                    p.error("Test output does not match frozen model and poses")
    truth, reports, skipped = {}, [], []
    if args.evaluate:
        for row in read_csv(args.annotations):
            truth.setdefault(row["clip_id"], []).append(row)
    for clip_id in clips:
        events, t, duration = process(clip_id, run, settings, args.pilot_action, args.samples)
        if not args.evaluate:
            continue
        if clip_id not in truth:
            print(f"{clip_id}: no manual annotations, skipping metrics.")
            skipped.append(clip_id)
            continue
        reference = annotations(truth[clip_id], t, duration)
        scores = evaluate(reference, events, args.tolerance_ms/1000)
        scores.update(clip_id=clip_id, timing="scheduled_wav", pilot_action=args.pilot_action)
        write_json(run / "foley" / clip_id / "metrics.json", scores)
        reports.append(scores)
    if args.evaluate and args.split:
        summary = summarize(reports)
        summary.update(split=args.split, timing="scheduled_wav", skipped_clips=skipped,
                       tolerance_ms=args.tolerance_ms,
                       exclusions={s["clip_id"]: s["excluded_types"] for s in reports if s["excluded_types"]})
        write_json(run / "foley" / f"{args.split}_metrics.json", summary)


if __name__ == "__main__":
    main()

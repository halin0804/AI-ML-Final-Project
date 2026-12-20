"""Summarize an existing p4 evaluation without running inference or fitting models."""
import argparse
from collections import Counter

import numpy as np

from utils.manifest import LABELS, ROOT, get_rows, read_csv, safe_id
from utils.models_data import load_json
from utils.models_eval import UNKNOWN, classification_metrics


def load_evidence(run_dir, split):
    """Join by ID, reject stale labels or predictions, and keep abstentions explicit."""
    folder = run_dir / split
    if not (folder / "metrics.json").is_file():
        raise FileNotFoundError(f"Complete p4 --split {split} before diagnosis.")
    summary = load_json(folder / "metrics.json")
    evaluated = read_csv(folder / "clips.csv")
    manifest = {r["clip_id"]: r for r in get_rows((split,))}
    if len(evaluated) != len(manifest) or {r["clip_id"] for r in evaluated} != set(manifest):
        raise ValueError(f"{split} membership differs from the p4 evaluation")
    records = []
    for row in evaluated:
        cid = safe_id(row["clip_id"])
        with np.load(run_dir / "predictions" / f"{cid}.npz", allow_pickle=False) as pred:
            if (str(pred["model_signature"]) != summary["model_signature"]
                    or pred["labels"].tolist() != LABELS):
                raise ValueError(f"{cid}: model or label order changed")
            p = pred["video_probs"].astype(float)
            counts = pred["coverage_count"]
        if (p.shape != (len(LABELS),) or not np.isfinite(p).all() or np.any(p < 0)
                or counts.ndim != 1 or not len(counts) or np.any(counts < 0)):
            raise ValueError(f"{cid}: invalid probabilities or frame coverage")
        covered = int(np.count_nonzero(counts))
        if not np.isclose(p.sum(), float(covered > 0), atol=1e-5):
            raise ValueError(f"{cid}: probability mass and frame coverage disagree")
        first, second = np.argsort(-p, kind="stable")[:2]
        predicted = LABELS[first] if covered else UNKNOWN
        truth = manifest[cid]["action"]
        if (row["true_label"] != truth or row["predicted_label"] != predicted
                or not np.isclose(float(row["coverage"]), covered / len(counts))
                or not np.isclose(float(row["confidence"]), p[first])):
            raise ValueError(f"{cid}: clip summary differs from current inputs")
        records.append(dict(clip_id=cid, subject=manifest[cid]["subject"], true_label=truth,
                            predicted_label=predicted, error=truth != predicted,
                            frames=len(counts), covered=covered, confidence=p[first],
                            second=LABELS[second] if covered else None,
                            margin=p[first] - p[second] if covered else None))
    if classification_metrics(records)["confusion_matrix"] != summary["confusion_matrix"]:
        raise ValueError("Predictions differ from the saved confusion matrix")
    return records


def table(lines, headers, rows):
    def line(values):
        cells = [str(v).replace("|", r"\|").replace("\n", " ") for v in values]
        return "| " + " | ".join(cells) + " |"
    lines.extend([line(headers), line(["---"] * len(headers))])
    lines.extend(line(r) for r in rows)
    lines.append("")


def report(run, split, rows):
    metrics = classification_metrics(rows)
    errors = [r for r in rows if r["error"]]
    abstentions = [r for r in rows if r["predicted_label"] == UNKNOWN]
    pairs = Counter(tuple(sorted([r["true_label"], r["predicted_label"]]))
                    for r in errors if r["predicted_label"] != UNKNOWN)
    covered = sum(r["covered"] for r in rows)
    total = sum(r["frames"] for r in rows)
    partial = [r for r in rows if r["covered"] < r["frames"]]
    abstention_note = (f"The model abstained on {len(abstentions)}. " if abstentions
                       else "There were no abstentions. ")
    lines = [f"# {run} • {'Validation' if split == 'val' else 'Independent test'}", "",
             f"The model classified {len(rows) - len(errors)} of {len(rows)} clips correctly. "
             f"{abstention_note}"
             f"Clip accuracy was {metrics['accuracy']:.1%} and macro F1 was {metrics['macro_f1']:.3f}.",
             "", "## Confused actions", ""]
    if pairs:
        most = max(pairs.values())
        leaders = [" and ".join(k) for k in sorted(pairs) if pairs[k] == most]
        lines += [f"The highest two-way error count was {most} for " + ", ".join(leaders) + ".", ""]
        pair_rows = []
        for (a, b), n in sorted(pairs.items(), key=lambda item: (-item[1], item[0])):
            group = [r for r in errors if {r["true_label"], r["predicted_label"]} == {a, b}]
            forward = sum(r["true_label"] == a for r in group)
            pair_rows.append([a, b, forward, n - forward, n, ", ".join(r["clip_id"] for r in group)])
        table(lines, ["A", "B", "A → B", "B → A", "Total", "Clip IDs"], pair_rows)
    else:
        lines += ["No pair of distinct actions was confused. Abstentions are counted separately below.", ""]
    lines += ["Counts reflect class support. Inspect both directions and the original clips "
              "before proposing a cause.", "", "## Class support and recall", ""]
    table(lines, ["Reference", "Clips", "Errors", "Abstentions", "Recall", "F1"],
          ([name, m["support"], sum(r["true_label"] == name for r in errors),
            sum(r["true_label"] == name for r in abstentions), f"{m['recall']:.1%}", f"{m['f1']:.3f}"]
           for name, m in metrics["per_class"].items()))
    lines += ["## Errors by subject", ""]
    subjects = []
    for subject in sorted({r["subject"] for r in rows}):
        group = [r for r in rows if r["subject"] == subject]
        failed = [r["clip_id"] for r in group if r["error"]]
        subjects.append([subject, len(group), len(failed), f"{len(failed) / len(group):.1%}",
                         ", ".join(failed) or "None"])
    table(lines, ["Subject", "Clips", "Errors", "Error rate", "Error clip IDs"], subjects)
    lines += ["Subject counts alone cannot separate effects of person, action, camera or location.",
              "", "## Coverage", "",
              f"{covered:,} of {total:,} original frames ({covered / total:.1%}) were covered by "
              f"at least one valid classifier window. Uncovered frames occurred in {len(partial)} of {len(rows)} clips.",
              "", "Coverage measures window availability. It gives no frame-level accuracy estimate.", ""]
    if partial:
        table(lines, ["Clip", "Covered frames", "Total frames", "Coverage", "Prediction"],
              ([r["clip_id"], r["covered"], r["frames"], f"{r['covered'] / r['frames']:.1%}",
                r["predicted_label"]] for r in sorted(partial, key=lambda r: r["covered"] / r["frames"])))
    lines += ["## Smallest top-two score gaps", "",
              "Up to five classified clips, ranked by the difference between the two highest "
              "mean window probabilities. Small gaps can occur on correct clips. The scores "
              "have no calibration guarantee.", ""]
    ranked = sorted([r for r in rows if r["margin"] is not None],
                    key=lambda r: (r["margin"], r["clip_id"]))[:5]
    if ranked:
        table(lines, ["Clip", "Reference", "First", "Score", "Second", "Gap"],
              ([r["clip_id"], r["true_label"], r["predicted_label"], f"{r['confidence']:.3f}",
                r["second"], f"{r['margin']:.3f}"] for r in ranked))
    else:
        lines += ["All clips were unclassified.", ""]
    if split == "val":
        lines += ["Review missed clips alongside correct examples of the same action. "
                  "Record one observable difference and test one change on the same validation split."]
    else:
        lines += ["Keep the model fixed. Evaluate later changes on a new independent split."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    run_dir = ROOT / "runs" / safe_id(args.run)
    text = report(args.run, args.split, load_evidence(run_dir, args.split))
    (run_dir / args.split / "diagnosis.md").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()

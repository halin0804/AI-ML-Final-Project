"""Video-level metrics and figures. All windows of a clip count as one vote."""
import csv

import numpy as np

from utils.manifest import LABELS
from utils.models_data import save_json

UNKNOWN = "Unclassified"


def frame_average(time, starts, ends, window_probs):
    """Average windows [start, end) at original PTS. Zero rows mean no coverage."""
    # Sorted end times let prefix sums avoid an N_frames x N_windows matrix.
    first = np.searchsorted(ends, time + 1e-8, side="right")
    stop = np.searchsorted(starts, time + 1e-8, side="right")
    counts = stop - first
    prefix = np.zeros((len(starts) + 1, window_probs.shape[1]), dtype=np.float64)
    np.cumsum(window_probs, axis=0, dtype=np.float64, out=prefix[1:])
    probs = (prefix[stop] - prefix[first]) / np.maximum(counts[:, None], 1)
    return probs.astype(np.float32), counts


def classification_metrics(rows):
    if not rows:
        raise ValueError("Cannot evaluate an empty split")
    predictions = list(LABELS)
    if any(r["predicted_label"] == UNKNOWN for r in rows):
        predictions.append(UNKNOWN)
    cm = np.zeros((len(LABELS), len(predictions)), dtype=np.int64)
    for r in rows:
        cm[LABELS.index(r["true_label"]), predictions.index(r["predicted_label"])] += 1
    per_class = {}
    for i, label in enumerate(LABELS):
        tp, support, predicted = int(cm[i, i]), int(cm[i].sum()), int(cm[:, i].sum())
        per_class[label] = dict(support=support, precision=tp / predicted if predicted else 0.,
                                recall=tp / support if support else 0.,
                                f1=2 * tp / (predicted + support) if predicted + support else 0.)
    return dict(unit="clip", n_clips=len(rows), accuracy=float(np.trace(cm) / len(rows)),
                macro_f1=sum(v["f1"] for v in per_class.values()) / len(LABELS),
                per_class=per_class, true_labels=LABELS, predicted_labels=predictions,
                confusion_matrix=cm.tolist())


def plot_history(history, epoch, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 3.7), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, key, title in zip(axes, ["loss", "acc"], ["Cross-entropy", "Window accuracy"]):
        for split, label, color in (("train", "Train", "#235B90"), ("val", "Validation", "#B34821")):
            ax.plot([r["epoch"] for r in history], [r[f"{split}_{key}"] for r in history],
                    color=color, label=label, linewidth=2, marker=".", markersize=5)
        ax.axvline(epoch, color="#545E67", linestyle="--", alpha=.8, label="Saved epoch")
        ax.set(title=title, xlabel="Epoch")
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False)
    axes[1].set_ylim(-.02, 1.02)
    fig.savefig(path, dpi=160)


def plot_confusion(metrics, split, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 5.5), layout="constrained")
    ax = fig.subplots()
    cm = np.array(metrics["confusion_matrix"])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
    xticks = [s.replace("_", " ") for s in metrics["predicted_labels"]]
    ax.set_xticks(range(len(xticks)), labels=xticks, rotation=25, ha="right")
    ax.set_yticks(range(len(LABELS)), labels=[s.replace("_", " ") for s in LABELS])
    title = "Validation" if split == "val" else "Independent test"
    ax.set(title=f"{title} · {metrics['n_clips']} clips", xlabel="Predicted", ylabel="Reference")
    for (y, x), value in np.ndenumerate(cm):
        ax.text(x, y, str(value), ha="center", va="center", fontsize=13,
                color="white" if value > 0.55 * cm.max() else "#10283E")
    fig.savefig(path, dpi=160)


def save_evaluation(run_dir, split, rows, signature):
    out = run_dir / split
    out.mkdir(parents=True, exist_ok=True)
    metrics = classification_metrics(rows)
    metrics.update(split=split, run=run_dir.name, model_signature=signature)
    for filename, subset in (("clips.csv", rows), ("errors.csv", [r for r in rows if not r["correct"]])):
        with (out / filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(subset)
    plot_confusion(metrics, split, out / "confusion.png")
    save_json(out / "metrics.json", metrics)
    print(f"{run_dir.name} {split} | {len(rows)} clips | "
          f"Accuracy {metrics['accuracy']:.3f} | Macro F1 {metrics['macro_f1']:.3f}")
    return metrics

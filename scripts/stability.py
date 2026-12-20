"""Repeat a 2 x 2 ablation of horizontal hip speed and inverse-frequency loss without touching any test rows."""
import csv
from contextlib import redirect_stdout
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import p3_train_mlp as training
from scripts import p4_predict as scoring
from utils.models_data import RUNS


def main():
    RUNS.mkdir(exist_ok=True, parents=True)
    path = RUNS / "stability.csv"
    if path.exists():
        raise FileExistsError(f"{path} already exists. Keep records and use a clean copy.")
    rows = []
    # Retrain from the same prepared p2 windows for each seed. Only save the summary.
    original_train, original_score = training.RUNS, scoring.RUNS
    try:
        for seed in (42, 43, 44, 45, 46):
            with TemporaryDirectory() as folder:
                training.RUNS = scoring.RUNS = Path(folder)
                with (Path(folder)/"train.log").open("w") as log, redirect_stdout(log):
                    training.train("baseline", seed=seed)
                    training.train("xyz_weighted", balanced=True, seed=seed)
                    training.train("travel", features="travel", seed=seed)
                    training.train("travel_weighted", features="travel", balanced=True, seed=seed)
                    scoring.run_prediction(["baseline", "xyz_weighted", "travel", "travel_weighted"], split="val")
                for name in ("baseline", "xyz_weighted", "travel", "travel_weighted"):
                    f = Path(folder) / name / "val"
                    data = json.loads((f/"metrics.json").read_text())
                    with (f/"errors.csv").open(newline="") as err:
                        errors = ",".join(r["clip_id"] for r in csv.DictReader(err))
                    row = dict(seed=seed, run=name, accuracy=data["accuracy"],
                               macro_f1=data["macro_f1"], errors=errors)
                    rows.append(row)
                    print(row)
    finally:
        training.RUNS, scoring.RUNS = original_train, original_score
    with path.open("x",newline="",encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

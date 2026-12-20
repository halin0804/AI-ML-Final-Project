"""Train the course MLP or a one-layer LSTM on the same p2 split."""
import argparse
import csv

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from utils.manifest import LABELS, get_rows, safe_id
from utils.models_data import (
    DATASET, FEATURES, RUNS, SEQ_LENGTH, extra_scaler,
    load_json, save_json, split_record,
)
from utils.models_eval import plot_history

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42


class ActionMLP(nn.Module):
    """Same Flatten, linear layers and ReLUs as the course baseline."""

    def __init__(self, input_size=30 * 99, num_classes=5):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ActionLSTM(nn.Module):
    def __init__(self, input_size=99, num_classes=5):
        super().__init__()
        self.encoder = nn.LSTM(input_size=input_size, hidden_size=64, batch_first=True)
        self.head = nn.Linear(64, num_classes)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        return self.head(hidden[-1])


def make_model(model_type, dim, n_classes):
    if model_type == "mlp":
        return ActionMLP(SEQ_LENGTH * dim, n_classes)
    if model_type == "lstm":
        return ActionLSTM(dim, n_classes)
    raise ValueError(model_type)


def epoch_pass(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if loss.ndim:
                loss = loss.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss. Check feature scales.")
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def class_weights(y):
    """Total training contribution per class is equal under a fixed batch denominator."""
    counts = torch.bincount(y, minlength=len(LABELS))
    if (counts == 0).any():
        raise ValueError("Missing training class")
    return len(y) / (len(LABELS) * counts.float())


def train(run, features="xyz", model_type="mlp", epochs=EPOCHS, balanced=False, seed=SEED):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    out = RUNS / safe_id(run)
    if out.exists():
        raise FileExistsError(f"{out} exists. Choose a new --run ID to preserve prior work.")
    data = DATASET / features
    if not (data / "dataset.json").is_file():
        raise FileNotFoundError(f"Run python -m scripts.p2_create_dataset --features {features}")
    meta = load_json(data / "dataset.json")
    labels = load_json(data / "labels.json")
    if labels != {name: i for i, name in enumerate(LABELS)}:
        raise ValueError("Label order changed. Run p2 again.")
    if meta["split_map"] != split_record(get_rows(splits=("train", "val")), ("train", "val")):
        raise ValueError("The split changed. Run p2 again.")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train = np.load(data / "X_train.npy")
    x_val = np.load(data / "X_val.npy")
    mean, scale = extra_scaler(x_train)

    def dataset(x, split):
        y = np.load(data / f"y_{split}.npy")
        return TensorDataset(torch.from_numpy((x - mean) / scale), torch.from_numpy(y))

    # Keep the shuffle independent of the model's parameter count.
    train_loader = DataLoader(dataset(x_train, "train"), batch_size=BATCH_SIZE,
                              shuffle=True, generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(dataset(x_val, "val"), batch_size=BATCH_SIZE)
    dim = x_train.shape[-1]
    model = make_model(model_type, dim, len(labels)).to(device)
    criterion = nn.CrossEntropyLoss()
    training_loss = criterion
    if balanced:
        weights = class_weights(train_loader.dataset.tensors[1])
        training_loss = nn.CrossEntropyLoss(weight=weights.to(device), reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    out.mkdir(parents=True)
    config = dict(**meta, run=run, labels=LABELS, model=model_type, dim=dim,
                  parameters=sum(p.numel() for p in model.parameters()),
                  seed=seed, batch_size=BATCH_SIZE, epochs=epochs, lr=LEARNING_RATE,
                  optimizer="Adam", loss="CrossEntropyLoss", device=str(device),
                  torch_version=str(torch.__version__), train_windows=len(x_train),
                  val_windows=len(x_val), mean=mean.tolist(), scale=scale.tolist())
    if balanced:
        config.update(class_weights=weights.tolist(), reduction="fixed_batch_mean")
    print(f"{run}: {model_type} | {features} | {device} | {config['parameters']} parameters")
    best_val_acc = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = epoch_pass(model, train_loader, training_loss, device, optimizer)
        val_loss, val_acc = epoch_pass(model, val_loader, criterion, device)
        history.append(dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                            val_loss=val_loss, val_acc=val_acc))
        print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc:.3f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.3f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            config.update(best_epoch=epoch, best_val_window_acc=val_acc)
            torch.save(model.state_dict(), out / "best.pth")

    save_json(out / "config.json", config)
    with (out / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    plot_history(history, config["best_epoch"], out / "curves.png")
    print(f"Best validation window accuracy: {best_val_acc:.3f} | {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--features", choices=FEATURES, default="xyz")
    parser.add_argument("--model", choices=("mlp", "lstm"), default="mlp")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--balanced", action="store_true", help="Class-weighted train loss based on train windows")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train(args.run, args.features, args.model, args.epochs, args.balanced, args.seed)

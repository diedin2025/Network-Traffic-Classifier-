#!/usr/bin/env python3
"""Train baseline and PyTorch models on the KDD Cup 99 network traffic dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import torch
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DATA_URL = "https://kdd.ics.uci.edu/databases/kddcup99/kddcup.data_10_percent.gz"
FIGSHARE_URL = "https://ndownloader.figshare.com/files/5976042"

COLUMN_NAMES = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
]


class TrafficMLP(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a network traffic classifier with PyTorch."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory used to store the downloaded dataset.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=25000,
        help="Optional sample size to keep training fast on laptops.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="Number of training epochs for the PyTorch model.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for PyTorch training.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Learning rate for Adam.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results.json"),
        help="File path used to store the metrics summary.",
    )
    return parser.parse_args()


def download_dataset(data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = data_dir / "kddcup.data_10_percent.gz"
    fallback_path = data_dir / "kddcup99_openml.csv"
    if dataset_path.exists():
        return dataset_path
    if fallback_path.exists():
        return fallback_path

    try:
        response = requests.get(DATA_URL, timeout=60)
        response.raise_for_status()
        dataset_path.write_bytes(response.content)
        return dataset_path
    except requests.RequestException:
        try:
            response = requests.get(FIGSHARE_URL, timeout=60)
            response.raise_for_status()
            dataset_path.write_bytes(response.content)
            return dataset_path
        except requests.RequestException:
            dataset = fetch_openml(name="KDDCup99", version=1, as_frame=True)
            dataframe = dataset.frame.copy()
            dataframe.to_csv(fallback_path, index=False)
            return fallback_path


def load_dataset(dataset_path: Path, max_rows: int | None) -> pd.DataFrame:
    if dataset_path.suffix == ".gz":
        dataframe = pd.read_csv(
            dataset_path,
            names=COLUMN_NAMES,
            header=None,
            compression="gzip",
        )
    else:
        dataframe = pd.read_csv(dataset_path)
        if "class" in dataframe.columns and "label" not in dataframe.columns:
            dataframe = dataframe.rename(columns={"class": "label"})

    if max_rows is not None and max_rows < len(dataframe):
        dataframe = dataframe.sample(n=max_rows, random_state=42)
    return dataframe.reset_index(drop=True)


def preprocess_data(
    dataframe: pd.DataFrame,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    labels = (dataframe["label"] != "normal.").astype(int)
    features = dataframe.drop(columns=["label"])
    features = pd.get_dummies(features, columns=["protocol_type", "service", "flag"])

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.to_numpy(), dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.to_numpy(), dtype=torch.float32)

    return (
        X_train_tensor,
        X_test_tensor,
        y_train_tensor,
        y_test_tensor,
        X_train_tensor.shape[1],
    )


def evaluate_predictions(y_true: torch.Tensor, y_pred: torch.Tensor) -> dict[str, float]:
    y_true_np = y_true.cpu().numpy()
    y_pred_np = y_pred.cpu().numpy()
    return {
        "accuracy": accuracy_score(y_true_np, y_pred_np),
        "precision": precision_score(y_true_np, y_pred_np, zero_division=0),
        "recall": recall_score(y_true_np, y_pred_np, zero_division=0),
        "f1_score": f1_score(y_true_np, y_pred_np, zero_division=0),
    }


def train_logistic_regression(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
) -> dict[str, float]:
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train.numpy(), y_train.numpy())
    predictions = torch.tensor(model.predict(X_test.numpy()), dtype=torch.float32)
    return evaluate_predictions(y_test, predictions)


def train_pytorch_model(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    input_dim: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> dict[str, float]:
    dataset = TensorDataset(X_train, y_train)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = TrafficMLP(input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_X)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        average_loss = epoch_loss / max(len(dataloader), 1)
        print(f"Epoch {epoch + 1}/{epochs} - loss: {average_loss:.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(X_test)
        predictions = (torch.sigmoid(logits) >= 0.5).float()

    return evaluate_predictions(y_test, predictions)


def save_results(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2))


def main() -> None:
    args = parse_args()

    dataset_path = download_dataset(args.data_dir)
    dataframe = load_dataset(dataset_path, args.max_rows)
    X_train, X_test, y_train, y_test, input_dim = preprocess_data(dataframe)

    print(f"Loaded {len(dataframe)} traffic records.")
    print(f"Training features after encoding: {input_dim}")

    baseline_metrics = train_logistic_regression(X_train, y_train, X_test, y_test)
    pytorch_metrics = train_pytorch_model(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        input_dim=input_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )

    payload = {
        "dataset_rows": len(dataframe),
        "feature_count": input_dim,
        "baseline_logistic_regression": baseline_metrics,
        "pytorch_mlp": pytorch_metrics,
    }

    print("\nBaseline Logistic Regression")
    for key, value in baseline_metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nPyTorch MLP")
    for key, value in pytorch_metrics.items():
        print(f"{key}: {value:.4f}")

    save_results(args.output_json, payload)
    print(f"\nSaved metrics to {args.output_json}")


if __name__ == "__main__":
    main()

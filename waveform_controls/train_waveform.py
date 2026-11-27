"""Tune two compact sequence models on a frozen ECG split and score separately."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
import torch
from torch import nn

from waveform_data import digest, load_waveforms

PARTITIONS = ["training", "calibration", "validation"]
SEED = 2582
EPOCHS = (8, 16, 24)
WIDTHS = (16, 32)
FAMILIES = ("compact_cnn", "dilated_tcn")


def convolution(channels_in, channels_out, size, dilation=1, stride=1):
    return nn.Sequential(
        nn.Conv1d(channels_in, channels_out, size, padding=dilation * (size // 2),
                  dilation=dilation, stride=stride, bias=False),
        nn.BatchNorm1d(channels_out),
        nn.GELU(),
    )


class ResidualTemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.branch = nn.Sequential(
            convolution(width, width, 5, dilation),
            nn.Conv1d(width, width, 5, dilation=dilation, padding=dilation * 2, bias=False),
            nn.BatchNorm1d(width),
        )
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(x + self.branch(x))


class TemporalClassifier(nn.Module):
    def __init__(self, family, width):
        super().__init__()
        stem = convolution(12, width, 9, stride=2)
        if family == "compact_cnn":
            self.features = nn.Sequential(
                stem, convolution(width, width, 7, stride=2),
                convolution(width, width * 2, 5, stride=2),
                convolution(width * 2, width * 2, 5),
            )
            channels = width * 2
        else:
            self.features = nn.Sequential(
                stem, nn.AvgPool1d(2),
                *[ResidualTemporalBlock(width, dilation) for dilation in (1, 2, 4, 8, 16)],
            )
            channels = width
        self.head = nn.Linear(channels * 2, 1)

    def forward(self, x):
        h = self.features(x)
        pooled = torch.cat((h.mean(2), h.amax(2)), dim=1)
        return self.head(pooled).flatten()


def torch_data(data, mean, scale):
    ids, signal, labels = data
    return ids, torch.as_tensor((signal - mean) / scale), torch.as_tensor(labels, dtype=torch.float32)


def evaluate_logits(net, features):
    net.eval()
    with torch.inference_mode():
        return torch.cat([net(x) for x in features.split(64)]).numpy().astype(np.float64)


def fit_calibrator(scores, labels):
    def loss(parameters):
        slope, offset = parameters
        logits = slope * scores + offset
        return np.mean(np.logaddexp(0.0, logits) - labels * logits) + 5e-6 * slope**2

    result = minimize(loss, np.array([1., 0.]), method="L-BFGS-B",
                      bounds=[(1e-6, None), (None, None)])
    if not result.success:
        raise RuntimeError(f"Unable to fit positive-slope calibrator: {result.message}")
    return [float(value) for value in result.x]


def fit_candidate(family, width, train, validation):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    network = TemporalClassifier(family, width)
    opt = torch.optim.AdamW(network.parameters(), lr=1e-3, weight_decay=1e-4)
    loss = nn.BCEWithLogitsLoss()
    _, xx, yy = train
    _, vx, vy = validation
    best = None
    history = []
    started = time.monotonic()
    for epoch in range(1, EPOCHS[-1] + 1):
        network.train()
        cumulative_loss = 0
        for batch in torch.randperm(len(xx), generator=rng).split(32):
            opt.zero_grad(set_to_none=True)
            objective = loss(network(xx[batch]), yy[batch])
            objective.backward()
            opt.step()
            cumulative_loss += objective.item() * len(batch)
        scores = evaluate_logits(network, vx)
        ap = average_precision_score(vy.numpy(), scores)
        history.append({"family": family, "width": width, "epoch": epoch,
                        "train_logloss": cumulative_loss / len(xx), "validation_ap": ap,
                        "selection_epoch": epoch in EPOCHS})
        if epoch in EPOCHS and (best is None or ap > best["validation_ap"]):
            best = {"family": family, "width": width, "epoch": epoch,
                    "validation_ap": ap, "validation_auroc": roc_auc_score(vy.numpy(), scores),
                    "state": {key: value.clone() for key, value in network.state_dict().items()},
                    "parameters": sum(parameter.numel() for parameter in network.parameters())}
    best["train_seconds"] = time.monotonic() - started
    return best, history


def train(args):
    args.out.mkdir(parents=True, exist_ok=True)
    splits, exclusions = load_waveforms(args.root, args.manifest, PARTITIONS)
    mean = splits["training"][1].mean((0, 2), keepdims=True)
    scale = splits["training"][1].std((0, 2), keepdims=True).clip(1e-4)
    tensor = {key: torch_data(value, mean, scale) for key, value in splits.items()}
    pd.DataFrame(exclusions, columns=["partition", "ecg_id", "reason"]).to_csv(
        args.out / "development_exclusions.csv", index=False
    )
    logs, choices, predictions = [], [], []
    for family in FAMILIES:
        candidates = []
        for width in WIDTHS:
            option, history = fit_candidate(family, width, tensor["training"], tensor["validation"])
            candidates.append(option)
            logs.extend(history)
            print(f"{family} width={width}: best fold-9 AP {option['validation_ap']:.5f}", flush=True)
        picked = max(candidates, key=lambda row: row["validation_ap"])
        network = TemporalClassifier(family, picked["width"])
        network.load_state_dict(picked["state"])
        calibration_scores = evaluate_logits(network, tensor["calibration"][1])
        slope, intercept = fit_calibrator(calibration_scores, tensor["calibration"][2].numpy())
        checkpoint = {**picked, "calibration_slope": slope, "calibration_intercept": intercept,
                      "mean": torch.from_numpy(mean), "scale": torch.from_numpy(scale),
                      "manifest_sha256": digest(args.manifest)}
        torch.save(checkpoint, args.out / f"{family}.pt")
        choices.append({key: value for key, value in checkpoint.items()
                        if key not in ("state", "mean", "scale")})
        for partition in ["calibration", "validation"]:
            ids, features, labels = tensor[partition]
            score = evaluate_logits(network, features)
            predictions.extend({"ecg_id": identifier, "partition": partition, "label": int(label),
                                "model": family, "raw_score": raw,
                                "probability": expit(slope * raw + intercept)}
                               for identifier, label, raw in zip(ids, labels.numpy(), score))
    pd.DataFrame(logs).to_csv(args.out / "training_curves.csv", index=False)
    pd.DataFrame(choices).to_csv(args.out / "locked_models.csv", index=False)
    pd.DataFrame(predictions).to_csv(args.out / "development_predictions.csv", index=False)
    pd.DataFrame([{"partition": key, "n": len(labels), "positive": int(labels.sum())}
                  for key, (_, _, labels) in splits.items()]).to_csv(
                      args.out / "development_cohorts.csv", index=False)
    print("Locked two waveform families. Confirmation records were not loaded.", flush=True)


def score(args):
    splits, exclusions = load_waveforms(args.root, args.manifest, [*PARTITIONS, "confirmation"])
    models, predictions = [], []
    for family in FAMILIES:
        model = torch.load(args.out / f"{family}.pt", weights_only=True, map_location="cpu")
        if model["manifest_sha256"] != digest(args.manifest):
            raise ValueError("Confirmation manifest changed since training")
        network = TemporalClassifier(family, model["width"])
        network.load_state_dict(model["state"])
        ids, features, labels = torch_data(splits["confirmation"],
                                          model["mean"].numpy(), model["scale"].numpy())
        labels = labels.numpy().astype(int)
        scores = evaluate_logits(network, features)
        probs = expit(model["calibration_slope"] * scores + model["calibration_intercept"])
        models.append({"model": family, "n": len(labels), "positive": int(labels.sum()),
                       "average_precision": average_precision_score(labels, scores),
                       "auroc": roc_auc_score(labels, scores),
                       "brier": brier_score_loss(labels, probs)})
        predictions.extend({"ecg_id": identifier, "label": label, "model": family,
                            "raw_score": raw, "probability": probability}
                           for identifier, label, raw, probability in zip(ids, labels, scores, probs))
    pd.DataFrame(models).to_csv(args.out / "confirmation_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(args.out / "confirmation_predictions.csv", index=False)
    pd.DataFrame(exclusions, columns=["partition", "ecg_id", "reason"]).to_csv(
        args.out / "all_exclusions.csv", index=False)
    print(pd.DataFrame(models).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "confirm"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("records.csv"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    command = train if args.stage == "train" else score
    command(args)


if __name__ == "__main__":
    main()

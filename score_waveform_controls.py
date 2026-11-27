"""Replay two locked AF waveform checkpoints and score the common evaluable ECGs."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
import torch

from external_data import read_external
from waveforms import read_ptbxl_16


HERE = Path(__file__).resolve().parent
CHECKPOINTS = HERE / "waveform_controls"
sys.path.insert(0, str(CHECKPOINTS))
from train_waveform import FAMILIES, TemporalClassifier, evaluate_logits


def source_waves(ids, root, official):
    waves = [read_ptbxl_16(root / official.loc[int(key), "filename_lr"]) for key in ids]
    return np.stack(waves).transpose(0, 2, 1).astype(np.float32)


def target_waves(ids, root):
    waves = [read_external(root / (key + ".mat"), root / (key + ".hea")) for key in ids]
    return np.stack(waves).transpose(0, 2, 1).astype(np.float32)


def predict(checkpoint, network, signal):
    x = (signal - checkpoint["mean"].numpy()) / checkpoint["scale"].numpy()
    return evaluate_logits(network, torch.as_tensor(x))


def run(source, external, results):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    meta = pd.read_csv(source / "ptbxl_database.csv").set_index("ecg_id")
    reference = pd.read_csv(CHECKPOINTS / "development_reference_predictions.csv")
    partitions = (HERE / "manifests/historical_partitions.csv").read_bytes()
    output = results / "waveform_controls"
    output.mkdir(exist_ok=True, parents=True)
    predictions, replay, metrics = [], [], []
    frames, signals = {}, {}
    for cohort in ["internal", "external"]:
        frame = pd.read_csv(results / cohort / "predictions.csv", dtype={"record_id": str})
        if frame.record_id.duplicated().any():
            raise ValueError("Cohort contains duplicate record IDs")
        frames[cohort] = frame[["record_id", "label"]].copy()
        signals[cohort] = (source_waves(frame.record_id, source, meta) if cohort == "internal"
                           else target_waves(frame.record_id, external))
    for name in FAMILIES:
        checkpoint = torch.load(CHECKPOINTS / (name + ".pt"), map_location="cpu", weights_only=True)
        if checkpoint["manifest_sha256"] != sha256(partitions).hexdigest():
            raise ValueError("Development manifest differs from the checkpoint's training manifest")
        net = TemporalClassifier(name, checkpoint["width"])
        net.load_state_dict(checkpoint["state"])
        check = reference[(reference.model == name) & (reference.partition == "calibration")].sort_values("ecg_id")
        observed = predict(checkpoint, net, source_waves(check.ecg_id, source, meta))
        max_error = float(np.max(np.abs(observed - check.raw_score.to_numpy())))
        if max_error > 2e-4:
            raise ValueError(f"{name} fails source score replay, max abs error {max_error}")
        replay.append({"model": name, "source_replay_n": len(check), "max_abs_logit_error": max_error,
                       "tolerance": 2e-4, "torch": str(torch.__version__)})
        for cohort, frame in frames.items():
            raw = predict(checkpoint, net, signals[cohort])
            probability = expit(checkpoint["calibration_slope"] * raw + checkpoint["calibration_intercept"])
            predictions.append(frame.assign(cohort=cohort, model=name, raw_score=raw, probability=probability))
            y = frame.label.to_numpy()
            metrics.append({"cohort":cohort, "model":name, "n":len(y), "positives":y.sum(),
                            "ap":average_precision_score(y, raw), "auroc":roc_auc_score(y, raw),
                            "brier":brier_score_loss(y, probability), "log_loss":log_loss(y, probability)})
    pd.DataFrame(replay).to_csv(output / "checkpoint_replay.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("external", type=Path)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    run(args.source, args.external, args.results)

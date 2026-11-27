"""Load signed PTB-XL headers and physical waveforms for a locked manifest."""
import ast
import hashlib

import numpy as np
import pandas as pd

RELEASE_CHECKSUM_SHA256 = "b7224b92b341511ec3ceb13dc6652079b2c36a06504bcb49506f157f51dc695d"

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", *[f"V{k}" for k in range(1, 7)]]


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def checksum_manifest(root):
    path = root / "SHA256SUMS.txt"
    require_digest(path, RELEASE_CHECKSUM_SHA256)
    signatures = {}
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            checksum, name = line.split(maxsplit=1)
            signatures[name.strip().removeprefix("./").removeprefix("*")] = checksum
    return signatures


def require_digest(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"Release SHA-256 mismatch: {path}")
    return actual


def read_waveform(stem):
    header = stem.with_suffix(".hea").read_text().splitlines()
    layout = header[0].split()
    if layout[:4] != [stem.name, "12", "100", "1000"]:
        raise ValueError("Unexpected waveform layout")
    entries = [line.split() for line in header[1:13]]
    if any(row[0] != stem.name + ".dat" or row[1] != "16"
           or row[2] != "1000.0(0)/mV" for row in entries):
        raise ValueError("Unsupported waveform encoding")
    indices = [row[-1].upper() for row in entries]
    if set(indices) != set(LEADS):
        raise ValueError("Nonstandard lead set")
    waveform = np.fromfile(stem.with_suffix(".dat"), dtype="<i2").reshape(1000, 12)
    return (waveform[:, [indices.index(lead) for lead in LEADS]].T / 1000).astype(np.float32)


def load_waveforms(root, manifest_path, split_names):
    """Load only named partitions, checking release hashes before interpreting contents."""
    checksums = checksum_manifest(root)
    require_digest(root / "ptbxl_database.csv", checksums["ptbxl_database.csv"])
    release = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    locked = pd.read_csv(manifest_path)
    if locked.ecg_id.duplicated().any():
        raise ValueError("Manifest contains duplicate ECG IDs")
    locked = locked[locked.partition.isin(split_names)]
    locked = locked.assign(split_order=locked.partition.map(split_names.index)).sort_values(
        ["split_order", "ecg_id"]
    )
    patient = release.loc[locked.ecg_id, "patient_id"]
    if patient.isna().any() or patient.duplicated().any():
        raise ValueError("Missing or duplicated patient in selected partitions")
    items = {name: [] for name in split_names}
    hashes = {}
    exclusions = []
    for row in locked.itertuples(index=False):
        r = release.loc[row.ecg_id]
        if r.filename_lr != row.filename_lr or r.strat_fold != row.strat_fold:
            raise ValueError(f"Recorded provenance differs from manifest: {row.ecg_id}")
        header = row.filename_lr + ".hea"
        raw = row.filename_lr + ".dat"
        require_digest(root / header, checksums[header])
        raw_hash = require_digest(root / raw, checksums[raw])
        previous = hashes.setdefault(raw_hash, (row.partition, row.ecg_id))
        if previous[0] != row.partition:
            exclusions.append({"partition": row.partition, "ecg_id": row.ecg_id,
                               "reason": f"Exact waveform duplicate of {previous[1]}"})
            continue
        try:
            x = read_waveform(root / row.filename_lr)
        except ValueError as exc:
            exclusions.append({"partition": row.partition, "ecg_id": row.ecg_id, "reason": str(exc)})
            continue
        label = int("AFIB" in ast.literal_eval(r.scp_codes))
        items[row.partition].append((row.ecg_id, x, label))
    output = {}
    for name, rows in items.items():
        identifiers, waves, labels = zip(*rows, strict=True)
        if len(set(labels)) != 2:
            raise ValueError(f"Need two classes in {name}")
        output[name] = (np.array(identifiers), np.stack(waves), np.array(labels))
    return output, exclusions

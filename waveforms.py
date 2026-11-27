"""Read verified PTB-XL records and derive temporal and spectrogram features."""
import hashlib
import numpy as np
from scipy.signal import stft

LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
BANDS = ((0.5, 3), (3, 6), (6, 12), (12, 25), (25, 45))
def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_checksums(root):
    checksums = {}
    for line in (root / "SHA256SUMS.txt").read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        checksums[name.removeprefix("*").removeprefix("./")] = checksum
    return checksums


def require_digest(root, path, checksums):
    name = path.relative_to(root).as_posix()
    if digest(path) != checksums[name]:
        raise ValueError(f"Official digest mismatch for {name}")


def extract(signal):
    """Return standardized-amplitude temporal and local-spectral descriptors."""
    if signal.shape != (1000, 12) or not np.isfinite(signal).all():
        raise ValueError("Expected 1000 finite samples in each of 12 leads")
    if np.any(signal.std(axis=0) <= 1e-8):
        raise ValueError("Flat lead")
    z = (signal - signal.mean(axis=0)) / signal.std(axis=0)
    differences = np.abs(np.diff(z, axis=0))
    lags = [20, 40, 60, 80, 100, 120, 150, 180]
    correlations = [np.mean(z[:-lag] * z[lag:], axis=0) for lag in lags]
    blocks = [np.mean(part**2, axis=0) for part in np.split(z, 10)]
    temporal = np.concatenate([differences.mean(axis=0), *correlations, *blocks])
    frequency, _, spectrum = stft(z.T, fs=100, nperseg=200, noverlap=100,
                                  boundary=None, padded=False)
    power = np.abs(spectrum) ** 2
    log_bands = np.stack([np.log(np.mean(power[:, (frequency >= low) & (frequency < high)],
                                        axis=1) + 1e-10) for low, high in BANDS], axis=1)
    spectral = np.concatenate([log_bands.mean(axis=2).ravel(),
                               log_bands.std(axis=2).ravel()])
    interaction = (temporal.reshape(19, 12)[1:9].T[:, :, None] *
                   log_bands.mean(axis=2)[:, None, :]).ravel()
    return temporal, spectral, interaction


def read_ptbxl_16(record):
    """Read the documented PTB-XL 100 Hz, format-16 uncompressed WFDB layout."""
    lines = record.with_suffix(".hea").read_text().splitlines()
    if lines[0].split() != [record.name, "12", "100", "1000"]:
        raise ValueError(f"Unsupported PTB-XL header for {record.name}")
    fields = [line.split() for line in lines[1:13]]
    if len(fields) != 12 or any(f[0] != record.name + ".dat" or f[1] != "16"
                                or f[2] != "1000.0(0)/mV" for f in fields):
        raise ValueError(f"Unsupported PTB-XL lead encoding for {record.name}")
    names = [f[-1].upper() for f in fields]
    if set(names) != set(LEADS):
        raise ValueError(f"Unexpected leads for {record.name}")
    raw = np.fromfile(record.with_suffix(".dat"), dtype="<i2").reshape(1000, 12)
    if np.any(raw == -32768):
        raise ValueError("Missing waveform values")
    return raw[:, [names.index(lead) for lead in LEADS]].astype(np.float64) / 1000



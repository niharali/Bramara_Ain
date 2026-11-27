"""Decode and resample physical-unit waveforms in the Chinese ECG release."""
import hashlib
import re
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly
from waveforms import LEADS

AFIB = 164889003
OTHER_RHYTHMS = {
    426177001, 426783006, 427084000, 164890007, 427393009,
    426761007, 713422000, 233896004, 233897008, 195101003,
}
def read_external(path, header):
    lines = header.read_text().splitlines()[1:13]
    fields = [line.split() for line in lines]
    names = [parts[-1].upper() for parts in fields]
    if len(names) != 12 or set(names) != set(LEADS):
        raise ValueError("lead_layout")
    raw = loadmat(path, variable_names=["val"])["val"]
    if raw.shape != (12, 5000) or not np.issubdtype(raw.dtype, np.integer) or (raw == -32768).any():
        raise ValueError("waveform_shape_or_values")
    gains, baselines = [], []
    for parts in fields:
        gain = re.fullmatch(r"(\d+(?:\.\d+)?)(?:\((-?\d+)\))?/mV", parts[2])
        if parts[:2] != [path.name, "16+24"] or gain is None or float(gain[1]) <= 0:
            raise ValueError("unsupported_WFDB_encoding")
        gains.append(float(gain[1]))
        baselines.append(int(gain[2] if gain[2] is not None else parts[4]))
    signal = (raw.T.astype(np.float64) - baselines) / gains
    signal = signal[:, [names.index(name) for name in LEADS]]
    return resample_poly(signal, 1, 5, axis=0, window=("kaiser", 5.0), padtype="constant")


def signal_key(signal):
    return hashlib.sha256(np.round(signal, decimals=3).astype("<f8").tobytes()).hexdigest()



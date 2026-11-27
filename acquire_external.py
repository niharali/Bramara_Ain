"""Freeze 500 unobserved external record paths and download verified waveforms."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np
import pandas as pd
from acquire import HERE, fetch
from waveforms import source_checksums

BASE = "https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/1.0.0"
CHECKSUM_SHA = "dfad0c26a276ce7e450e5002051f4c749304552d9add4d592928bbdcb6e4f31c"

def freeze(index):
    previous = set()
    for n in (600, 400):
        previous.update(pd.read_csv(HERE / f"manifests/external_previous_{n}.csv").record_path)
    if len(previous) != 1000:
        raise ValueError("Historical external record counts changed")
    frame = sorted(k[:-4] for k in index if k.endswith(".hea") and k[:-4]+".mat" in index and k[:-4] not in previous)
    ids = np.random.default_rng(936417).choice(frame, 500, replace=False)
    return pd.DataFrame({"record_path":ids, "frame_size":len(frame)})

def acquire(root, workers):
    root.mkdir(parents=True, exist_ok=True)
    fetch("SHA256SUMS.txt",root,{"SHA256SUMS.txt":CHECKSUM_SHA},BASE)
    index = source_checksums(root)
    records = freeze(index)
    manifest = HERE/"manifests/external_reserved_500.csv"
    if manifest.exists():
        pd.testing.assert_frame_equal(records,pd.read_csv(manifest))
    else:
        records.to_csv(manifest,index=False)
    names = ["ConditionNames_SNOMED-CT.csv"]+[stem+ext for stem in records.record_path for ext in (".hea",".mat")]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,_ in enumerate(pool.map(partial(fetch,root=root,hashes=index,base=BASE),names),1):
            if i % 100 == 0:
                print(f"Verified {i}/{len(names)} files",flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers",type=int,default=16)
    args = parser.parse_args()
    acquire(args.root,args.workers)

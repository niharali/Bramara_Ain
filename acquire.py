"""Download and verify the frozen PTB-XL release and manifest recordings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import threading
import time
import urllib.request
import pandas as pd
from waveforms import digest, source_checksums

HERE = Path(__file__).resolve().parent
BASE = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3"
CHECKSUM_SHA = "b7224b92b341511ec3ceb13dc6652079b2c36a06504bcb49506f157f51dc695d"

def fetch(name, root, hashes, base=BASE):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and digest(path) == hashes[name]:
        return
    temp = path.with_name(f"{path.name}.{threading.get_ident()}.part")
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{base}/{name}", timeout=30) as response:
                temp.write_bytes(response.read())
            if digest(temp) != hashes[name]:
                raise ValueError(f"Checksum mismatch for {name}")
            temp.replace(path)
            return
        except (OSError, ValueError):
            temp.unlink(missing_ok=True)
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)

def acquire(root, stage, workers):
    root.mkdir(exist_ok=True, parents=True)
    fetch("SHA256SUMS.txt", root, {"SHA256SUMS.txt": CHECKSUM_SHA})
    hashes = source_checksums(root)
    for name in ("ptbxl_database.csv", "scp_statements.csv"):
        fetch(name, root, hashes)
    dev = pd.read_csv(HERE / "manifests/historical_partitions.csv")
    target = pd.read_csv(HERE / "manifests/reserved_confirmation.csv")
    records = dev[dev.partition.ne("confirmation")] if stage == "development" else target
    names = [stem + suffix for stem in records.filename_lr for suffix in (".hea", ".dat")]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(partial(fetch, root=root, hashes=hashes), names), 1):
            if i % 200 == 0:
                print(f"Verified {i}/{len(names)} files", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("development", "confirmation"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    acquire(args.root, args.stage, args.workers)

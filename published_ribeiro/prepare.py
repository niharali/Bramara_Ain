"""Obtain the primary released weights, validation subset source and high-resolution PTB data."""
import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from acquire import acquire, fetch
from waveforms import source_checksums

ARCHIVES = (
    ('https://zenodo.org/records/3765717/files/model.zip?download=1',
     '82cdf807d3ed9dbdf664a66466fb4589', 'model/model.hdf5',
     '93232c0dcecf2ac62cfa17758b86beb6bbf1fff36a4fb228f383b03af181a661'),
    ('https://zenodo.org/records/3765780/files/data.zip?download=1',
     'cef8fe457abf4b8f66a34dc1269b4ced', 'data/ecg_tracings.hdf5',
     '8fd09d8ead1305ef086bb5df8583ee28f69d91c4262c5133488c3345e9c257a8'),
)
REFERENCE = 'https://raw.githubusercontent.com/antonior92/automatic-ecg-diagnosis/403934867cea25a85b54faca025ac65b1ac18a45/dnn_predicts/model.npy'
REFERENCE_SHA = '125c30aa6dcaf18a91a285877c52ba0b0e2edcb7dfc4bc9cc099cacd9bea69bd'


def checksum(path, algo='sha256'):
    with path.open('rb') as f:
        return hashlib.file_digest(f, algo).hexdigest()


def retrieve(url, target, expected, algorithm):
    if target.exists() and checksum(target, algorithm) == expected:
        return
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with urllib.request.urlopen(url, timeout=180) as response, temp.open('wb') as out:
            shutil.copyfileobj(response, out)
        if checksum(temp, algorithm) != expected:
            raise ValueError(f"Checksum mismatch for {url}")
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def unpack_weights_and_reference(cache):
    cache.mkdir(exist_ok=True, parents=True)
    for url, expected, member, member_sha in ARCHIVES:
        target = cache / member
        if target.exists() and checksum(target) == member_sha:
            continue
        archive = cache / (Path(member).stem + '.zip')
        retrieve(url, archive, expected, 'md5')
        target.parent.mkdir(exist_ok=True, parents=True)
        with ZipFile(archive) as zf, zf.open(member) as src:
            with NamedTemporaryFile(dir=target.parent,delete=False) as tmp:
                temp = Path(tmp.name)
                shutil.copyfileobj(src, tmp)
            try:
                if checksum(temp) != member_sha:
                    raise ValueError(f"Unexpected member hash for {member}")
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)
    retrieve(REFERENCE, cache/'ref.npy', REFERENCE_SHA, 'sha256')


def get_native_ptb(root, workers):
    acquire(root, 'confirmation', workers)
    records = pd.read_csv(HERE.parent/'manifests/reserved_confirmation.csv')
    meta = pd.read_csv(root/'ptbxl_database.csv').set_index('ecg_id')
    names = [stem+ext for stem in meta.loc[records.ecg_id, 'filename_hr'] for ext in ('.hea', '.dat')]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(partial(fetch,root=root,hashes=source_checksums(root)), names))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('ptb',type=Path)
    parser.add_argument('--workers',type=int,default=16)
    args=parser.parse_args()
    unpack_weights_and_reference(args.cache)
    get_native_ptb(args.ptb,args.workers)

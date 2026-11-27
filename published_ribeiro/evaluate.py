"""Apply Ribeiro et al.'s unchanged compiled graph and weights to the two locked cohorts."""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import h5py
import numpy as np
import pandas as pd
import tensorflow as tf
import tf_keras
from scipy.io import loadmat
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bootstrap import weighted_rank_stats
from waveforms import source_checksums, require_digest
from vendor.preprocess import all_leads, preprocess_ecg


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def physical_waveform(root, stem, checksums, external):
    header = root / (stem + ".hea")
    data = root / (stem + (".mat" if external else ".dat"))
    for path in (header, data):
        require_digest(root, path, checksums)
    lines = header.read_text().splitlines()
    if lines[0].split()[1:4] != ["12", "500", "5000"]:
        raise ValueError(f"Unexpected acquisition shape {stem}")
    if external:
        raw = loadmat(data, variable_names=['val'])['val']
    else:
        raw = np.fromfile(data, dtype='<i2').reshape(5000, 12).T
    if raw.shape != (12, 5000) or np.any(raw == -32768):
        raise ValueError(f"Unexpected signal {stem}")
    names, gains, baselines = [], [], []
    for line in lines[1:13]:
        details = line.split()
        if details[0] != data.name or details[1] != ('16+24' if external else '16'):
            raise ValueError(f"Unsupported encoding {stem}")
        gain = re.fullmatch(r'(\d+(?:\.\d+)?)(?:\((-?\d+)\))?/mV', details[2])
        if gain is None or float(gain[1]) <= 0:
            raise ValueError(f"Invalid gain {stem}")
        names.append({'I': 'DI', 'II': 'DII', 'III': 'DIII'}.get(details[-1].upper(), details[-1].upper()))
        gains.append(float(gain[1]))
        baselines.append(float(gain[2] if gain[2] is not None else details[4]))
    if set(names) != set(all_leads) or len(names) != 12:
        raise ValueError(f"Unexpected leads {stem}")
    physical_mv = (raw - np.asarray(baselines)[:, None]) / np.asarray(gains)[:, None]
    result, rate, lead_order = preprocess_ecg(
        physical_mv, 500, names, new_freq=400, new_len=4096, scale=1, use_all_leads=True)
    if rate != 400 or lead_order != all_leads or result.shape != (12, 4096):
        raise AssertionError("Published input shape or lead order changed")
    return result.T.astype(np.float32)


def forward(model, waveforms, gain=1):
    out = []
    for i in range(0, len(waveforms), 8):
        batch = waveforms[i:i+8] * np.float32(gain)
        out.append(model(batch, training=False).numpy())
    scores = np.concatenate(out)
    if scores.shape != (len(waveforms), 6) or not np.isfinite(scores).all():
        raise ValueError("Incomplete pretrained predictions")
    return scores


def verify_model(model, cache):
    ids = np.linspace(0, 826, 64, dtype=int)
    with h5py.File(cache / 'data/ecg_tracings.hdf5') as f:
        sample = f['tracings'][ids].astype(np.float32)
    published = np.load(cache / 'ref.npy')[ids]
    absolute_errors = np.abs(forward(model, sample) - published)
    verification = {"n_code_test":len(ids), "n_outputs":int(absolute_errors.size),
                    "maximum_absolute_error":float(absolute_errors.max()),
                    "mean_absolute_error":float(absolute_errors.mean()),
                    "tolerance":0.0002,
                    "tensorflow":tf.__version__, "tf_keras":tf_keras.__version__,
                    "checkpoint_sha256":sha256(cache / 'model/model.hdf5'),
                    "reference_npy_sha256":sha256(cache / 'ref.npy')}
    if verification["maximum_absolute_error"] > verification["tolerance"]:
        raise ValueError(f"Released predictions not reproduced: {verification}")
    return verification


def report(scores, cohort, seed):
    y = scores['label'].to_numpy()
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(y), np.repeat(1/len(y),len(y)), size=4000)
    nt = weights @ y
    weights = weights[(nt > 0) & (nt < len(y))]
    def metrics(prob):
        return np.array([average_precision_score(y, prob), roc_auc_score(y, prob)])
    raw_hybrid = scores['hybrid_score'].to_numpy()
    hybrid_metric = metrics(raw_hybrid)
    hybrid_boot = weighted_rank_stats(raw_hybrid, y, weights)
    rows = []
    for name in ('ribeiro_mV','ribeiro_2x_mV'):
        p = scores[name].to_numpy()
        m = metrics(p)
        b = weighted_rank_stats(p,y,weights)
        interval = np.quantile(b,[.025,.975],axis=0)
        delta = hybrid_boot-b
        delta_ci = np.quantile(delta,[.025,.975],axis=0)
        record = dict(cohort=cohort,model=name,records=len(y),positives=int(y.sum()),
                      valid_bootstrap=len(weights),uncalibrated_brier=brier_score_loss(y,p))
        for j,metric in enumerate(('AP','AUROC')):
            record.update({metric:m[j],metric+'_low':interval[0,j],metric+'_high':interval[1,j],
                           'hybrid_'+metric:hybrid_metric[j],'hybrid_minus_model_'+metric:hybrid_metric[j]-m[j],
                           'delta_'+metric+'_low':delta_ci[0,j],'delta_'+metric+'_high':delta_ci[1,j]})
        rows.append(record)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('ptb',type=Path)
    p.add_argument('chinese',type=Path)
    args = p.parse_args()
    results = HERE / 'results'
    results.mkdir(exist_ok=True)
    model = tf_keras.models.load_model(args.cache/'model/model.hdf5', compile=False)
    checks = verify_model(model,args.cache)
    (results/'reference_verification.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Verified',checks,flush=True)
    ptb_meta = pd.read_csv(args.ptb/'ptbxl_database.csv').set_index('ecg_id')
    rows = []
    for cohort,root,n,seed in [('internal',args.ptb,350,34801),('external',args.chinese,475,34802)]:
        base = pd.read_csv(HERE.parent/'results'/cohort/'predictions.csv')
        if len(base)!=n or not base.record_id.is_unique: raise ValueError(f"Cohort mismatch {cohort}")
        stems = base.record_id if cohort=='external' else ptb_meta.loc[base.record_id,'filename_hr']
        hashes = source_checksums(root)
        x = np.stack([physical_waveform(root,stem,hashes,cohort=='external') for stem in stems])
        df = base[['record_id','label','agreement_pool']].rename(columns={'agreement_pool':'hybrid_score'}).copy()
        for name,gain in [('ribeiro_mV',1),('ribeiro_2x_mV',2)]:
            df[name] = forward(model,x,gain)[:,4]
        df.to_csv(results/(cohort+'_predictions.csv'),index=False)
        rows.extend(report(df,cohort,seed))
        pd.DataFrame(rows).to_csv(results/'metrics.csv',index=False)
        print(pd.DataFrame(rows)[['cohort','model','AP','AUROC','hybrid_AP','hybrid_AUROC']].to_string(index=False),flush=True)


if __name__ == '__main__':
    main()

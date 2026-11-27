"""Train and lock on source data, then evaluate the two fresh cohorts separately."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from acquire import HERE
from analysis import analyze
from cohorts import external, internal
from model import (LAMBDAS, all_scores, calibrate, component_scores, estimator,
                   feature_sets, pool)
from waveforms import digest

def timestamp():
    return datetime.now(timezone.utc).isoformat()

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True)+"\n")

def fingerprint():
    names = ["PROTOCOL.md","run.py","model.py","cohorts.py","waveforms.py","rhythm.py","analysis.py",
             "external_data.py","acquire.py","acquire_external.py","bootstrap.py"]
    names.extend(str(p.relative_to(HERE)) for p in sorted((HERE/"manifests").glob("*")))
    return {name:digest(HERE/name) for name in names}

def fit(root, output):
    if (output/"source_lock.json").exists():
        raise FileExistsError("Use a fresh output directory to repeat source training")
    rows,morphology,rhythm,excluded,hashed = internal(root,"development")
    draws = rows.groupby(["partition","label"]).size().rename("n").reset_index()
    draws.to_csv(output/"development_counts.csv",index=False)
    pd.DataFrame(excluded,columns=["record_id","reason"]).to_csv(output/"development_exclusions.csv",index=False)
    source_matrix = feature_sets(morphology,rhythm)
    train = rows.partition.eq("training").to_numpy()
    valid = rows.partition.eq("validation").to_numpy()
    calibration = rows.partition.eq("calibration").to_numpy()
    labels = rows.label.to_numpy()
    settings = json.loads((HERE/"manifests/selection.json").read_text())["settings"]
    if len(labels[train])!=600 or labels[train].sum()!=240:
        raise ValueError("Historical training sample changed")
    models, fits = {}, []
    for name,setting in settings.items():
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter("always",ConvergenceWarning)
            models[name] = estimator(name,setting).fit(source_matrix[name][train],labels[train])
        fits.append({"model":name,"setting":setting,"convergence_warning":any(
            isinstance(w.message,ConvergenceWarning) for w in observed)})
    pd.DataFrame(fits).to_csv(output/"component_fits.csv",index=False)
    _,p,q = component_scores(models,morphology[valid],rhythm[valid])
    trials = pd.DataFrame([{"lambda":lam,"validation_ap":average_precision_score(labels[valid],pool(p,q,lam))}
                           for lam in LAMBDAS])
    trials.to_csv(output/"lambda_trials.csv",index=False)
    lam = float(trials.loc[trials.validation_ap.idxmax(),"lambda"])
    scores,_ = all_scores(models,morphology[calibration],rhythm[calibration],lam)
    fitted_calibrators = {name:calibrate(rank,labels[calibration]) for name,rank in scores.items()}
    pd.DataFrame.from_dict(fitted_calibrators,orient="index").rename_axis("model").to_csv(output/"calibration.csv")
    val_scores,q = all_scores(models,morphology[valid],rhythm[valid],lam)
    analyze(rows.loc[valid].reset_index(drop=True),val_scores,q,fitted_calibrators,output/"validation",0,False)
    bundle = {"models":models, "calibration":fitted_calibrators, "lambda":lam,"source_signal_hashes":sorted(hashed)}
    joblib.dump(bundle,output/"source_fit.joblib",compress=3)
    lock = {"locked_utc":timestamp(),"lambda":lam, "identity":fingerprint(),
            "source_fit_sha256":digest(output/"source_fit.joblib"),
            "validation_trials":trials.to_dict(orient="records"),"settings":settings}
    write_json(output/"source_lock.json",lock)
    print("Source locked",lock["locked_utc"],"lambda",lam,flush=True)

def evaluate(source_root, external_root, output, stage):
    lock = json.loads((output/"source_lock.json").read_text())
    if lock["identity"] != fingerprint() or lock["source_fit_sha256"] != digest(output/"source_fit.joblib"):
        raise ValueError("Code, manifests, protocol, or model changed since source-only lock")
    bundle = joblib.load(output/"source_fit.joblib")
    target = output/stage
    if (target/"metrics.csv").exists():
        raise FileExistsError("Use a new output directory for a replay")
    target.mkdir(exist_ok=True,parents=True)
    if stage=="internal":
        rows,mor,rr,excluded,hashed = internal(source_root,"confirmation")
        if set(bundle["source_signal_hashes"]) & hashed:
            raise ValueError("Rounded waveform overlaps development")
        write_json(target/"signal_hashes.json",sorted(hashed))
        seed = 731802
    else:
        previous = set(json.loads((output/"internal/signal_hashes.json").read_text()))
        rows,mor,rr,excluded = external(external_root, previous | set(bundle["source_signal_hashes"]))
        seed = 731803
    ranks,q = all_scores(bundle["models"],mor,rr,bundle["lambda"])
    pd.DataFrame(excluded,columns=["record_id","reason"]).to_csv(target/"exclusions.csv",index=False)
    summary = analyze(rows,ranks,q,bundle["calibration"],target,seed)
    write_json(target/"evaluation.json",{"timestamp_utc":timestamp(),"source_lock_sha256":digest(output/"source_lock.json"),
               "n_scored":len(rows),"n_excluded":len(excluded),"n_positive":int(rows.label.sum()),"seed":seed})
    print(stage,summary[["ap","auroc","brier"]].round(4).to_string(),flush=True)

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fit","internal","external"])
    parser.add_argument("--ptb",type=Path,required=True)
    parser.add_argument("--external",type=Path)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=2):
        if args.stage=="fit":
            fit(args.ptb,args.out)
        else:
            evaluate(args.ptb,args.external,args.out,args.stage)

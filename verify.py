"""Independently replay stored metrics/bootstrap code and check model locks."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score,brier_score_loss,confusion_matrix,roc_auc_score)
from acquire import HERE
from bootstrap import weighted_rank_stats
from model import ABLATIONS,BASELINES,CANDIDATE
from run import fingerprint
from waveforms import digest

def verify(output):
    lock=json.loads((output/"source_lock.json").read_text())
    assert lock["identity"]==fingerprint()
    assert lock["source_fit_sha256"]==digest(output/"source_fit.joblib")
    names=(*BASELINES,CANDIDATE,*ABLATIONS)
    checked=0
    for target in ["validation","internal","external"]:
        metrics=pd.read_csv(output/target/"metrics.csv").set_index("model")
        pred=pd.read_csv(output/target/"predictions.csv")
        assert pred.record_id.is_unique and set(metrics.index)==set(names)
        assert pred.agreement.between(0,1).all()
        for model in names:
            y=pred.label.to_numpy();s=pred[model].to_numpy();p=pred[model+"_prob"].to_numpy()
            check=[average_precision_score(y,s),roc_auc_score(y,s),brier_score_loss(y,p)]
            np.testing.assert_allclose(check,metrics.loc[model,["ap","auroc","brier"]],atol=1e-12)
            confusion=confusion_matrix(y,p>=metrics.loc[model,"threshold"],labels=[0,1]).ravel()
            np.testing.assert_array_equal(confusion,metrics.loc[model,["tn","fp","fn","tp"]].to_numpy())
            checked+=3
        if target=="validation":
            continue
        pairs=pd.read_csv(output/target/"paired.csv")
        assert len(pairs)==20
        for pair in pairs.itertuples():
            np.testing.assert_allclose(pair.difference,metrics.loc[CANDIDATE,pair.metric]-metrics.loc[pair.baseline,pair.metric],atol=1e-12)
            assert pair.familywise_low<=pair.ci95_low<=pair.ci95_high<=pair.familywise_high
    # Independent scikit-learn sample-weight check with deliberate tied scores.
    y=np.array([0,0,1,0,1,1,0])
    scores=np.array([.35,.35,.7,.9,.7,.1,.35])
    weights=np.array([[2,0,1,1,2,0,3],[1,1,1,1,1,1,1]])
    reference=[[average_precision_score(y,scores,sample_weight=w),roc_auc_score(y,scores,sample_weight=w)] for w in weights]
    np.testing.assert_allclose(weighted_rank_stats(scores,y,weights),reference,atol=1e-12)
    for target in ["internal","external"]:
        m=pd.read_csv(output/"multirhythm"/target/"metrics.csv").set_index(["model","label"])
        p=pd.read_csv(output/"multirhythm"/target/"predictions.csv")
        for model in ["cnn","logistic"]:
            for label in ["AFIB","SR","SBRAD","STACH"]:
                y,s=p["label_"+label],p[model+"_"+label]
                np.testing.assert_allclose([average_precision_score(y,s),roc_auc_score(y,s)],
                                           m.loc[(model,label),["ap","auroc"]],atol=1e-12)
                checked+=2
    print(f"Verified {checked} stored model–metric values, confusion matrices, 40 paired contrasts, source locks and tied-score bootstrap.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    args=parser.parse_args()
    verify(args.out)

"""Compute point estimates, paired uncertainty, operating points and subgroup counts."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, log_loss,
                             roc_auc_score)
from bootstrap import weighted_rank_stats
from model import BASELINES, CANDIDATE

def analyze(metadata, scores, quality, calibration, out, seed, bootstrap=True):
    out.mkdir(exist_ok=True,parents=True)
    labels = metadata.label.to_numpy()
    if set(labels)!={0,1}:
        raise ValueError("Need two classes")
    predictions = metadata.copy().assign(agreement=quality)
    metrics, paired = [], []
    draws = {}
    if bootstrap:
        weights = np.random.default_rng(seed).multinomial(len(labels),np.full(len(labels),1/len(labels)),size=4000)
        positives = weights@labels
        weights = weights[(positives>0)&(positives<len(labels))]
    for name, rank in scores.items():
        cal = calibration[name]
        prob = expit(rank*cal["slope"]+cal["intercept"])
        predictions[name] = rank
        predictions[name+"_prob"] = prob
        predicted = prob>=cal["threshold"]
        tn,fp,fn,tp = confusion_matrix(labels,predicted,labels=[0,1]).ravel()
        row = {"model":name,"n":len(labels),"positives":labels.sum(),"ap":average_precision_score(labels,rank),
               "auroc":roc_auc_score(labels,rank),"brier":brier_score_loss(labels,prob),"log_loss":log_loss(labels,prob),
               "threshold":cal["threshold"],"tn":tn,"fp":fp,"fn":fn,"tp":tp,
               "sensitivity":tp/(tp+fn),"specificity":tn/(tn+fp),"ppv":tp/(tp+fp) if tp+fp else np.nan}
        if bootstrap:
            draws[name] = weighted_rank_stats(rank,labels,weights)
            for col,metric in enumerate(["ap","auroc"]):
                row[metric+"_low"], row[metric+"_high"] = np.quantile(draws[name][:,col],[.025,.975])
        metrics.append(row)
    frame = pd.DataFrame(metrics).set_index("model")
    for other in BASELINES if bootstrap else ():
        for i,metric in enumerate(["ap","auroc"]):
            delta = draws[CANDIDATE][:,i]-draws[other][:,i]
            low,high,flow,fhigh = np.quantile(delta,[.025,.975,.025/20,1-.025/20])
            paired.append({"candidate":CANDIDATE,"baseline":other,"metric":metric,
                           "difference":frame.loc[CANDIDATE,metric]-frame.loc[other,metric],
                           "ci95_low":low,"ci95_high":high,"familywise_low":flow,"familywise_high":fhigh,
                           "bootstrap_draws":len(delta)})
    predictions.to_csv(out/"predictions.csv",index=False)
    frame.to_csv(out/"metrics.csv")
    if paired:
        pd.DataFrame(paired).to_csv(out/"paired.csv",index=False)
    rows = []
    for lower,upper in [(0,.25),(.25,.5),(.5,.75),(.75,1.00001)]:
        keep = (quality>=lower)&(quality<upper)
        y = labels[keep]
        rows.append({"agreement_low":lower, "agreement_high":min(upper,1), "n":len(y), "positives":y.sum(),
                     "mean_agreement":quality[keep].mean() if keep.any() else np.nan,
                     "ap":average_precision_score(y,scores[CANDIDATE][keep]) if len(set(y))==2 else np.nan})
    pd.DataFrame(rows).to_csv(out/"agreement_groups.csv",index=False)
    return frame

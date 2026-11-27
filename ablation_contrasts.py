"""Descriptive paired differences between the locked candidate and fixed ablations."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from bootstrap import weighted_rank_stats
from model import ABLATIONS,CANDIDATE
from acquire import HERE

def run(output):
    for stage,seed in (("internal",731802),("external",731803)):
        target=output/stage
        data=pd.read_csv(target/"predictions.csv")
        y=data.label.to_numpy()
        weights=np.random.default_rng(seed).multinomial(len(y),np.full(len(y),1/len(y)),size=4000)
        counts=weights@y
        weights=weights[(counts>0)&(counts<len(y))]
        candidate=data[CANDIDATE].to_numpy()
        reference=weighted_rank_stats(candidate,y,weights)
        rows=[]
        for alternative in ABLATIONS:
            score=data[alternative].to_numpy()
            delta=reference-weighted_rank_stats(score,y,weights)
            for i,(metric,fn) in enumerate([("ap",average_precision_score),("auroc",roc_auc_score)]):
                low,high=np.quantile(delta[:,i],[.025,.975])
                rows.append({"comparison":"agreement_pool_minus_ablation","ablation":alternative,"metric":metric,
                             "difference":fn(y,candidate)-fn(y,score),"low":low,"high":high,"draws":len(delta)})
        pd.DataFrame(rows).to_csv(target/"ablation_contrasts.csv",index=False)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    run(parser.parse_args().out)

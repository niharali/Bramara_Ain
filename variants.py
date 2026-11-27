"""Estimate fixed-model AF performance in cardiac diagnostic and rhythm strata."""
import argparse
import ast
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from bootstrap import weighted_rank_stats
from model import CANDIDATE
from acquire import HERE

def summarize(frame,mask,name,seed):
    subset=frame[mask]
    y=subset.label.to_numpy()
    s=subset[CANDIDATE].to_numpy()
    result={"stratum":name,"n":len(y),"positive":int(y.sum()),"negative":len(y)-int(y.sum())}
    if len(np.unique(y))<2 or min(y.sum(),len(y)-y.sum())<2:
        return result|{"estimated":False,"reason":"fewer_than_two_per_class"}
    weights=np.random.default_rng(seed).multinomial(len(y),np.full(len(y),1/len(y)),size=4000)
    pos=weights@y
    weights=weights[(pos>0)&(pos<len(y))]
    interval=np.quantile(weighted_rank_stats(s,y,weights),[.025,.975],axis=0)
    return result|{"estimated":True,"reason":"","ap":average_precision_score(y,s),
                   "ap_low":interval[0,0],"ap_high":interval[1,0],"auroc":roc_auc_score(y,s),
                   "auroc_low":interval[0,1],"auroc_high":interval[1,1],"draws":len(weights)}

def run(ptb,ext,output):
    internal=pd.read_csv(output/"internal/predictions.csv")
    data=pd.read_csv(ptb/"ptbxl_database.csv").set_index("ecg_id")
    statements=pd.read_csv(ptb/"scp_statements.csv",index_col=0)
    diagnostic=statements.loc[statements.diagnostic.eq(1),"diagnostic_class"].dropna().to_dict()
    groups=[set(diagnostic[x] for x in ast.literal_eval(data.loc[int(record),"scp_codes"]) if x in diagnostic)
            for record in internal.record_id]
    rows=[]
    for i,code in enumerate(["NORM","MI","STTC","CD","HYP"]):
        rows.append(summarize(internal,np.array([code in group for group in groups]),code,40121+i))
    pd.DataFrame(rows).to_csv(output/"internal/diagnostic_strata.csv",index=False)
    external=pd.read_csv(output/"external/predictions.csv")
    tags=[]
    for record in external.record_id:
        dx=next(l[4:] for l in (ext/(record+".hea")).read_text().splitlines() if l.startswith("#Dx:"))
        tags.append(set(map(int,dx.split(","))))
    rows=[]
    for i,(name,code) in enumerate([("sinus_rhythm",426783006),("sinus_bradycardia",426177001),
                                     ("sinus_tachycardia",427084000),("atrial_flutter",164890007)]):
        selected=external.label.eq(1).to_numpy()|np.array([code in t for t in tags])
        rows.append(summarize(external,selected,name,40126+i))
    pd.DataFrame(rows).to_csv(output/"external/rhythm_contrasts.csv",index=False)
    threshold = pd.read_csv(output/"calibration.csv").set_index("model").loc[CANDIDATE,"threshold"]
    flags = external[CANDIDATE+"_prob"].ge(threshold)
    flutter = np.array([164890007 in values for values in tags])
    error_table = external.assign(flutter=flutter,flagged=flags).groupby(["label","flutter","flagged"]).size()
    error_table.rename("n").reset_index().to_csv(output/"external/flutter_operating_point.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ptb",type=Path,required=True)
    p.add_argument("--external",type=Path,required=True)
    p.add_argument("--out",type=Path,default=HERE/"results")
    args=p.parse_args()
    run(args.ptb,args.external,args.out)

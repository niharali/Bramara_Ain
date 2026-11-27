"""Run the frozen secondary multilabel CNN and one-vs-rest feature baseline."""
import argparse
import ast
import copy
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from acquire import HERE
from bootstrap import weighted_rank_stats
from cohorts import internal
from external_data import read_external
from rhythm import rhythm_features
from run import timestamp,write_json
from waveforms import digest,extract,read_ptbxl_16

LABELS = ("AFIB","SR","SBRAD","STACH")
CODES = (164889003,426783006,426177001,427084000)
SEED = 173956

class MultirhythmCNN(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [12,16,32,48]
        layers = []
        for i,kernel in enumerate((15,9,7)):
            layers.extend([nn.Conv1d(channels[i],channels[i+1],kernel,stride=2,padding=kernel//2),
                           nn.GroupNorm(4,channels[i+1]),nn.ReLU()])
        self.encoder = nn.Sequential(*layers)
        self.output = nn.Linear(96,len(LABELS))

    def forward(self,x):
        z = self.encoder(x)
        return self.output(torch.cat([z.mean(dim=2), z.amax(dim=2)],dim=1))

def load_xy(rows,ptb,ext):
    official = pd.read_csv(ptb/"ptbxl_database.csv").set_index("ecg_id")
    traces,features,tags = [],[],[]
    for row in rows.itertuples(index=False):
        if row.partition=="external":
            stem = ext/str(row.record_id)
            signal = read_external(stem.with_suffix(".mat"),stem.with_suffix(".hea"))
            dx = next(l[4:] for l in stem.with_suffix(".hea").read_text().splitlines() if l.startswith("#Dx:"))
            coded = set(map(int,dx.split(",")))
            y = [int(code in coded) for code in CODES]
        else:
            source = official.loc[int(row.record_id)]
            signal = read_ptbxl_16(ptb/source.filename_lr)
            coded = ast.literal_eval(source.scp_codes)
            y = [int(label in coded) for label in LABELS]
        temporal,spectral,_ = extract(signal)
        features.append(np.r_[temporal,spectral,rhythm_features(signal)])
        traces.append(((signal-signal.mean(axis=0))/np.maximum(signal.std(axis=0),1e-8)).T)
        tags.append(y)
    return torch.from_numpy(np.array(traces,dtype="float32")),np.asarray(features),np.asarray(tags)

def logits(model,x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(batch) for batch in x.split(64)]).numpy()

def fit(ptb,primary,out):
    if (out/"lock.json").exists():
        raise FileExistsError("Use fresh secondary model output")
    manifest = pd.read_csv(HERE/"manifests/historical_partitions.csv").query("partition in ['training','validation']")
    exclusions = pd.read_csv(primary/"development_exclusions.csv")
    manifest = manifest[~manifest.ecg_id.isin(exclusions.record_id)].rename(columns={"ecg_id":"record_id"})
    x,feat,y = load_xy(manifest,ptb,None)
    train = manifest.partition.eq("training").to_numpy()
    val = manifest.partition.eq("validation").to_numpy()
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    model = MultirhythmCNN()
    weights = np.sqrt((train.sum()-y[train].sum(axis=0))/y[train].sum(axis=0))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights,dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    dataset = TensorDataset(x[train],torch.tensor(y[train],dtype=torch.float32))
    loader = DataLoader(dataset,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    log,best,best_weights = [],-1,None
    for epoch in range(1,31):
        model.train()
        training_loss = 0.
        for bx,by in loader:
            opt.zero_grad()
            loss = loss_fn(model(bx),by)
            loss.backward()
            opt.step()
            training_loss += loss.item()*len(bx)
        pred = logits(model,x[val])
        aps = [average_precision_score(y[val,i],pred[:,i]) for i in range(4)]
        macro = float(np.mean(aps))
        log.append({"epoch":epoch,"train_loss":training_loss/train.sum(),"validation_macro_ap":macro,
                    **dict(zip(LABELS,aps))})
        if macro>best:
            best,epoch_best,best_weights = macro,epoch,copy.deepcopy(model.state_dict())
    pd.DataFrame(log).to_csv(out/"epochs.csv",index=False)
    torch.save(best_weights,out/"cnn.pt")
    models=[]
    for i in range(4):
        lr = make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True,add_indicator=True),
                           StandardScaler(),LogisticRegression(C=1,max_iter=2000))
        lr.fit(feat[train],y[train,i],logisticregression__sample_weight=np.where(y[train,i],weights[i],1.))
        models.append(lr)
    joblib.dump(models,out/"logistic.joblib",compress=3)
    pd.DataFrame({"label":LABELS,"training_positive":y[train].sum(axis=0),
                  "validation_positive":y[val].sum(axis=0),"loss_weight":weights}).to_csv(out/"source_labels.csv",index=False)
    lock={"locked_utc":timestamp(),"epoch":epoch_best,"validation_macro_ap":best,
          "source_lock_sha256":digest(primary/"source_lock.json"),"script_sha256":digest(Path(__file__)),
          "protocol_sha256":digest(HERE/"SECONDARY_PROTOCOL.md"),"cnn_sha256":digest(out/"cnn.pt"),
          "logistic_sha256":digest(out/"logistic.joblib")}
    write_json(out/"lock.json",lock)
    print("Locked multiclass experiment",lock,flush=True)

def evaluate(ptb,ext,primary,out,stage):
    lock = json.loads((out/"lock.json").read_text())
    for field,path in [("source_lock_sha256",primary/"source_lock.json"),("script_sha256",Path(__file__)),
                       ("protocol_sha256",HERE/"SECONDARY_PROTOCOL.md"),("cnn_sha256",out/"cnn.pt"),("logistic_sha256",out/"logistic.joblib")]:
        if digest(path)!=lock[field]:
            raise ValueError(f"Secondary lock mismatch: {field}")
    target = out/stage
    if (target/"metrics.csv").exists():
        raise FileExistsError("Use fresh secondary output to replay")
    target.mkdir(exist_ok=True,parents=True)
    rows = pd.read_csv(primary/stage/"predictions.csv")[["record_id","partition"]]
    x,feat,y = load_xy(rows,ptb,ext)
    model = MultirhythmCNN()
    model.load_state_dict(torch.load(out/"cnn.pt",weights_only=True,map_location="cpu"))
    all_predictions={"cnn":logits(model,x),"logistic":np.column_stack([
        lr.decision_function(feat) for lr in joblib.load(out/"logistic.joblib")])}
    weights=np.random.default_rng(49468 if stage=="internal" else 49469).multinomial(len(rows),np.full(len(rows),1/len(rows)),size=4000)
    npositives = weights@y
    valid = ((npositives>0)&(npositives<len(rows))).all(axis=1)
    weights = weights[valid]
    summary,draws=[],{}
    for name,pred in all_predictions.items():
        model_draws=[]
        for i,label in enumerate(LABELS):
            rows[f"label_{label}"]=y[:,i]
            rows[f"{name}_{label}"]=pred[:,i]
            sampled = weighted_rank_stats(pred[:,i],y[:,i],weights)
            model_draws.append(sampled)
            summary.append({"model":name,"label":label,"n":len(y),"positive":y[:,i].sum(),
                            "ap":average_precision_score(y[:,i],pred[:,i]),"auroc":roc_auc_score(y[:,i],pred[:,i]),
                            "ap_low":np.quantile(sampled[:,0],.025),"ap_high":np.quantile(sampled[:,0],.975),
                            "auroc_low":np.quantile(sampled[:,1],.025),"auroc_high":np.quantile(sampled[:,1],.975)})
        draws[name]=np.stack(model_draws)
        macro = draws[name].mean(axis=0)
        record = pd.DataFrame(summary).query("model==@name")
        summary.append({"model":name,"label":"macro","n":len(y),"positive":np.nan,"ap":record.ap.mean(),
                        "auroc":record.auroc.mean(),"ap_low":np.quantile(macro[:,0],.025),
                        "ap_high":np.quantile(macro[:,0],.975),"auroc_low":np.quantile(macro[:,1],.025),
                        "auroc_high":np.quantile(macro[:,1],.975)})
    frame = pd.DataFrame(summary)
    difference = draws['cnn']-draws['logistic']
    difference = np.concatenate([difference,difference.mean(axis=0,keepdims=True)])
    pairs=[]
    for i,label in enumerate((*LABELS,"macro")):
        pts=frame[frame.label==label].set_index("model")
        for j,metric in enumerate(["ap","auroc"]):
            delta=difference[i,:,j]
            pairs.append({"contrast":"cnn_minus_logistic","label":label,"metric":metric,
                          "difference":pts.loc["cnn",metric]-pts.loc["logistic",metric],
                          "low":np.quantile(delta,.025),"high":np.quantile(delta,.975),"bootstrap_draws":len(weights)})
    frame.to_csv(target/"metrics.csv",index=False)
    pd.DataFrame(pairs).to_csv(target/"paired.csv",index=False)
    rows.to_csv(target/"predictions.csv",index=False)
    print(stage,frame[["model","label","positive","ap","auroc"]].round(4).to_string(index=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["fit","internal","external"])
    p.add_argument("--ptb",type=Path,required=True)
    p.add_argument("--external",type=Path)
    p.add_argument("--primary",type=Path,default=HERE/"results")
    p.add_argument("--out",type=Path,default=HERE/"results/multirhythm")
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        if args.stage=="fit":
            fit(args.ptb,args.primary,args.out)
        else:
            evaluate(args.ptb,args.external,args.primary,args.out,args.stage)

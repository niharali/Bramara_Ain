"""Render vector and raster figures directly from per-record predictions."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from acquire import HERE
from model import BASELINES,CANDIDATE

NAMES = {"logistic":"Logistic regression","svm":"RBF SVM", "forest":"Morphology RF",
         "extra_trees":"Extremely randomized trees","boosting":"Morphology boosting",
         "mlp":"Morphology MLP","rhythm_forest":"Rhythm RF","hybrid_forest":"Early-fusion RF",
         "hybrid_boosting":"Early-fusion boosting","hybrid_average":"Equal-probability fusion",
         CANDIDATE:"Agreement-gated pool","constant_gate":"Constant gate","rhythm_without_fallback":"No morphology fallback",
         "without_early_fusion":"No early-fusion branch","probability_pool":"Probability pooling"}
COHORTS={"internal":"PTB-XL confirmation","external":"Chinese external cohort"}
COLOR={CANDIDATE:"#006C75","rhythm_forest":"#C26A20","hybrid_boosting":"#5B518D","hybrid_forest":"#609351"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"svg.fonttype":"none","axes.titleweight":"bold"})

def save(fig,path):
    for ext in [".png",".svg"]:
        fig.savefig(path.with_suffix(ext),dpi=300,bbox_inches="tight",facecolor="white")
    plt.close(fig)

def plot(results,out):
    out.mkdir(parents=True,exist_ok=True)
    metric={k:pd.read_csv(results/k/"metrics.csv").set_index("model") for k in COHORTS}
    pred={k:pd.read_csv(results/k/"predictions.csv") for k in COHORTS}
    fig,axes=plt.subplots(1,2,figsize=(9.0,3.75),layout="constrained",sharey=True)
    for ax,(key,title) in zip(axes,COHORTS.items()):
        data=pred[key]
        for name in (CANDIDATE,"rhythm_forest","hybrid_boosting"):
            prec,rec,_=precision_recall_curve(data.label,data[name])
            ax.step(rec,prec,where="post",linewidth=1.65 if name==CANDIDATE else 1.0,
                    alpha=1 if name==CANDIDATE else .78,color=COLOR[name],
                    label=f"{NAMES[name]} ({metric[key].loc[name,'ap']:.3f})")
        ax.axhline(data.label.mean(),color="#666666",lw=.85,linestyle="--",label="AF prevalence")
        ax.set(xlabel="Recall",title=f"{title} ({data.label.sum()} / {len(data)} AF)",xlim=(-.012,1.012),ylim=(-.012,1.02))
        ax.legend(fontsize=7.5,loc="lower left",frameon=True,framealpha=.95)
    axes[0].set_ylabel("Precision")
    save(fig,out/"precision_recall")

    fig,axes=plt.subplots(1,2,figsize=(9.4,4.5),sharey=True,sharex=True,layout="constrained")
    order=list(BASELINES)[::-1]
    for ax,(key,title) in zip(axes,COHORTS.items()):
        data=pd.read_csv(results/key/"paired.csv").query("metric=='ap'").set_index("baseline").loc[order]
        for i,row in enumerate(data.itertuples()):
            ax.plot([row.familywise_low,row.familywise_high],[i,i],lw=.8,color="#9DA8B0")
            ax.plot([row.ci95_low,row.ci95_high],[i,i],lw=2,color="#37606B")
            ax.plot(row.difference,i,"o",ms=4.4,color="#006C75")
        ax.axvline(0,color="#3A3A3A",lw=1,ls="--")
        ax.grid(axis="y",lw=.35,color=".9")
        ax.set(yticks=np.arange(len(order)),yticklabels=[NAMES[s] for s in order],xlabel="Average precision difference",title=title)
    fig.legend(handles=[Line2D([0],[0],color="#37606B",lw=2,label="95% paired"),
                        Line2D([0],[0],color="#9DA8B0",lw=.8,label="Familywise adjusted")],
               loc="outside lower center",ncols=2,frameon=False)
    save(fig,out/"paired_precision")

    fig,axes=plt.subplots(1,2,figsize=(8.5,3.8),layout="constrained",sharey=True)
    for ax,(key,title) in zip(axes,COHORTS.items()):
        data=pred[key]
        ax.plot([0,1],[0,1],ls="--",color=".6",lw=1,label="Ideal")
        for name in (CANDIDATE,"rhythm_forest","hybrid_boosting"):
            probs=data[name+"_prob"]
            # Equal-frequency groups avoid empty high-risk bins under low prevalence.
            bins=pd.qcut(probs,q=6,duplicates="drop")
            summary=data.assign(prob=probs,bin=bins).groupby("bin",observed=True).agg(
                mean_pred=("prob","mean"),obs=("label","mean"),n=("label","size"))
            ax.plot(summary.mean_pred,summary.obs,marker="o",ms=3.5,color=COLOR[name],lw=1.4,label=NAMES[name])
        ax.set(xlim=(-.02,1),ylim=(-.02,1),title=title,xlabel="Mean calibrated probability")
        ax.legend(fontsize=7,loc="upper left",frameon=False)
    axes[0].set_ylabel("Observed AF proportion")
    save(fig,out/"calibration")

    choices=[CANDIDATE,"constant_gate","rhythm_without_fallback","without_early_fusion","probability_pool"]
    fig,axes=plt.subplots(1,2,figsize=(8.7,3.25),sharey=True,layout="constrained")
    for ax,(key,title) in zip(axes,COHORTS.items()):
        data=metric[key].loc[choices[::-1]]
        pos=np.arange(len(data))
        ax.hlines(pos,data.ap_low,data.ap_high,color="#748D97",lw=1.5)
        ax.scatter(data.ap,pos,color=["#006C75" if n==CANDIDATE else "#475465" for n in data.index],s=26,zorder=4)
        ax.set(yticks=pos,yticklabels=[NAMES[n] for n in data.index],xlim=(0,1),
               title=title,xlabel="Average precision (95% interval)")
        ax.grid(axis="x",color=".9",lw=.6)
    save(fig,out/"component_ablations")

    figure,axes=plt.subplots(1,2,figsize=(9.1,3.35),layout="constrained",sharex=True)
    for ax,key,file,title in zip(axes,COHORTS,["diagnostic_strata.csv","rhythm_contrasts.csv"],
                                 ["PTB-XL diagnostic strata","External negative rhythm groups"]):
        data=pd.read_csv(results/key/file).iloc[::-1]
        pos=np.arange(len(data))
        ax.hlines(pos,data.auroc_low,data.auroc_high,color="#82939C",lw=1.6)
        ax.scatter(data.auroc,pos,color="#006C75",s=26,zorder=4)
        ax.set(xlim=(.35,1.025),yticks=pos,yticklabels=[x.replace("_"," ").capitalize() if key=="external" else x for x in data.stratum],
               xlabel="AUROC (95% interval)",title=title)
        ax.axvline(.5,ls="--",color=".5",lw=.9)
    save(figure,out/"phenotype_transfer")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=HERE/"results")
    p.add_argument("--out",type=Path,default=HERE/"figures")
    args=p.parse_args()
    plot(args.results,args.out)

"""Reproduce manuscript illustrations and descriptive score audits without model fitting."""
from pathlib import Path
import argparse
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
COHORTS = {"internal": "PTB-XL patients", "external": "External ECG records"}
MODELS = {"agreement_pool": "Gated hybrid", "rhythm_forest": "Rhythm forest",
          "hybrid_boosting": "Early-fusion booster"}
COLORS = ["#006b71", "#8f4730", "#515087"]


def finish(fig, name, destination):
    fig.tight_layout()
    fig.savefig(destination / (name + ".png"), dpi=220, bbox_inches="tight")
    fig.savefig(destination / (name + ".svg"), bbox_inches="tight")
    plt.close(fig)


def main(results, figures):
    figures.mkdir(exist_ok=True, parents=True)
    output = results / "paper_diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    for fmt in ["png", "svg"]:
        subprocess.run(["dot", "-T" + fmt, "-Gdpi=160", str(HERE / "gated_pipeline.dot"),
                        "-o", str(figures / ("gated_pipeline." + fmt))], check=True)
    frames = {key: pd.read_csv(results / key / "predictions.csv") for key in COHORTS}
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.titleweight":"bold",
                         "axes.spines.top":False, "axes.spines.right":False})
    # Gate transfer function, showing the assumed scales separately from observations.
    x = np.linspace(0, 0.6, 130)
    fig, ax = plt.subplots(figsize=(6.6, 3))
    for dc, color in zip([0, 1, 2, 3, 6], [*COLORS, "#47762c", "#705c4c"]):
        ax.plot(x, np.exp(-dc/3-x/.15), label=f"Count range {dc}", color=color)
    ax.set(xlabel="Range of median R–R interval (s)", ylabel="Agreement q", ylim=(0,1.05))
    ax.legend(frameon=False, ncol=2)
    finish(fig, "supp_gate_response", figures)
    # Score distributions: individual positives superimposed on matched class distributions.
    fig, axes = plt.subplots(1,2,figsize=(7.5,3),sharey=True)
    for ax,(cohort,d) in zip(axes, frames.items()):
        classes=[d.loc[d.label==k,"agreement_pool"].to_numpy() for k in [0,1]]
        violins=ax.violinplot(classes, positions=[0,1],showmedians=True)
        for shape,color in zip(violins["bodies"], ["#9fafa9",COLORS[0]]):
            shape.set_facecolor(color);shape.set_alpha(.6)
        rng=np.random.default_rng(421)
        ax.scatter(1+rng.uniform(-.07,.07,len(classes[1])),classes[1],s=8,color=COLORS[0],alpha=.9)
        ax.set(title=COHORTS[cohort], xticks=[0,1],xticklabels=["Other rhythm","AF"])
    axes[0].set_ylabel("Gated hybrid raw score")
    finish(fig,"supp_score_distribution", figures)
    # Recall as a function of how many of the highest-scoring records are reviewed.
    fig, axes = plt.subplots(1,2,figsize=(7.8,3.2),sharey=True)
    workload=[]
    for ax,(cohort,d) in zip(axes,frames.items()):
        for (model,label),color in zip(MODELS.items(),COLORS):
            ranking=d.sort_values([model,"record_id"],ascending=[False,True],kind="stable")
            k=np.arange(1,len(d)+1)
            recall=ranking.label.cumsum().to_numpy()/d.label.sum()
            ax.step(k/len(d),recall,where="post",label=label,color=color)
            for fraction in [.05,.1,.2]:
                n=int(np.ceil(fraction*len(d)))
                count=int(ranking.label.iloc[:n].sum())
                workload.append(dict(cohort=cohort,model=model,review_fraction=fraction,
                                     reviewed=n,detected=count,recall=count/d.label.sum(),ppv=count/n))
        ax.set(xlim=(0,.30), ylim=(0,1.025), title=COHORTS[cohort],xlabel="Highest-ranked records reviewed")
        ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    axes[0].set_ylabel("Fraction of AF records found")
    axes[1].legend(fontsize=7,frameon=False,loc="lower right")
    finish(fig,"supp_review_yield", figures)
    pd.DataFrame(workload).to_csv(output/"review_workload.csv",index=False)
    # How the hybrid changes individual AF-positive ranks relative to a rhythm-only model.
    fig, axes=plt.subplots(1,2,figsize=(7.8,3.25),sharex=True,sharey=True)
    rankdiff=[]
    for ax,(cohort,d) in zip(axes,frames.items()):
        positive=d.label.eq(1)
        ranks={model:d[model].rank(ascending=False,method="average") for model in MODELS}
        x=ranks["rhythm_forest"][positive]/len(d)*100
        y=ranks["agreement_pool"][positive]/len(d)*100
        ax.plot([0,100],[0,100],ls="--",c="#6b6b6b",lw=1)
        ax.scatter(x,y,c=d.loc[positive,"agreement"],cmap="viridis",s=26,vmin=0,vmax=1,edgecolors="none")
        upper=max(max(x),max(y))
        ax.set(title=COHORTS[cohort], xlabel="Rhythm forest rank (% of cohort)")
        rankdiff.append(pd.DataFrame({"cohort":cohort,"record_id":d.loc[positive,"record_id"],
                           "rhythm_percent_rank":x,"hybrid_percent_rank":y,"agreement":d.loc[positive,"agreement"]}))
    cap=max(max(max(df.rhythm_percent_rank),max(df.hybrid_percent_rank)) for df in rankdiff)+2
    axes[0].set(xlim=(0,cap),ylim=(0,cap),ylabel="Hybrid rank (% of cohort)")
    finish(fig,"supp_positive_ranks", figures)
    pd.concat(rankdiff).to_csv(output/"positive_rank_changes.csv",index=False)
    # Retained predictors are assessed at the same source-selected binary operating points.
    grouped=[]
    for k in frames:
        a=pd.read_csv(results/k/"metrics.csv").set_index("model")
        for model in MODELS:
            row=a.loc[model]
            grouped.append(dict(cohort=k,model=model,tn=int(row.tn),fp=int(row.fp),fn=int(row.fn),tp=int(row.tp),
                                ppv=row.ppv,sensitivity=row.sensitivity,specificity=row.specificity))
    counts=pd.DataFrame(grouped)
    counts.to_csv(output/"selected_operating_points.csv",index=False)
    fig, axes = plt.subplots(1,2,figsize=(7.6,2.9),sharey=True)
    for ax,(key,grp) in zip(axes,counts.groupby("cohort",sort=False)):
        t=np.arange(len(grp)); b=.22
        for j,metric in enumerate(["sensitivity","specificity","ppv"]):
            ax.bar(t+(j-1)*b,grp[metric],b,label=metric.upper() if metric=="ppv" else metric.title(),color=COLORS[j])
        ax.set(title=COHORTS[key],xticks=t,xticklabels=["Gate","Rhythm","Early fusion"],ylim=(0,1.05))
    axes[0].set_ylabel("Observed fraction")
    axes[1].legend(fontsize=7,frameon=False,loc="lower left")
    finish(fig,"supp_operating_points", figures)
    # Score behavior under the source probability map as a function of predicted risk.
    calrows=[]
    for k,d in frames.items():
        for model in MODELS:
            p=d[model+"_prob"]
            for left,right in zip([0,.05,.10,.25,.5],[.05,.10,.25,.5,1.00001]):
                keep=(p>=left)&(p<right)
                if keep.any():
                    calrows.append(dict(cohort=k,model=model,low=left,high=min(1,right),n=int(keep.sum()),
                                        positive=int(d.loc[keep,"label"].sum()),predicted_mean=p[keep].mean(),
                                        observed_mean=d.loc[keep,"label"].mean()))
    pd.DataFrame(calrows).to_csv(output/"fixed_probability_bins.csv",index=False)
    # Historical stress test values were published in the preceding archived experiment.
    old=pd.read_csv(HERE/"historical_evidence/historical_noise_sensitivity.csv")
    fig, ax=plt.subplots(figsize=(6.8,3.2))
    names=["clean","white 0.025 mV","white 0.050 mV","white 0.100 mV","wander 0.100 mV"]
    for family,label,color in [("boosting","Morphology booster",COLORS[2]),("rhythm_forest","Rhythm forest",COLORS[1]),
                               ("hybrid_boosting","Early-fusion booster",COLORS[0])]:
        f=old[old.model==family].set_index("condition").loc[names]
        ax.plot(range(5),f.ap,marker="o",label=label,color=color)
    ax.set(xticks=range(5),xticklabels=["Clean","White\n0.025 mV","White\n0.050 mV","White\n0.100 mV","Wander\n0.100 mV"],
           ylabel="Average precision",ylim=(0,1))
    ax.legend(fontsize=8,frameon=False,ncol=3,loc="lower center")
    finish(fig,"supp_historical_noise", figures)
    wf=pd.read_csv(results/"waveform_controls/metrics.csv")
    fig,axes=plt.subplots(1,2,figsize=(7.6,3),sharey=True)
    for ax,(key,grp) in zip(axes,wf.groupby("cohort",sort=False)):
        a=pd.read_csv(results/key/"metrics.csv").set_index("model")
        names=["Gated hybrid","CNN","Dilated TCN"]
        points=[(a.loc["agreement_pool","ap"],a.loc["agreement_pool","auroc"])]+grp.set_index("model").loc[["compact_cnn","dilated_tcn"],["ap","auroc"]].to_numpy().tolist()
        t=np.arange(3)
        for j,(metric,color) in enumerate(zip(["AP","AUROC"],COLORS)):
            ax.bar(t+(j-.5)*.34,[pair[j] for pair in points],.34,color=color,label=metric)
        ax.set(title=COHORTS[key],xticks=t,xticklabels=names,ylim=(0,1.04))
    axes[0].set_ylabel("Ranking performance")
    axes[1].legend(fontsize=8,frameon=False,loc="lower left")
    finish(fig,"supp_waveform_controls", figures)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--figures", type=Path, default=HERE / "figures")
    arguments = parser.parse_args()
    main(arguments.results, arguments.figures)

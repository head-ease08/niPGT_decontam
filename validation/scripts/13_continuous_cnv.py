from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,average_precision_score,
    roc_curve,precision_recall_curve
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.home() / "validation"
P = ROOT / "results/cnv_pilot"
OUT = P / "continuous_cnv"
FIG = ROOT / "figures/continuous_cnv"

OUT.mkdir(parents=True,exist_ok=True)
FIG.mkdir(parents=True,exist_ok=True)

gt = pd.read_csv(P / "pilot_ground_truth_autosomes.csv")
gt["chromosome"] = (
    gt.chromosome.astype(str)
    .str.replace("chr","",regex=False)
)

assert len(gt)==220
assert (gt.expected_CN!=2).sum()==5

samples = gt["sample"].unique().tolist()

conditions = [
    "raw","depth_matched_020",
    "threshold_020","threshold_025",
    "threshold_030","threshold_050",
    "threshold_080","threshold_100"
]

def weighted_median(x,w):
    order = np.argsort(x)
    x,w = x[order],w[order]
    return x[np.searchsorted(np.cumsum(w),w.sum()/2)]

rows = []

for condition in conditions:

    d = pd.read_csv(
        P / "ginkgo" / condition / "SegNorm",
        sep="\t"
    )

    d["chromosome"] = (
        d.CHR.astype(str)
        .str.replace("chr","",regex=False)
    )

    d["length"] = d.END-d.START+1

    for s in samples:
        auto = d[d.chromosome.isin(
            [str(i) for i in range(1,23)]
        )]

        center = weighted_median(
            auto[s].to_numpy(),
            auto.length.to_numpy()
        )

        assert np.isfinite(center) and center>0

        for c in range(1,23):
            z = auto[auto.chromosome==str(c)]

            signal = weighted_median(
                z[s].to_numpy(),
                z.length.to_numpy()
            ) / center

            rows.append({
                "condition":condition,
                "sample":s,
                "chromosome":str(c),
                "signal":signal
            })

signals = pd.DataFrame(rows).merge(
    gt[["sample","chromosome","expected_CN"]],
    on=["sample","chromosome"],
    validate="many_to_one"
)

assert len(signals)==8*220

out = []

for condition,g in signals.groupby("condition"):

    for s in samples:
        train = g[
            (g["sample"]!=s)
            & (g.expected_CN==2)
        ]

        test = g[g["sample"]==s]

        for r in test.itertuples():

            ref = train[
                train.chromosome==r.chromosome
            ].signal.to_numpy()

            assert len(ref)>=5

            center = np.median(ref)
            mad = np.median(np.abs(ref-center))

            # Fixed variance floor to avoid extreme scores
            # from nearly constant reference chromosomes.
            scale = max(1.4826*mad,0.05)

            score = (r.signal-center)/scale

            out.append({
                "condition":condition,
                "sample":s,
                "chromosome":r.chromosome,
                "expected_CN":r.expected_CN,
                "signal":r.signal,
                "reference_center":center,
                "reference_scale":scale,
                "signed_z":score,
                "anomaly_score":abs(score),
                "abnormal":int(r.expected_CN!=2)
            })

pred = pd.DataFrame(out)
pred.to_csv(OUT / "01_continuous_scores.csv",index=False)

metrics = []
calls = []

for condition,g in pred.groupby("condition"):

    y = g.abnormal.to_numpy()
    score = g.anomaly_score.to_numpy()

    auc = roc_auc_score(y,score)
    ap = average_precision_score(y,score)

    for threshold in [1.5,2,2.5,3,4,5]:

        called = np.where(
            g.signed_z>=threshold,3,
            np.where(g.signed_z<=-threshold,1,2)
        )

        positive = called!=2

        tp = int(((y==1)&positive).sum())
        fp = int(((y==0)&positive).sum())
        fn = int(((y==1)&~positive).sum())
        tn = int(((y==0)&~positive).sum())

        exact_tp = int(
            ((y==1)&(called==g.expected_CN)).sum()
        )

        wrong_direction = tp-exact_tp

        exact_fp = fp+wrong_direction
        exact_fn = 5-exact_tp

        f2 = (
            5*exact_tp /
            (5*exact_tp+4*exact_fn+exact_fp)
        )

        metrics.append({
            "condition":condition,
            "z_threshold":threshold,
            "AUROC":auc,
            "AUPRC":ap,
            "TP":tp,"FP":fp,"FN":fn,"TN":tn,
            "exact_TP":exact_tp,
            "wrong_direction":wrong_direction,
            "sensitivity":tp/5,
            "specificity":tn/215,
            "exact_F2":f2
        })

        z = g.copy()
        z["z_threshold"] = threshold
        z["predicted_CN"] = called
        calls.append(z)

res = pd.DataFrame(metrics)
res.to_csv(OUT / "02_performance.csv",index=False)

pd.concat(calls).to_csv(
    OUT / "03_continuous_calls.csv",index=False
)

print("\n=== THRESHOLD INDEPENDENT PERFORMANCE ===")
print(
    res[["condition","AUROC","AUPRC"]]
    .drop_duplicates().to_string(index=False)
)

print("\n=== FIXED Z THRESHOLD 3 ===")
print(
    res[res.z_threshold==3].to_string(index=False)
)

print("\n=== KNOWN PATHOLOGIES ===")
print(
    pred[pred.abnormal==1][[
        "condition","sample","chromosome",
        "expected_CN","signal","signed_z"
    ]].to_string(index=False)
)

for kind in ["ROC","PR"]:

    plt.figure(figsize=(7,6))

    for condition,g in pred.groupby("condition"):

        if kind=="ROC":
            x,y,_ = roc_curve(g.abnormal,g.anomaly_score)
            label = (
                f"{condition}: "
                f"{roc_auc_score(g.abnormal,g.anomaly_score):.3f}"
            )
        else:
            y,x,_ = precision_recall_curve(
                g.abnormal,g.anomaly_score
            )
            label = (
                f"{condition}: "
                f"{average_precision_score(g.abnormal,g.anomaly_score):.3f}"
            )

        plt.plot(x,y,label=label)

    if kind=="ROC":
        plt.plot([0,1],[0,1],"k--",alpha=.4)
        plt.xlabel("False positive rate")
        plt.ylabel("True positive rate")
    else:
        plt.axhline(5/220,color="black",ls="--",alpha=.5)
        plt.xlabel("Recall")
        plt.ylabel("Precision")

    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / f"01_{kind}.png",dpi=250)
    plt.savefig(FIG / f"01_{kind}.pdf")
    plt.close()

plt.figure(figsize=(11,5))
sns.lineplot(
    data=res,x="z_threshold",y="exact_F2",
    hue="condition",marker="o"
)
plt.tight_layout()
plt.savefig(FIG / "02_exact_F2.png",dpi=250)
plt.savefig(FIG / "02_exact_F2.pdf")
plt.close()

path = pred[pred.abnormal==1].copy()
path["event"] = (
    path["sample"]+" chr"+path.chromosome
    +" CN"+path.expected_CN.astype(str)
)

plt.figure(figsize=(12,5))
sns.heatmap(
    path.pivot(
        index="event",columns="condition",values="signed_z"
    ).reindex(columns=conditions),
    annot=True,fmt=".2f",cmap="vlag",center=0
)
plt.title("Continuous aneuploidy signal")
plt.tight_layout()
plt.savefig(FIG / "03_pathology_signal.png",dpi=250)
plt.savefig(FIG / "03_pathology_signal.pdf")
plt.close()

print("\n=== CONTINUOUS CNV ANALYSIS COMPLETE ===")

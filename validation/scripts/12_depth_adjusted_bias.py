from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.home() / "validation"
P = ROOT / "results/cnv_pilot"
OUT = P / "depth_adjusted_bias"
FIG = ROOT / "figures/depth_adjusted_bias"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

ann = pd.read_csv(P / "gc_cpg/annotated_bins.csv")
samples = pd.read_csv(P / "pilot_samples.csv")["sample"].tolist()

coords = pd.read_csv(
    P / "ginkgo/raw/SegCopy", sep="\t"
)[["CHR","START","END"]]

assert coords.equals(ann[["CHR","START","END"]])

chrom = ann.CHR.str.replace("chr","",regex=False)

mask = (
    chrom.isin([str(i) for i in range(1,23)])
    & (ann.reference_valid_fraction >= 0.8)
).to_numpy()

def counts(condition):
    arr = np.column_stack([
        np.loadtxt(
            P / "ginkgo" / condition / f"{s}.counts",
            skiprows=1, dtype=np.int64
        )
        for s in samples
    ])
    assert arr.shape == (len(ann),len(samples))
    return arr

raw = counts("raw")
scored = counts("threshold_100")
strict = counts("threshold_020")
soft = counts("threshold_080")
random = counts("depth_matched_020")

assert np.all(strict <= scored)
assert np.all(scored <= raw)
assert np.all(random <= raw)

def regional_bias(original, retained):
    result = np.full(original.shape,np.nan)

    for c in chrom.unique():
        idx = (chrom == c).to_numpy()

        for j in range(len(samples)):
            n = original[idx,j]
            k = retained[idx,j]

            if n.sum() == 0 or k.sum() == 0:
                continue

            rate = k.sum()/n.sum()

            val = np.log2(
                ((k+rate)/(n+1))/rate
            )

            val[n<20] = np.nan
            result[idx,j] = val

    return result

conditions = {
    "random": (raw,random),
    "preprocessing": (raw,scored),
    "score_filtering": (scored,strict),
    "threshold_020": (raw,strict),
    "threshold_080": (raw,soft)
}

base = np.column_stack([
    np.log1p(ann.bin_length),
    ann.GC_fraction,
    ann.CpG_per_kb,
    ann.reference_valid_fraction,
    pd.to_numeric(chrom,errors="coerce")
])

def features(j, original):
    return np.column_stack([
        base,
        np.log1p(raw[:,j]),
        np.log1p(original[:,j])
    ])

def rho(a,b):
    if len(a)<3 or np.std(a)==0 or np.std(b)==0:
        return np.nan
    return spearmanr(a,b).statistic

def model():
    return HistGradientBoostingRegressor(
        max_iter=100,
        max_leaf_nodes=15,
        learning_rate=0.07,
        min_samples_leaf=50,
        l2_regularization=1,
        random_state=42
    )

rows = []

for name,(original,retained) in conditions.items():

    y = regional_bias(original,retained)

    for test in range(len(samples)):
        train = [j for j in range(len(samples)) if j!=test]

        # Outer held-out embryo is never used in training.
        Xtrain, Ytrain, Xaug = [], [], []

        for j in train:
            others = [k for k in train if k!=j]

            # Cross-fitted map for each training embryo.
            train_map = np.nanmedian(y[:,others],axis=1)
            support = np.isfinite(y[:,others]).sum(axis=1)

            x = features(j,original)

            ok = (
                mask
                & np.isfinite(y[:,j])
                & np.isfinite(train_map)
                & (support>=5)
            )

            Xtrain.append(x[ok])
            Ytrain.append(y[ok,j])

            Xaug.append(
                np.column_stack([x[ok],train_map[ok]])
            )

        Xtrain = np.vstack(Xtrain)
        Ytrain = np.concatenate(Ytrain)
        Xaug = np.vstack(Xaug)

        held_map = np.nanmedian(y[:,train],axis=1)
        support = np.isfinite(y[:,train]).sum(axis=1)

        x = features(test,original)

        ok = (
            mask
            & np.isfinite(y[:,test])
            & np.isfinite(held_map)
            & (support>=5)
        )

        truth = y[ok,test]

        m1 = model()
        m1.fit(Xtrain,Ytrain)
        pred1 = m1.predict(x[ok])

        m2 = model()
        m2.fit(Xaug,Ytrain)
        pred2 = m2.predict(
            np.column_stack([x[ok],held_map[ok]])
        )

        predictions = {
            "features_only":pred1,
            "regional_map_only":held_map[ok],
            "features_plus_map":pred2
        }

        for label,pred in predictions.items():
            rows.append({
                "condition":name,
                "sample":samples[test],
                "model":label,
                "n_bins":int(ok.sum()),
                "spearman_rho":rho(truth,pred),
                "MAE":mean_absolute_error(truth,pred)
            })

        print(
            name,samples[test],
            "features",round(rho(truth,pred1),3),
            "combined",round(rho(truth,pred2),3),
            flush=True
        )

res = pd.DataFrame(rows)
res.to_csv(OUT / "01_heldout_predictions.csv",index=False)

summary = res.groupby(
    ["condition","model"]
)[["spearman_rho","MAE"]].median()

summary.to_csv(OUT / "02_model_comparison.csv")

print("\n=== MODEL COMPARISON ===")
print(summary.to_string())

wide = res.pivot(
    index=["condition","sample"],
    columns="model",
    values=["spearman_rho","MAE"]
)

gain = pd.DataFrame({
    "rho_gain":wide["spearman_rho"]["features_plus_map"]
               -wide["spearman_rho"]["features_only"],
    "MAE_improvement":wide["MAE"]["features_only"]
               -wide["MAE"]["features_plus_map"]
}).reset_index()

gain.to_csv(OUT / "03_incremental_map_value.csv",index=False)

print("\n=== INCREMENTAL VALUE OF REGIONAL MAP ===")
print(
    gain.groupby("condition")[
        ["rho_gain","MAE_improvement"]
    ].median().to_string()
)

plt.figure(figsize=(12,5))
sns.boxplot(
    data=res,x="condition",y="spearman_rho",
    hue="model"
)
plt.axhline(0,color="black",lw=1)
plt.ylabel("Held-out Spearman correlation")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(FIG / "01_adjusted_predictability.png",dpi=250)
plt.savefig(FIG / "01_adjusted_predictability.pdf")
plt.close()

plt.figure(figsize=(9,5))
sns.boxplot(data=gain,x="condition",y="rho_gain")
sns.stripplot(
    data=gain,x="condition",y="rho_gain",
    color="black",size=4
)
plt.axhline(0,color="black",ls="--")
plt.ylabel("Additional correlation from regional map")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(FIG / "02_incremental_map_value.png",dpi=250)
plt.savefig(FIG / "02_incremental_map_value.pdf")
plt.close()

print("\n=== DEPTH ADJUSTED BIAS COMPLETE ===")

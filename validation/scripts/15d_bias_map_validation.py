from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests
import warnings

warnings.filterwarnings("ignore", message="All-NaN slice")

ROOT = Path.home() / "validation"
P = ROOT / "results/extended_validation"
OUT = P / "bias_map_validation"
OUT.mkdir(exist_ok=True)

folds = pd.read_csv(P/"03_folds_regional.csv")
fixed = pd.read_csv(P/"04_fixed_split_regional.csv")
samples = sorted(folds["sample"].unique())

ann = pd.read_csv(
    ROOT/"results/cnv_pilot/gc_cpg/annotated_bins.csv"
)

chrom = ann.CHR.str.replace("chr","",regex=False)
mask = (
    chrom.isin([str(i) for i in range(1,23)])
    & (ann.reference_valid_fraction >= .8)
).to_numpy()

conditions = {
    "preprocessing": ("raw","threshold_100"),
    "score_filtering": ("threshold_100","threshold_020"),
    "threshold_020": ("raw","threshold_020"),
    "threshold_080": ("raw","threshold_080")
}

for seed in [101,202,303,404,505]:
    conditions[f"random_{seed}"] = (
        "raw",f"random_{seed}"
    )
    conditions[f"chromosome_matched_{seed}"] = (
        "raw",f"chromosome_matched_{seed}"
    )

maps = {
    c: np.full((len(samples),len(ann)),np.nan)
    for c in conditions
}

for j,s in enumerate(samples):

    d = pd.read_csv(P/"bin_counts"/f"{s}.csv")

    assert d[["CHR","START","END"]].equals(
        ann[["CHR","START","END"]]
    )

    for c,(before,after) in conditions.items():

        n = d[before].to_numpy()
        k = d[after].to_numpy()

        assert np.all(k <= n)

        for ch in range(1,23):

            ix = np.flatnonzero(
                chrom.to_numpy()==str(ch)
            )

            if n[ix].sum()==0 or k[ix].sum()==0:
                continue

            rate = k[ix].sum()/n[ix].sum()

            y = np.log2(
                ((k[ix]+rate)/(n[ix]+1))/rate
            )

            ok = mask[ix] & (n[ix]>=20)

            maps[c][j,ix[ok]] = y[ok]

print("All count profiles loaded",flush=True)

index = {s:i for i,s in enumerate(samples)}
splits = []

for r,f in folds.groupby("round"):
    splits.append((
        str(r),
        f.loc[f.role=="train","sample"].tolist(),
        f.loc[f.role=="test","sample"].tolist()
    ))

splits.append((
    "fixed",
    fixed.loc[fixed.role=="discovery","sample"].tolist(),
    fixed.loc[fixed.role=="validation","sample"].tolist()
))

rows = []

for condition,A in maps.items():

    for r,train,test in splits:

        assert not set(train)&set(test)

        tr = A[[index[s] for s in train]]

        support = np.isfinite(tr).sum(axis=0)
        prediction = np.nanmedian(tr,axis=0)

        prediction[support < 5] = np.nan

        for s in test:

            observed = A[index[s]]

            ok = (
                np.isfinite(observed)
                & np.isfinite(prediction)
            )

            x = prediction[ok]
            y = observed[ok]

            if len(x)<20:
                continue

            predicted_vulnerable = x < -1
            actual_vulnerable = y < -1

            tp = (
                predicted_vulnerable
                & actual_vulnerable
            ).sum()

            rows.append({
                "condition":condition,
                "round":r,
                "sample":s,
                "n_bins":len(x),
                "rho":spearmanr(x,y).statistic,
                "MAE":np.mean(np.abs(x-y)),
                "precision":(
                    tp/predicted_vulnerable.sum()
                    if predicted_vulnerable.any()
                    else np.nan
                ),
                "recall":(
                    tp/actual_vulnerable.sum()
                    if actual_vulnerable.any()
                    else np.nan
                )
            })

    print(condition,"PASS",flush=True)

res = pd.DataFrame(rows)

res.to_csv(
    OUT/"01_heldout_predictions.csv",index=False
)

res["split"] = np.where(
    res["round"]=="fixed","fixed","repeated_CV"
)

res["control_family"] = res.condition.str.replace(
    r"_(101|202|303|404|505)$","",regex=True
)

# Average repetitions and control seeds per embryo.
metrics = ["rho","MAE","precision","recall"]

per = res.groupby(
    ["split","control_family","sample"]
)[metrics].mean().reset_index()

per.to_csv(
    OUT/"02_per_embryo_metrics.csv",index=False
)

summary = per.groupby(
    ["split","control_family"]
)[metrics].median().reset_index()

summary.to_csv(
    OUT/"03_summary.csv",index=False
)

rng = np.random.default_rng(42)
tests = []

for split,z in per.groupby("split"):

    for metric in ["rho","MAE"]:

        wide = z.pivot(
            index="sample",
            columns="control_family",
            values=metric
        )

        for control in ["random","chromosome_matched"]:

            delta = (
                wide["threshold_020"]-wide[control]
            ).dropna().to_numpy()

            if metric=="MAE":
                delta = -delta

            boot = np.median(
                rng.choice(
                    delta,(5000,len(delta)),replace=True
                ),axis=1
            )

            tests.append({
                "split":split,
                "metric":metric,
                "control":control,
                "n":len(delta),
                "median_improvement":np.median(delta),
                "CI_low":np.quantile(boot,.025),
                "CI_high":np.quantile(boot,.975),
                "p":wilcoxon(delta).pvalue
                    if np.any(delta!=0) else 1.0
            })

tests = pd.DataFrame(tests)
tests["q_BH"] = multipletests(
    tests.p,method="fdr_bh"
)[1]

tests.to_csv(
    OUT/"04_paired_statistics.csv",index=False
)

print("\n=== SUMMARY ===")
print(summary.to_string(index=False))

print("\n=== PAIRED TESTS ===")
print(tests.to_string(index=False))

print("\n=== BIAS MAP VALIDATION COMPLETE ===")

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata, wilcoxon
from sklearn.linear_model import LinearRegression
from statsmodels.stats.multitest import multipletests

P = Path.home()/"validation/results/extended_validation"
OUT = P/"atlas"

ann = pd.read_csv(
    OUT/"01_methylation_annotated_bins.csv"
)

fixed = pd.read_csv(P/"04_fixed_split_regional.csv")
folds = pd.read_csv(P/"03_folds_regional.csv")

chrom = ann.CHR.str.replace("chr","",regex=False)

mask = (
    chrom.isin([str(i) for i in range(1,23)])
    & (ann.reference_valid_fraction>=.8)
    & (ann.atlas_CpG_count>=20)
).to_numpy()

base = [
    "GC_fraction","CpG_per_kb",
    "log_length","reference_valid_fraction",
    "log_raw_depth","log_input_depth"
]

features = [
    "atlas_CpG_per_kb",
    "atlas_CpG_fraction",
    "ICM_beta_mean",
    "cumulus_beta_mean",
    "signed_delta_mean",
    "abs_delta_mean",
    "donor_sd_mean",
    "maternal_hyper_fraction",
    "strong_delta_fraction",
    "ICM_depth_mean"
]

ann["log_length"] = np.log1p(ann.bin_length)

dummy = pd.get_dummies(
    chrom,prefix="chr",dtype=float
)

chrcols = [
    f"chr_{i}" for i in range(2,23)
]

ann = pd.concat([ann,dummy[chrcols]],axis=1)
base += chrcols

samples = sorted(fixed["sample"].unique())

counts = {
    s:pd.read_csv(P/"bin_counts"/f"{s}.csv")
    for s in samples
}

splits = [
    (str(r),
     f.loc[f.role=="train","sample"].tolist(),
     f.loc[f.role=="test","sample"].tolist())
    for r,f in folds.groupby("round")
]

splits.append((
    "fixed",
    fixed.loc[fixed.role=="discovery","sample"].tolist(),
    fixed.loc[fixed.role=="validation","sample"].tolist()
))

conditions = {
    "random":("raw","random_101"),
    "preprocessing":("raw","threshold_100"),
    "score_filtering":("threshold_100","threshold_020"),
    "threshold_020":("raw","threshold_020"),
    "threshold_080":("raw","threshold_080")
}

assoc = []
predictions = []

for condition,(before,after) in conditions.items():

    data = {}

    for s,d in counts.items():

        assert d[["CHR","START","END"]].equals(
            ann[["CHR","START","END"]]
        )

        n = d[before].to_numpy()
        k = d[after].to_numpy()

        y = np.full(len(ann),np.nan)

        for c in range(1,23):

            ix = np.flatnonzero(chrom==str(c))

            if n[ix].sum()==0 or k[ix].sum()==0:
                continue

            rate = k[ix].sum()/n[ix].sum()

            y[ix] = np.log2(
                ((k[ix]+rate)/(n[ix]+1))/rate
            )

        z = ann[features+[
            c for c in base
            if c not in ["log_raw_depth","log_input_depth"]
        ]].copy()

        z["log_raw_depth"] = np.log1p(d.raw)
        z["log_input_depth"] = np.log1p(n)
        z["bias"] = y

        z = z.loc[mask & (n>=20)].dropna()
        data[s] = z

        X = z[base].apply(rankdata).to_numpy()
        Y = rankdata(z.bias)

        ry = Y-LinearRegression().fit(X,Y).predict(X)

        for f in features:

            v = rankdata(z[f])
            rv = v-LinearRegression().fit(X,v).predict(X)

            assoc.append({
                "condition":condition,
                "sample":s,
                "feature":f,
                "partial_rho":np.corrcoef(rv,ry)[0,1]
            })

    for r,train,test in splits:

        assert not set(train)&set(test)

        tr = pd.concat([data[s] for s in train])

        models = {}

        for name,cols in [
            ("baseline",base),
            ("methylation",base+features)
        ]:

            models[name] = (
                cols,
                LinearRegression().fit(
                    tr[cols],tr.bias
                )
            )

        for s in test:

            z = data[s]

            for name,(cols,model) in models.items():

                p = model.predict(z[cols])

                predictions.append({
                    "condition":condition,
                    "round":r,
                    "sample":s,
                    "model":name,
                    "rho":spearmanr(p,z.bias).statistic,
                    "MAE":np.abs(p-z.bias).mean()
                })

    print(condition,"PASS",flush=True)

a = pd.DataFrame(assoc)
p = pd.DataFrame(predictions)

a.to_csv(OUT/"02_partial_associations.csv",index=False)
p.to_csv(OUT/"03_ablation_predictions.csv",index=False)

validation = fixed.loc[
    fixed.role=="validation","sample"
]

rng = np.random.default_rng(42)

def stats(x):

    x = np.asarray(x)
    x = x[np.isfinite(x)]

    if len(x)==0:
        return dict(n=0,median=np.nan,
                    CI_low=np.nan,CI_high=np.nan,p=1)

    boot = np.median(
        rng.choice(x,(5000,len(x)),replace=True),
        axis=1
    )

    return dict(
        n=len(x),
        median=np.median(x),
        CI_low=np.quantile(boot,.025),
        CI_high=np.quantile(boot,.975),
        p=wilcoxon(x).pvalue if np.any(x!=0) else 1
    )

rows = []

for (c,f),z in a[
    a["sample"].isin(validation)
].groupby(["condition","feature"]):

    rows.append({
        "condition":c,
        "feature":f,
        **stats(z.partial_rho)
    })

summary = pd.DataFrame(rows)
summary["q_BH"] = multipletests(
    summary.p,method="fdr_bh"
)[1]

summary.to_csv(
    OUT/"04_association_summary.csv",index=False
)

p["split"] = np.where(
    p["round"]=="fixed","fixed","repeated_CV"
)

per = p.groupby([
    "split","condition","sample","model"
])[["rho","MAE"]].mean().reset_index()

rows = []

for (split,c),z in per.groupby(["split","condition"]):

    for metric in ["rho","MAE"]:

        w = z.pivot(
            index="sample",columns="model",values=metric
        )

        delta = w.methylation-w.baseline

        if metric=="MAE":
            delta = -delta

        rows.append({
            "split":split,
            "condition":c,
            "metric":metric,
            **stats(delta)
        })

ab = pd.DataFrame(rows)
ab["q_BH"] = multipletests(
    ab.p,method="fdr_bh"
)[1]

ab.to_csv(
    OUT/"05_ablation_summary.csv",index=False
)

print("\n=== METHYLATION ASSOCIATIONS ===")
print(summary.to_string(index=False))

print("\n=== INCREMENTAL PREDICTIVE VALUE ===")
print(ab.to_string(index=False))

print("\n=== ATLAS VALIDATION COMPLETE ===")

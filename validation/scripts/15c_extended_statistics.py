from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LinearRegression
from statsmodels.stats.multitest import multipletests

ROOT = Path.home() / "validation"
P = ROOT / "results/extended_validation"
OUT = P / "statistics"
OUT.mkdir(exist_ok=True)

ann = pd.read_csv(
    ROOT / "results/cnv_pilot/gc_cpg/annotated_bins.csv"
)

folds = pd.read_csv(P / "03_folds_regional.csv")
fixed = pd.read_csv(P / "04_fixed_split_regional.csv")
samples = sorted(folds["sample"].unique())

assert len(samples) == 78

chrom = ann.CHR.str.replace("chr", "", regex=False)

mask = (
    chrom.isin([str(i) for i in range(1,23)])
    & (ann.reference_valid_fraction >= .8)
).to_numpy()

base = pd.DataFrame({
    "GC": ann.GC_fraction,
    "CpG": ann.CpG_per_kb,
    "log_length": np.log1p(ann.bin_length),
    "valid_fraction": ann.reference_valid_fraction
})

chr_dummy = pd.get_dummies(
    chrom, prefix="chr", dtype=float
)

chr_cols = [
    f"chr_{i}" for i in range(2,23)
]

base = pd.concat(
    [base, chr_dummy[chr_cols]], axis=1
)

conditions = {
    "random_101": ("raw", "random_101"),
    "preprocessing": ("raw", "threshold_100"),
    "score_filtering": ("threshold_100", "threshold_020"),
    "threshold_020": ("raw", "threshold_020"),
    "threshold_080": ("raw", "threshold_080")
}

data = {c: [] for c in conditions}

for s in samples:

    d = pd.read_csv(P/"bin_counts"/f"{s}.csv")

    assert d[["CHR","START","END"]].equals(
        ann[["CHR","START","END"]]
    )

    raw = d.raw.to_numpy()

    for condition, (before, after) in conditions.items():

        n = d[before].to_numpy()
        k = d[after].to_numpy()

        assert np.all(k <= n)

        bias = np.full(len(d), np.nan)

        for c in range(1,23):

            ix = np.flatnonzero(
                chrom.to_numpy() == str(c)
            )

            if n[ix].sum() == 0 or k[ix].sum() == 0:
                continue

            rate = k[ix].sum()/n[ix].sum()

            bias[ix] = np.log2(
                ((k[ix]+rate)/(n[ix]+1))/rate
            )

        f = base.copy()
        f["sample"] = s
        f["bias"] = bias
        f["log_raw_depth"] = np.log1p(raw)
        f["log_input_depth"] = np.log1p(n)

        f = f.loc[mask & (n >= 20)].dropna()
        data[condition].append(f)

print("All 78 count files loaded", flush=True)

rng = np.random.default_rng(42)

effects = []
predictions = []

for condition, frames in data.items():

    print("\n===", condition, "===", flush=True)

    d = pd.concat(frames, ignore_index=True)

    depth = (
        "log_input_depth"
        if condition == "score_filtering"
        else "log_raw_depth"
    )

    baseline = [
        depth, "log_length", "valid_fraction"
    ] + chr_cols

    models = {
        "baseline": baseline,
        "baseline_GC": baseline + ["GC"],
        "baseline_CpG": baseline + ["CpG"],
        "full": baseline + ["GC","CpG"]
    }

    # Per-embryo adjusted CpG association.
    # Residualize ranked CpG and ranked bias
    # against ranked continuous covariates
    # and chromosome indicators.

    for s, z in d.groupby("sample"):

        cov = [
            depth, "log_length",
            "valid_fraction", "GC"
        ]

        X = np.column_stack([
            z[cov].rank().to_numpy(),
            z[chr_cols].to_numpy()
        ])

        x = z.CpG.rank().to_numpy()
        y = z.bias.rank().to_numpy()

        rx = x-LinearRegression().fit(X,x).predict(X)
        ry = y-LinearRegression().fit(X,y).predict(X)

        rho = np.corrcoef(rx,ry)[0,1]

        effects.append({
            "condition": condition,
            "sample": s,
            "partial_CpG_rho": rho,
            "n_bins": len(z)
        })

    # Repeated CV and fixed discovery split.
    splits = []

    for r, f in folds.groupby("round"):

        splits.append((
            str(r),
            f.loc[f.role=="train","sample"].tolist(),
            f.loc[f.role=="test","sample"].tolist()
        ))

    splits.append((
        "fixed",
        fixed.loc[
            fixed.role=="discovery","sample"
        ].tolist(),
        fixed.loc[
            fixed.role=="validation","sample"
        ].tolist()
    ))

    for r, train, test in splits:

        assert not set(train) & set(test)

        tr = d[d["sample"].isin(train)]
        te = d[d["sample"].isin(test)]

        for name, fs in models.items():

            model = LinearRegression()

            model.fit(tr[fs],tr.bias)

            pred = te[["sample","bias"]].copy()
            pred["prediction"] = model.predict(te[fs])

            for s,z in pred.groupby("sample"):

                rho = spearmanr(
                    z.bias,z.prediction
                ).statistic

                mae = np.mean(
                    np.abs(z.bias-z.prediction)
                )

                predictions.append({
                    "condition": condition,
                    "round": r,
                    "sample": s,
                    "model": name,
                    "rho": rho,
                    "MAE": mae,
                    "n_bins": len(z)
                })

        print(condition, "round", r, "PASS", flush=True)

eff = pd.DataFrame(effects)
pred = pd.DataFrame(predictions)

eff.to_csv(
    OUT/"01_embryo_partial_correlations.csv",
    index=False
)

pred.to_csv(
    OUT/"02_ablation_predictions.csv",
    index=False
)

def summarize(x):

    x = np.asarray(x)
    x = x[np.isfinite(x)]

    boot = np.median(
        rng.choice(
            x, size=(5000,len(x)), replace=True
        ), axis=1
    )

    return {
        "n_embryos": len(x),
        "median": np.median(x),
        "CI_low": np.quantile(boot,.025),
        "CI_high": np.quantile(boot,.975),
        "p": wilcoxon(x).pvalue
            if np.any(x != 0) else 1.0
    }

# Separate discovery and non-discovery embryos.
summary = []

for condition,z in eff.groupby("condition"):

    for cohort, ids in [
        ("all", samples),
        ("discovery", fixed.loc[
            fixed.role=="discovery","sample"
        ]),
        ("validation", fixed.loc[
            fixed.role=="validation","sample"
        ])
    ]:

        x = z.loc[
            z["sample"].isin(ids),
            "partial_CpG_rho"
        ]

        summary.append({
            "condition": condition,
            "cohort": cohort,
            **summarize(x)
        })

summary = pd.DataFrame(summary)
summary["q_BH"] = multipletests(
    summary.p, method="fdr_bh"
)[1]

summary.to_csv(
    OUT/"03_adjusted_CpG_summary.csv",
    index=False
)

# Average repeated test predictions per embryo
# before statistical comparisons.
ablation = []

for split,z in [
    ("repeated_CV", pred[pred["round"]!="fixed"]),
    ("fixed_validation", pred[pred["round"]=="fixed"])
]:

    for condition,g in z.groupby("condition"):

        a = g.groupby(
            ["sample","model"]
        )[["rho","MAE"]].mean().unstack()

        for metric in ["rho","MAE"]:

            for reduced in [
                "baseline","baseline_GC","baseline_CpG"
            ]:

                delta = (
                    a[metric]["full"]-a[metric][reduced]
                )

                if metric=="MAE":
                    delta = -delta

                ablation.append({
                    "split": split,
                    "condition": condition,
                    "metric": metric,
                    "comparison": f"full_vs_{reduced}",
                    **summarize(delta)
                })

ablation = pd.DataFrame(ablation)

ablation["q_BH"] = multipletests(
    ablation.p, method="fdr_bh"
)[1]

ablation.to_csv(
    OUT/"04_ablation_statistics.csv",
    index=False
)

print("\n=== ADJUSTED CpG ASSOCIATION ===")
print(summary.to_string(index=False))

print("\n=== INCREMENTAL VALUE OF CpG ===")
print(
    ablation[
        ablation.comparison=="full_vs_baseline_GC"
    ].to_string(index=False)
)

print("\n=== EXTENDED STATISTICS COMPLETE ===")

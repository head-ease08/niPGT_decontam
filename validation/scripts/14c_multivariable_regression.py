from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.home() / "validation"
P = ROOT / "results/cnv_pilot"
OUT = P / "multivariable_regression"
FIG = ROOT / "figures/multivariable_regression"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 2000
BLOCK_SIZE = 10_000_000

rng = np.random.default_rng(SEED)

ann = pd.read_csv(P / "gc_cpg/annotated_bins.csv")
samples = pd.read_csv(P / "pilot_samples.csv").sample \
    if False else pd.read_csv(P / "pilot_samples.csv")["sample"].tolist()

coords = pd.read_csv(
    P / "ginkgo/raw/SegCopy", sep="\t"
)[["CHR", "START", "END"]]

assert coords.equals(ann[["CHR", "START", "END"]])

chrom = ann.CHR.str.replace("chr", "", regex=False)

mask = (
    chrom.isin([str(i) for i in range(1,23)])
    & (ann.reference_valid_fraction >= .8)
).to_numpy()

def counts(condition):
    a = np.column_stack([
        np.loadtxt(
            P / "ginkgo" / condition / f"{s}.counts",
            skiprows=1, dtype=np.int64
        )
        for s in samples
    ])
    assert a.shape == (len(ann), len(samples))
    return a

raw = counts("raw")
scored = counts("threshold_100")
strict = counts("threshold_020")
soft = counts("threshold_080")
random = counts("depth_matched_020")

conditions = {
    "random": (raw, random),
    "preprocessing": (raw, scored),
    "score_filtering": (scored, strict),
    "threshold_020": (raw, strict),
    "threshold_080": (raw, soft)
}

features = [
    "GC",
    "CpG",
    "log_length",
    "log_raw_depth",
    "valid_fraction"
]

coef_rows = []
vif_rows = []
partial_rows = []

for name, (original, retained) in conditions.items():

    print("\n===", name, "===", flush=True)
    assert np.all(retained <= original)

    frames = []

    for j, s in enumerate(samples):
        for c in chrom.unique():

            idx = np.flatnonzero(
                (chrom == c).to_numpy()
            )

            n = original[idx,j]
            k = retained[idx,j]

            if n.sum() == 0 or k.sum() == 0:
                continue

            rate = k.sum()/n.sum()

            y = np.log2(
                ((k+rate)/(n+1))/rate
            )

            ok = mask[idx] & (n >= 20)
            ix = idx[ok]

            d = pd.DataFrame({
                "sample": s,
                "chromosome": c,
                "block": [
                    f"{c}_{int(x)//BLOCK_SIZE}"
                    for x in ann.START.iloc[ix]
                ],
                "bias": y[ok],
                "GC": ann.GC_fraction.iloc[ix].to_numpy(),
                "CpG": ann.CpG_per_kb.iloc[ix].to_numpy(),
                "log_length": np.log1p(
                    ann.bin_length.iloc[ix].to_numpy()
                ),
                "log_raw_depth": np.log1p(raw[ix,j]),
                "valid_fraction":
                    ann.reference_valid_fraction.iloc[ix].to_numpy()
            })

            if name == "score_filtering":
                d["log_scored_depth"] = np.log1p(n[ok])

            frames.append(d)

    d = pd.concat(frames, ignore_index=True)
    fs = features.copy()

    if name == "score_filtering":
        fs.append("log_scored_depth")

    d = d.dropna().reset_index(drop=True)

    # Standardize continuous predictors.
    d[fs] = (d[fs]-d[fs].mean())/d[fs].std()

    # Fixed effects: embryo and chromosome.
    fixed = pd.get_dummies(
        d[["sample","chromosome"]],
        drop_first=True, dtype=float
    )

    X = np.column_stack([
        np.ones(len(d)),
        d[fs].to_numpy(),
        fixed.to_numpy()
    ])

    y = d.bias.to_numpy()

    assert np.linalg.matrix_rank(X) == X.shape[1]

    beta = np.linalg.lstsq(X,y,rcond=None)[0]

    for i, f in enumerate(fs):
        vif_rows.append({
            "condition": name,
            "feature": f,
            "VIF": variance_inflation_factor(X,i+1)
        })

    # Partial Spearman correlations:
    # rank-transform continuous variables and
    # residualize against the remaining covariates.
    ranks = np.column_stack([
        rankdata(d[f]) for f in fs
    ])

    yr = rankdata(y)

    for i, f in enumerate(fs):

        Z = np.column_stack([
            np.ones(len(d)),
            np.delete(ranks,i,axis=1),
            fixed.to_numpy()
        ])

        xr = ranks[:,i]
        rx = xr-Z@np.linalg.lstsq(Z,xr,rcond=None)[0]
        ry = yr-Z@np.linalg.lstsq(Z,yr,rcond=None)[0]

        partial_rows.append({
            "condition": name,
            "feature": f,
            "partial_spearman":
                np.corrcoef(rx,ry)[0,1]
        })

    # Genomic block bootstrap.
    # Shared blocks are resampled across all embryos.
    # Precompute sufficient statistics for speed.
    blocks = d.groupby("block").indices

    xx = []
    xy = []

    for ix in blocks.values():
        xb = X[ix]
        yb = y[ix]
        xx.append(xb.T@xb)
        xy.append(xb.T@yb)

    xx = np.asarray(xx)
    xy = np.asarray(xy)

    B = len(xx)
    boot = []

    for _ in range(N_BOOT):

        w = rng.multinomial(
            B, np.full(B,1/B)
        )

        A = np.einsum("b,bij->ij",w,xx)
        v = np.einsum("b,bi->i",w,xy)

        b = np.linalg.lstsq(A,v,rcond=None)[0]
        boot.append(b[1:1+len(fs)])

    boot = np.asarray(boot)

    for i, f in enumerate(fs):

        lo, hi = np.quantile(
            boot[:,i],[.025,.975]
        )

        # Approximate centered bootstrap test.
        p = (
            1 + np.sum(
                np.abs(boot[:,i]-beta[i+1])
                >= abs(beta[i+1])
            )
        )/(N_BOOT+1)

        coef_rows.append({
            "condition": name,
            "feature": f,
            "beta": beta[i+1],
            "CI_low": lo,
            "CI_high": hi,
            "p_bootstrap": p,
            "n_observations": len(d),
            "n_embryos": d["sample"].nunique(),
            "n_genomic_blocks": B
        })

    print("Observations:",len(d))
    print("Genomic blocks:",B)

    print(
        pd.DataFrame(coef_rows)
        .query("condition == @name")
        [["feature","beta","CI_low","CI_high"]]
        .to_string(index=False),
        flush=True
    )

res = pd.DataFrame(coef_rows)

res["q_BH"] = multipletests(
    res.p_bootstrap, method="fdr_bh"
)[1]

vif = pd.DataFrame(vif_rows)
partial = pd.DataFrame(partial_rows)

res.to_csv(OUT/"01_adjusted_coefficients.csv",index=False)
vif.to_csv(OUT/"02_VIF.csv",index=False)
partial.to_csv(OUT/"03_partial_correlations.csv",index=False)

print("\n=== ADJUSTED COEFFICIENTS ===")
print(res.to_string(index=False))

print("\n=== VIF ===")
print(vif.to_string(index=False))

print("\n=== PARTIAL CORRELATIONS ===")
print(partial.to_string(index=False))

for name in conditions:

    z = res[res.condition == name].reset_index(drop=True)

    fig,ax = plt.subplots(figsize=(8,4.5))

    ax.hlines(
        np.arange(len(z)),
        z.CI_low,z.CI_high
    )

    ax.scatter(z.beta,np.arange(len(z)))
    ax.set_yticks(np.arange(len(z)),z.feature)
    ax.axvline(0,color="black",ls="--")
    ax.set_xlabel("Adjusted coefficient per predictor SD")
    ax.set_title(name)
    fig.tight_layout()

    for ext in ["png","pdf"]:
        fig.savefig(
            FIG/f"coefficients_{name}.{ext}",
            dpi=250
        )

    plt.close(fig)

print("\n=== MULTIVARIABLE REGRESSION COMPLETE ===")

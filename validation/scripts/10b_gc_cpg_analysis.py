from pathlib import Path
import numpy as np
import pandas as pd
import pysam
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.home() / "validation"
OUT = ROOT / "results/cnv_pilot/gc_cpg"
FIG = ROOT / "figures/gc_cpg"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    ROOT / "results/cnv_pilot/regional_bias/01_regional_retention.csv"
)

fa = pysam.FastaFile(str(ROOT / "data/reference/hg19.fa"))

assert not df.duplicated(["CHR", "START", "END"]).any()
assert (df.END - df.START + 1 == df.bin_length).all()

gc, cpg, valid = [], [], []

for i, r in enumerate(df.itertuples()):
    chrom = str(r.CHR)
    if chrom not in fa.references:
        chrom = chrom.removeprefix("chr")

    seq = fa.fetch(chrom, int(r.START)-1, int(r.END)).upper()

    assert len(seq) == r.bin_length

    n = sum(seq.count(b) for b in "ACGT")

    gc.append(
        (seq.count("G") + seq.count("C")) / n
        if n else np.nan
    )

    cpg.append(
        1000 * seq.count("CG") / n
        if n else np.nan
    )

    valid.append(n / len(seq))

    if (i+1) % 500 == 0:
        print("Annotated bins:", i+1, flush=True)

fa.close()

df["GC_fraction"] = gc
df["CpG_per_kb"] = cpg
df["reference_valid_fraction"] = valid

df.to_csv(OUT / "annotated_bins.csv", index=False)

a = df[
    df.CHR.str.replace("chr", "", regex=False)
    .isin([str(i) for i in range(1,23)])
    & (df.reference_valid_fraction >= 0.8)
].copy()

print("Total bins:", len(df))
print("Eligible autosomal bins:", len(a))

stages = [
    "depth_matched_020",
    "preprocessing",
    "score_filtering",
    "threshold_020",
    "threshold_080"
]

features = [
    "GC_fraction",
    "CpG_per_kb",
    "bin_length",
    "median_raw_reads"
]

rows = []

for stage in stages:
    y = stage + "_median_log2_bias"

    for feature in features:
        z = a[[feature, y]].dropna()

        rho = spearmanr(z[feature], z[y]).statistic

        rows.append({
            "stage": stage,
            "feature": feature,
            "n_bins": len(z),
            "spearman_rho": rho
        })

res = pd.DataFrame(rows)
res.to_csv(OUT / "feature_associations.csv", index=False)

print("\n=== FEATURE ASSOCIATIONS ===")
print(res.to_string(index=False))

plt.figure(figsize=(9,5))
sns.heatmap(
    res.pivot(
        index="stage",
        columns="feature",
        values="spearman_rho"
    ),
    annot=True, fmt=".2f",
    cmap="vlag", center=0,
    vmin=-1, vmax=1
)
plt.title("Sequence features and regional retention bias")
plt.tight_layout()
plt.savefig(FIG / "01_feature_associations.png", dpi=250)
plt.savefig(FIG / "01_feature_associations.pdf")
plt.close()

for feature in ["GC_fraction", "CpG_per_kb"]:
    fig, axes = plt.subplots(1,3,figsize=(14,4))

    for ax, stage in zip(
        axes,
        ["preprocessing","score_filtering","threshold_020"]
    ):
        z = a[[feature,stage+"_median_log2_bias"]].dropna()
        ax.hexbin(
            z.iloc[:,0], z.iloc[:,1],
            gridsize=40, mincnt=1, cmap="viridis"
        )
        ax.axhline(0, color="black", ls="--", lw=1)
        ax.set_title(stage)
        ax.set_xlabel(feature)
        ax.set_ylabel("Regional log2 retention bias")

    fig.tight_layout()
    fig.savefig(FIG / f"02_{feature}.png", dpi=250)
    fig.savefig(FIG / f"02_{feature}.pdf")
    plt.close(fig)

print("\n=== GC CPG ANALYSIS COMPLETE ===")

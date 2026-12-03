from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path.home() / "validation"
OUT = ROOT / "results/statistical_validation"
FIG = ROOT / "figures/statistical_validation"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["pdf.fonttype"] = 42

AUTO = [f"chr{i}" for i in range(1, 23)]
CHROMS = AUTO + ["chrX", "chrY"]
T = 0.2

d = pd.read_csv(
    ROOT / "results/read_level/all_chromosome_thresholds.csv",
    low_memory=False
)
meta = pd.read_csv(
    ROOT / "results/dataset_metadata_curated.csv"
)
events = pd.read_csv(
    ROOT / "results/chromosome_events_final.csv"
)
qc = pd.read_csv(
    ROOT / "results/read_level/read_id_validation.csv"
)

assert not d.duplicated(
    ["sample", "chromosome", "threshold"]
).any()

assert (qc.id_validation == "PASS").all()
assert (d.retained_reads <= d.scored_reads).all()
assert (d.scored_reads <= d.raw_reads).all()

assert set(d["sample"]) == set(qc["sample"])

all_t = d[d.chromosome == "ALL"].copy()
base = all_t[np.isclose(all_t.threshold, T)].copy()
chrom = d[
    np.isclose(d.threshold, T)
    & d.chromosome.isin(CHROMS)
].copy()

N = base["sample"].nunique()
print("Validated samples:", N)

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png",
                dpi=300, bbox_inches="tight")
    plt.savefig(FIG / f"{name}.pdf",
                bbox_inches="tight")
    plt.close()

def save(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)

def clean(x):
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]

def bootstrap_ci(x, func=np.median, n_boot=3000):
    x = clean(x)
    if len(x) < 2:
        return np.nan, np.nan
    draws = rng.choice(
        x, size=(n_boot, len(x)), replace=True
    )
    vals = [func(a) for a in draws]
    return np.percentile(vals, [2.5, 97.5])

def describe(x):
    x = clean(x)
    if not len(x):
        return {"n": 0}
    lo, hi = bootstrap_ci(x)
    return {
        "n": len(x),
        "mean": np.mean(x),
        "median": np.median(x),
        "sd": np.std(x, ddof=1) if len(x)>1 else np.nan,
        "q25": np.percentile(x, 25),
        "q75": np.percentile(x, 75),
        "min": np.min(x),
        "max": np.max(x),
        "median_ci_low": lo,
        "median_ci_high": hi
    }

def signed_test(x, null=0):
    x = clean(x) - null
    if len(x) < 3:
        return np.nan
    if np.allclose(x, 0):
        return 1.0
    return stats.wilcoxon(x).pvalue

def fdr(df):
    df = df.copy()
    df["q_BH"] = np.nan
    ok = df["p"].notna()
    if ok.any():
        df.loc[ok, "q_BH"] = multipletests(
            df.loc[ok, "p"], method="fdr_bh"
        )[1]
    return df

def divide(a, b):
    return a / b.replace(0, np.nan)

# =====================================================
# 05a RETENTION AND INFORMATION LOSS
# =====================================================

print("\n=== 05a RETENTION ===")

base["unscored_fraction"] = (
    1 - base.preprocessing_retention
)
base["rejected_fraction"] = divide(
    base.scored_reads - base.retained_reads,
    base.raw_reads
)

metrics = [
    "preprocessing_retention",
    "scored_retention",
    "overall_retention",
    "unscored_fraction",
    "rejected_fraction",
    "raw_reads",
    "scored_reads",
    "retained_reads"
]

summary = pd.DataFrame([
    {"metric": m, **describe(base[m])}
    for m in metrics
])

save(summary, "05a_retention_statistics")
print(summary.to_string(index=False))

save(base, "05a_sample_retention")

pooled = pd.DataFrame([{
    "n_samples": N,
    "raw_reads": base.raw_reads.sum(),
    "scored_reads": base.scored_reads.sum(),
    "retained_reads": base.retained_reads.sum(),
    "pooled_preprocessing_retention":
        base.scored_reads.sum()/base.raw_reads.sum(),
    "pooled_overall_retention":
        base.retained_reads.sum()/base.raw_reads.sum()
}])
save(pooled, "05a_pooled_retention")

# Mean sample-level loss decomposition
parts = [
    base.unscored_fraction.mean(),
    base.rejected_fraction.mean(),
    base.overall_retention.mean()
]

labels = [
    "Unscored",
    "Scored but rejected",
    "Retained"
]
colors = ["#9CA3AF", "#D97706", "#16877C"]

fig, ax = plt.subplots(figsize=(10, 2.8))
left = 0
for val, label, color in zip(parts, labels, colors):
    ax.barh(
        0, val*100, left=left,
        color=color, label=label
    )
    if val > .07:
        ax.text(
            left+val*50, 0, f"{val*100:.1f}%",
            ha="center", va="center", color="white"
        )
    left += val*100

ax.set_xlim(0, 100)
ax.set_yticks([])
ax.set_xlabel("Percentage of original reads")
ax.set_title(
    f"DECENT-plus read loss (n={N}, threshold=0.2)"
)
ax.legend(
    loc="upper center", bbox_to_anchor=(.5, -.3),
    ncol=3, frameon=False
)
savefig("05a_01_information_loss")

plt.figure(figsize=(7, 4))
sns.histplot(
    base.overall_retention*100,
    bins=15, color="#16877C"
)
plt.xlabel("Overall retention (%)")
plt.title("Sample-level retention at threshold 0.2")
savefig("05a_02_retention_distribution")

# Threshold sensitivity
rows = []
for t, g in all_t.groupby("threshold"):
    for m in [
        "overall_retention",
        "scored_retention",
        "retained_reads"
    ]:
        rows.append({
            "threshold": t,
            "metric": m,
            **describe(g[m])
        })

threshold_stats = pd.DataFrame(rows)
save(threshold_stats, "05a_threshold_statistics")

s = threshold_stats[
    threshold_stats.metric == "overall_retention"
].sort_values("threshold")

plt.figure(figsize=(8, 5))
plt.plot(
    s.threshold, s["median"]*100,
    marker="o", label="Median"
)
plt.plot(
    s.threshold, s["mean"]*100,
    linestyle="--", label="Mean"
)
plt.fill_between(
    s.threshold,
    s.q25*100, s.q75*100,
    alpha=.18, label="IQR"
)
plt.fill_between(
    s.threshold,
    s.median_ci_low*100,
    s.median_ci_high*100,
    alpha=.25, label="Median 95% CI"
)
plt.axvline(.2, color="gray", linestyle=":")
plt.xlabel("C-score threshold")
plt.ylabel("Original reads retained (%)")
plt.legend()
savefig("05a_03_threshold_sensitivity")

# Paired gains relative to threshold 0.2
p = all_t.pivot(
    index="sample", columns="threshold",
    values="overall_retention"
)

rows = []
for t in p.columns:
    diff = p[t] - p[.2]
    fold = divide(p[t], p[.2])
    rows.append({
        "threshold": t,
        **describe(diff),
        "median_fold_change": fold.median()
    })

save(pd.DataFrame(rows), "05a_threshold_paired_gains")

# =====================================================
# 05b CHROMOSOME BIAS
# =====================================================

print("\n=== 05b CHROMOSOME BIAS ===")

# Compare each autosome with all OTHER autosomes.
# This avoids including the target chromosome in
# its own reference denominator.

aut = d[d.chromosome.isin(AUTO)].copy()

tot = aut.groupby(
    ["sample", "threshold"]
)[["raw_reads", "scored_reads", "retained_reads"]].sum()

tot = tot.add_prefix("auto_").reset_index()

c = d[d.chromosome.isin(CHROMS)].merge(
    tot, on=["sample", "threshold"],
    validate="many_to_one"
)

for count in ["raw_reads", "scored_reads", "retained_reads"]:
    c[f"ref_{count}"] = (
        c[f"auto_{count}"]
        - np.where(c.chromosome.isin(AUTO), c[count], 0)
    )

stages = {
    "preprocessing": ("scored_reads", "raw_reads"),
    "filtering": ("retained_reads", "scored_reads"),
    "overall": ("retained_reads", "raw_reads")
}

for stage, (num, den) in stages.items():
    c[f"ratio_{stage}"] = divide(
        divide(c[num], c[den]),
        divide(c[f"ref_{num}"], c[f"ref_{den}"])
    )

c0 = c[np.isclose(c.threshold, T)].copy()
save(c0, "05b_chromosome_sample_statistics")

rows = []
for stage in stages:
    for ch in AUTO:
        x = c0.loc[
            c0.chromosome == ch, f"ratio_{stage}"
        ]
        rows.append({
            "stage": stage,
            "chromosome": ch,
            **describe(x),
            "p": signed_test(x, 1)
        })

bias = fdr(pd.DataFrame(rows))
save(bias, "05b_chromosome_bias_tests")

print(
    bias[bias.q_BH < .05][
        ["stage", "chromosome", "median", "q_BH"]
    ].to_string(index=False)
)

heat = bias.pivot(
    index="stage", columns="chromosome",
    values="median"
).reindex(
    index=list(stages), columns=AUTO
)

plt.figure(figsize=(15, 3.5))
sns.heatmap(
    heat, cmap="vlag", center=1,
    annot=True, fmt=".2f",
    cbar_kws={"label": "Relative retention"}
)
plt.xlabel("Chromosome")
plt.ylabel("")
savefig("05b_01_stage_specific_bias")

# Bias across thresholds
heat = c[c.chromosome.isin(AUTO)].pivot_table(
    index="threshold", columns="chromosome",
    values="ratio_overall", aggfunc="median"
).reindex(columns=AUTO)

save(heat.reset_index(), "05b_threshold_chromosome_bias")

plt.figure(figsize=(14, 7))
sns.heatmap(
    heat, cmap="vlag", center=1,
    cbar_kws={"label": "Relative retention"}
)
plt.title("Chromosome bias across C-score thresholds")
savefig("05b_02_threshold_chromosome_heatmap")

# Per-sample global chromosome distortion
aut_c = c[c.chromosome.isin(AUTO)].copy()
aut_c["absolute_deviation"] = abs(
    aut_c.ratio_overall - 1
)

distortion = aut_c.groupby(
    ["sample", "threshold"]
).absolute_deviation.median().reset_index()

save(distortion, "05b_sample_chromosome_distortion")

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=distortion,
    x="threshold", y="absolute_deviation",
    color="#9BC4C0", showfliers=False
)
plt.ylabel("Median absolute deviation from ratio 1")
plt.xlabel("C-score threshold")
plt.xticks(rotation=45)
savefig("05b_03_global_chromosome_distortion")

# =====================================================
# 05c Y-CHROMOSOME VALIDATION
# =====================================================

print("\n=== 05c Y VALIDATION ===")

y = d[
    d.chromosome.isin(["chrY", "chrY_nonPAR"])
    & d.sex.isin(["XY", "XX"])
    & ~d.has_sex_chromosome_abnormality
    & ~d.needs_manual_review
].copy()

y["raw_Y_per_million_auto"] = 1e6*divide(
    y.raw_reads, y.raw_autosomal_reads
)

y["retained_Y_per_million_auto"] = 1e6*divide(
    y.retained_reads, y.retained_autosomal_reads
)

y["Y_signal_change"] = (
    y.retained_Y_per_million_auto
    - y.raw_Y_per_million_auto
)

save(y, "05c_Y_sample_statistics")

rows = []
for (ch, sex, t), g in y.groupby(
    ["chromosome", "sex", "threshold"]
):
    for m in [
        "overall_retention",
        "preprocessing_retention",
        "scored_retention",
        "relative_to_autosomes",
        "preprocessing_relative_to_autosomes",
        "filtering_relative_to_autosomes",
        "raw_Y_per_million_auto",
        "retained_Y_per_million_auto"
    ]:
        rows.append({
            "chromosome": ch,
            "sex": sex,
            "threshold": t,
            "metric": m,
            **describe(g[m])
        })

ys = pd.DataFrame(rows)
save(ys, "05c_Y_threshold_statistics")

# Primary test: XY non-PAR Y versus autosomes at 0.2
xy = y[
    (y.sex == "XY")
    & (y.chromosome == "chrY_nonPAR")
    & np.isclose(y.threshold, T)
].copy()

rows = []
for m in [
    "relative_to_autosomes",
    "preprocessing_relative_to_autosomes",
    "filtering_relative_to_autosomes"
]:
    rows.append({
        "metric": m,
        **describe(xy[m]),
        "p": signed_test(xy[m], 1)
    })

yt = fdr(pd.DataFrame(rows))
save(yt, "05c_XY_Y_retention_tests")
print(yt.to_string(index=False))

# Sensitivity to minimum raw Y coverage
rows = []
for minimum in [0, 50, 100, 500]:
    g = xy[xy.raw_reads >= minimum]
    rows.append({
        "minimum_raw_Y_reads": minimum,
        **describe(g.relative_to_autosomes),
        "p": signed_test(g.relative_to_autosomes, 1)
    })

save(fdr(pd.DataFrame(rows)), "05c_Y_depth_sensitivity")

# Y-retention vs autosomal retention
plt.figure(figsize=(7, 6))

plt.scatter(
    divide(xy.retained_autosomal_reads,
           xy.raw_autosomal_reads)*100,
    xy.overall_retention*100,
    alpha=.75, color="#16877C"
)
mx = max(
    (xy.overall_retention*100).max(),
    (divide(xy.retained_autosomal_reads,
            xy.raw_autosomal_reads)*100).max()
)
plt.plot([0, mx], [0, mx], "--", color="gray")
plt.xlabel("Autosomal retention (%)")
plt.ylabel("Non-PAR Y retention (%)")
plt.title(f"XY samples (n={len(xy)})")
savefig("05c_01_Y_vs_autosomes")

# Threshold dependence of Y signal
s = ys[
    (ys.chromosome == "chrY_nonPAR")
    & (ys.sex == "XY")
    & (ys.metric == "relative_to_autosomes")
].sort_values("threshold")

plt.figure(figsize=(8, 5))
plt.plot(s.threshold, s["median"], marker="o")
plt.fill_between(
    s.threshold,
    s.median_ci_low, s.median_ci_high,
    alpha=.2
)
plt.axhline(1, linestyle="--", color="gray")
plt.axvline(.2, linestyle=":", color="gray")
plt.ylabel("Non-PAR Y / autosomal retention")
plt.xlabel("C-score threshold")
savefig("05c_02_Y_threshold_sensitivity")

# XX background versus XY signal
y0 = y[
    (y.chromosome == "chrY_nonPAR")
    & np.isclose(y.threshold, T)
].copy()

long = y0.melt(
    id_vars=["sample", "sex"],
    value_vars=[
        "raw_Y_per_million_auto",
        "retained_Y_per_million_auto"
    ],
    var_name="stage", value_name="Y_signal"
)
long["stage"] = long.stage.map({
    "raw_Y_per_million_auto": "Raw",
    "retained_Y_per_million_auto": "Filtered"
})
long["log_signal"] = np.log10(long.Y_signal + 1)

plt.figure(figsize=(7, 5))
sns.boxplot(
    data=long, x="sex", y="log_signal",
    hue="stage", showfliers=False
)
plt.ylabel("log10(Y reads per million autosomal reads + 1)")
plt.xlabel("TE biopsy sex")
savefig("05c_03_XX_background_XY_signal")

# =====================================================
# 05d DEPTH AND RETENTION
# =====================================================

print("\n=== 05d DEPTH ===")

rows = []
for label, g in [
    ("All samples", base),
    ("Without depth outliers", base[~base.depth_outlier])
]:
    for m in [
        "preprocessing_retention",
        "scored_retention",
        "overall_retention"
    ]:
        rho, pval = stats.spearmanr(g.raw_reads, g[m])
        rows.append({
            "cohort": label,
            "metric": m,
            "n": len(g),
            "spearman_rho": rho,
            "p": pval
        })

depth_stats = fdr(pd.DataFrame(rows))
save(depth_stats, "05d_depth_correlations")
print(depth_stats.to_string(index=False))

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=base,
    x="raw_reads", y="overall_retention",
    hue="category", s=65
)
plt.xscale("log")
plt.xlabel("Original primary mapped reads")
plt.ylabel("Overall retention")
savefig("05d_01_depth_retention")

plt.figure(figsize=(7, 5))
plt.scatter(
    base.raw_reads, base.retained_reads,
    alpha=.7
)
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Original reads")
plt.ylabel("Retained reads")
savefig("05d_02_absolute_read_yield")

# =====================================================
# 05e KARYOTYPE ASSOCIATION
# =====================================================

print("\n=== 05e KARYOTYPE ===")

rows = []
for category, g in base.groupby("category"):
    for m in [
        "preprocessing_retention",
        "scored_retention",
        "overall_retention"
    ]:
        rows.append({
            "category": category,
            "metric": m,
            **describe(g[m])
        })

save(pd.DataFrame(rows), "05e_karyotype_statistics")

rows = []
for m in [
    "preprocessing_retention",
    "scored_retention",
    "overall_retention"
]:
    a = clean(base.loc[base.is_euploid, m])
    b = clean(base.loc[~base.is_euploid, m])

    u, pval = stats.mannwhitneyu(
        a, b, alternative="two-sided"
    )

    # Rank-biserial effect size:
    # positive = higher values in euploid samples
    effect = 2*u/(len(a)*len(b)) - 1

    boot = []
    for _ in range(3000):
        aa = rng.choice(a, len(a), replace=True)
        bb = rng.choice(b, len(b), replace=True)
        boot.append(np.median(aa)-np.median(bb))

    lo, hi = np.percentile(boot, [2.5, 97.5])

    rows.append({
        "metric": m,
        "n_euploid": len(a),
        "n_non_euploid": len(b),
        "median_euploid": np.median(a),
        "median_non_euploid": np.median(b),
        "median_difference": np.median(a)-np.median(b),
        "difference_ci_low": lo,
        "difference_ci_high": hi,
        "rank_biserial": effect,
        "p": pval
    })

kt = fdr(pd.DataFrame(rows))
save(kt, "05e_euploid_comparison")
print(kt.to_string(index=False))

plt.figure(figsize=(9, 5))
sns.boxplot(
    data=base, x="category",
    y="overall_retention",
    color="#9BC4C0", showfliers=False
)
sns.stripplot(
    data=base, x="category",
    y="overall_retention",
    color="#263238", alpha=.55
)
plt.xticks(rotation=20)
plt.xlabel("TE biopsy category")
plt.ylabel("Overall retention")
savefig("05e_01_retention_by_karyotype")

# Exploratory adjusted association
import statsmodels.formula.api as smf

reg = base.copy()
reg["log_depth"] = np.log10(reg.raw_reads)
reg["euploid"] = reg.is_euploid.astype(int)
reg["logit_retention"] = np.log(
    reg.overall_retention.clip(1e-8, 1-1e-8)
    / (1-reg.overall_retention.clip(1e-8, 1-1e-8))
)

fit = smf.ols(
    "logit_retention ~ euploid + log_depth + C(B_group)",
    data=reg
).fit(cov_type="HC3")

with open(OUT / "05e_adjusted_regression.txt", "w") as f:
    f.write(fit.summary().as_text())

# =====================================================
# 05f AFFECTED CHROMOSOME REPRESENTATION
# =====================================================

print("\n=== 05f AFFECTED CHROMOSOMES ===")

# Only unambiguous whole-chromosome events.
# Segmental and mosaic events are not suitable for
# whole-chromosome signal interpretation.

eligible = base[
    (base.category == "Whole-chromosome")
    & ~base.manually_curated
    & ~base.needs_manual_review
    & ~base.is_mosaic
    & ~base.has_sex_chromosome_abnormality
].copy()

ev = events[
    events["sample"].isin(eligible["sample"])
    & (events.event_type == "Whole-chromosome")
    & ~events.event_mosaic
    & ~events.needs_manual_review
].copy()

ev["chromosome"] = "chr" + ev.chromosome.astype(str)

ev = ev.drop_duplicates(
    ["sample", "chromosome", "direction"]
)

# Check event table against curated metadata
expected = eligible.set_index("sample").n_events
observed = ev.groupby("sample").size()

valid_samples = [
    s for s in expected.index
    if observed.get(s, 0) == expected[s]
]

ev = ev[ev["sample"].isin(valid_samples)]

ev = ev.merge(
    eligible[["sample", "affected_chromosomes"]],
    on="sample", validate="many_to_one"
)

ev = ev[
    ev.apply(
        lambda r: r.chromosome.replace("chr", "")
        in str(r.affected_chromosomes).split(";"),
        axis=1
    )
]

# Exclude all affected chromosomes from reference
affected = ev.groupby("sample").chromosome.apply(set).to_dict()

ref = aut_c[
    aut_c["sample"].isin(affected)
].copy()

ref = ref[
    ~ref.apply(
        lambda r: r.chromosome in affected[r["sample"]],
        axis=1
    )
]

ref = ref.groupby(
    ["sample", "threshold"]
)[["raw_reads", "retained_reads"]].sum().reset_index()

ref = ref.rename(columns={
    "raw_reads": "unaffected_raw",
    "retained_reads": "unaffected_retained"
})

signal = aut_c.merge(
    ev[["sample", "chromosome", "direction"]],
    on=["sample", "chromosome"],
    validate="many_to_one"
).merge(
    ref, on=["sample", "threshold"],
    validate="many_to_one"
)

signal["relative_retention"] = divide(
    divide(signal.retained_reads, signal.raw_reads),
    divide(signal.unaffected_retained,
           signal.unaffected_raw)
)

# Positive direction-adjusted change:
# gains become more represented, losses less represented.
signal["log2_representation_change"] = np.log2(
    signal.relative_retention.where(
        signal.relative_retention > 0
    )
)

signal["direction_adjusted_change"] = (
    signal.log2_representation_change
    * signal.direction.map({"Gain": 1, "Loss": -1})
)

save(signal, "05f_affected_chromosome_events")

# Aggregate multiple events within each embryo
sample_signal = signal.groupby(
    ["sample", "threshold"]
).direction_adjusted_change.mean().reset_index()

rows = []
for t, g in sample_signal.groupby("threshold"):
    rows.append({
        "threshold": t,
        **describe(g.direction_adjusted_change),
        "p": signed_test(g.direction_adjusted_change)
    })

if rows:
    st = fdr(pd.DataFrame(rows))
    save(st, "05f_affected_chromosome_tests")
    print(st.to_string(index=False))

    plt.figure(figsize=(8, 5))
    plt.plot(st.threshold, st["median"], marker="o")
    plt.fill_between(
        st.threshold,
        st.median_ci_low, st.median_ci_high,
        alpha=.2
    )
    plt.axhline(0, linestyle="--", color="gray")
    plt.ylabel("Direction-adjusted log2 representation change")
    plt.xlabel("C-score threshold")
    savefig("05f_01_affected_chromosome_signal")

print("Eligible whole-chromosome samples:", len(eligible))
print("Samples with validated events:", signal["sample"].nunique())

# =====================================================
# 05g OUTLIER SENSITIVITY
# =====================================================

print("\n=== 05g SENSITIVITY ===")

rows = []
for label, g in [
    ("All validated", base),
    ("No depth outliers", base[~base.depth_outlier]),
    ("Euploid only", base[base.is_euploid]),
    ("Non-euploid only", base[~base.is_euploid])
]:
    for m in [
        "preprocessing_retention",
        "scored_retention",
        "overall_retention"
    ]:
        rows.append({
            "cohort": label,
            "metric": m,
            **describe(g[m])
        })

save(pd.DataFrame(rows), "05g_sensitivity_analysis")

# =====================================================
# 05h SUMMARY
# =====================================================

print("\n=== FINAL SUMMARY ===")
print("Samples:", N)
print("Thresholds:", all_t.threshold.nunique())
print("XY non-PAR Y samples:", len(xy))
print("Mean retention:", base.overall_retention.mean())
print("Median retention:", base.overall_retention.median())
print("Median retained reads:", base.retained_reads.median())
print("Tables:", len(list(OUT.glob("*.csv"))))
print("PNG figures:", len(list(FIG.glob("*.png"))))
print("PDF figures:", len(list(FIG.glob("*.pdf"))))
print("\n=== STATISTICAL VALIDATION COMPLETE ===")

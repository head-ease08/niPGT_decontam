from pathlib import Path
from itertools import product
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path.home() / "validation"
P = BASE / "results/cnv_pilot"
E = P / "evaluation"
OUT = E / "comprehensive"
FIG = BASE / "figures/cnv_pilot"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

ORDER = [
    "raw",
    "depth_matched_020",
    "threshold_020",
    "threshold_025",
    "threshold_030",
    "threshold_050",
    "threshold_080",
    "threshold_100"
]

LABELS = [
    "Raw", "Depth-matched",
    "0.20", "0.25", "0.30",
    "0.50", "0.80", "1.00"
]

LABEL = dict(zip(ORDER, LABELS))

COLORS = dict(zip(ORDER, [
    "#64748B", "#94A3B8",
    "#C2410C", "#EA580C", "#F59E0B",
    "#0D9488", "#047857", "#2563EB"
]))

AUTOSOMES = [f"chr{i}" for i in range(1, 23)]
RNG = np.random.default_rng(42)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["savefig.dpi"] = 300

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close()

def divide(a, b):
    return a / b if b else np.nan

def ordered(df):
    return df.set_index("condition").reindex(ORDER)

def finish(df, name):
    df.to_csv(OUT / f"{name}.csv", index=False)

# ============================================================
# INPUT AND QC
# ============================================================

calls = pd.read_csv(E / "chromosome_calls.csv")
emb = pd.read_csv(E / "embryo_concordance.csv")
gt = pd.read_csv(P / "pilot_ground_truth_autosomes.csv")
manifest = pd.read_csv(P / "experiment_manifest.csv")
samples = pd.read_csv(P / "pilot_samples.csv")

assert len(gt) == 220
assert gt["sample"].nunique() == 10
assert len(calls) == 220 * 8 * 3
assert len(manifest) == 80
assert not manifest.duplicated(
    ["sample", "condition"]
).any()

assert not calls.duplicated(
    ["sample", "condition", "chromosome", "cutoff"]
).any()

assert set(calls.condition) == set(ORDER)
assert set(gt.chromosome) == set(AUTOSOMES)
assert (gt.expected_CN != 2).sum() == 5

SAMPLES = gt["sample"].unique().tolist()

print("INPUT QC: PASS", flush=True)

# ============================================================
# A. EXTENDED PERFORMANCE METRICS
# ============================================================

performance = []
direction = []
embryo_metrics = []

for (condition, cutoff), g in calls.groupby(
    ["condition", "cutoff"], sort=False
):
    truth = g.expected_CN.to_numpy()
    pred = g.predicted_CN.to_numpy()

    called = np.isfinite(pred)
    abnormal = truth != 2
    normal = ~abnormal
    pred_abnormal = called & (pred != 2)

    correct = called & (truth == pred)

    tp_exact = int((abnormal & correct).sum())
    tn = int((normal & correct).sum())
    fp = int((normal & pred_abnormal).sum())

    wrong_abnormal = int((
        abnormal & pred_abnormal & ~correct
    ).sum())

    tp_binary = int((abnormal & pred_abnormal).sum())

    fn_binary_called = int((
        abnormal & called & ~pred_abnormal
    ).sum())

    fn_binary_all = int(abnormal.sum() - tp_binary)

    sensitivity = divide(tp_exact, abnormal.sum())
    specificity = divide(tn, normal.sum())

    precision_exact = divide(
        tp_exact, pred_abnormal.sum()
    )

    f1_exact = divide(
        2 * tp_exact,
        2 * tp_exact + fp + wrong_abnormal
        + abnormal.sum() - tp_exact
    )

    # Binary MCC among called chromosomes only.
    # No-calls are reported separately.

    mcc_den = np.sqrt(
        float(tp_binary + fp)
        * (tp_binary + fn_binary_called)
        * (tn + fp)
        * (tn + fn_binary_called)
    )

    mcc = divide(
        tp_binary * tn - fp * fn_binary_called,
        mcc_den
    )

    sens_lo, sens_hi = proportion_confint(
        tp_exact, int(abnormal.sum()),
        alpha=0.05, method="beta"
    )

    exact_embryos = g.groupby("sample").correct.all()

    performance.append({
        "condition": condition,
        "cutoff": cutoff,
        "n_chromosomes": len(g),
        "TP_exact": tp_exact,
        "TN": tn,
        "FP": fp,
        "wrong_abnormal_CN": wrong_abnormal,
        "missed_or_wrong_aneuploidies":
            int(abnormal.sum() - tp_exact),
        "no_calls": int((~called).sum()),
        "normal_no_calls": int((normal & ~called).sum()),
        "abnormal_no_calls": int((abnormal & ~called).sum()),
        "sensitivity_exact": sensitivity,
        "sensitivity_CI_low": sens_lo,
        "sensitivity_CI_high": sens_hi,
        "specificity_all": specificity,
        "balanced_accuracy_exact":
            (sensitivity + specificity) / 2,
        "concordance": correct.mean(),
        "concordance_called":
            divide(correct.sum(), called.sum()),
        "call_rate": called.mean(),
        "precision_exact": precision_exact,
        "F1_exact": f1_exact,
        "binary_sensitivity_all":
            divide(tp_binary, abnormal.sum()),
        "binary_specificity_called":
            divide(tn, tn + fp),
        "binary_MCC_called": mcc,
        "binary_FN_including_no_calls": fn_binary_all,
        "FP_per_embryo": fp / 10,
        "exact_embryos": int(exact_embryos.sum())
    })

    for name, mask in [
        ("Gain", truth > 2),
        ("Loss", truth < 2)
    ]:
        direction.append({
            "condition": condition,
            "cutoff": cutoff,
            "event": name,
            "n_events": int(mask.sum()),
            "exact_detected": int((mask & correct).sum()),
            "no_calls": int((mask & ~called).sum()),
            "sensitivity":
                divide((mask & correct).sum(), mask.sum())
        })

    for sample, h in g.groupby("sample"):
        embryo_metrics.append({
            "condition": condition,
            "cutoff": cutoff,
            "sample": sample,
            "correct_chromosomes": int(h.correct.sum()),
            "concordance": h.correct.mean(),
            "no_calls": int(h.no_call.sum()),
            "FP": int((
                (h.expected_CN == 2)
                & h.predicted_CN.notna()
                & (h.predicted_CN != 2)
            ).sum()),
            "exact_match": bool(h.correct.all())
        })

perf = pd.DataFrame(performance)
directions = pd.DataFrame(direction)
em = pd.DataFrame(embryo_metrics)

finish(perf, "01_extended_performance")
finish(directions, "02_gain_loss_detection")
finish(em, "03_embryo_metrics")

primary = perf[perf.cutoff == 0.8].copy()
finish(primary, "04_primary_performance")

print("\n=== PRIMARY PERFORMANCE ===")
print(ordered(primary)[[
    "concordance", "concordance_called",
    "sensitivity_exact", "specificity_all",
    "balanced_accuracy_exact", "precision_exact",
    "F1_exact", "binary_MCC_called",
    "no_calls", "FP"
]].round(4).to_string())

print("\n=== ROBUSTNESS: CONCORDANCE (%) ===")
print((perf.pivot(
    index="condition",
    columns="cutoff",
    values="concordance"
).reindex(ORDER) * 100).round(2).to_string())

print("\n=== GAIN / LOSS DETECTION ===")
print(directions[
    directions.cutoff == 0.8
].pivot(
    index="condition",
    columns="event",
    values="exact_detected"
).reindex(ORDER).to_string())

# ============================================================
# B. PAIRED STATISTICS AND LEAVE-ONE-OUT
# ============================================================

wide = em[em.cutoff == 0.8].pivot(
    index="sample",
    columns="condition",
    values="concordance"
).reindex(columns=ORDER)

assert wide.shape == (10, 8)
assert not wide.isna().any().any()

wide.to_csv(OUT / "05_embryo_concordance_matrix.csv")

comparisons = [
    ("threshold_020", "raw"),
    ("depth_matched_020", "raw"),
    ("threshold_020", "depth_matched_020"),
    ("threshold_050", "threshold_020"),
    ("threshold_080", "threshold_020"),
    ("threshold_080", "raw"),
    ("threshold_100", "raw"),
    ("threshold_080", "threshold_100")
]

signs = np.array(list(product([-1, 1], repeat=10)))

paired = []
loo_rows = []

for a, b in comparisons:
    delta = (wide[a] - wide[b]).to_numpy()

    observed = abs(delta.mean())

    null = np.abs(
        (signs * delta).mean(axis=1)
    )

    p_perm = float(
        (null >= observed - 1e-12).mean()
    )

    p_w = (
        wilcoxon(delta).pvalue
        if np.any(np.abs(delta) > 1e-12)
        else 1.0
    )

    boot = RNG.choice(
        delta, size=(10000, 10), replace=True
    ).mean(axis=1)

    lo, hi = np.quantile(boot, [0.025, 0.975])

    loo = []

    for i, sample in enumerate(wide.index):
        value = np.delete(delta, i).mean() * 100
        loo.append(value)

        loo_rows.append({
            "method": a,
            "reference": b,
            "excluded_sample": sample,
            "difference_pp": value
        })

    paired.append({
        "method": a,
        "reference": b,
        "n_embryos": 10,
        "improved": int((delta > 1e-12).sum()),
        "unchanged": int((np.abs(delta) <= 1e-12).sum()),
        "worsened": int((delta < -1e-12).sum()),
        "mean_difference_pp": delta.mean() * 100,
        "median_difference_pp": np.median(delta) * 100,
        "bootstrap_CI_low_pp": lo * 100,
        "bootstrap_CI_high_pp": hi * 100,
        "wilcoxon_p": p_w,
        "permutation_p": p_perm,
        "LOO_min_pp": min(loo),
        "LOO_max_pp": max(loo),
        "LOO_direction_stable":
            bool(min(loo) > 0 or max(loo) < 0)
    })

paired = pd.DataFrame(paired)

for col in ["wilcoxon", "permutation"]:
    paired[f"{col}_q"] = multipletests(
        paired[f"{col}_p"], method="fdr_bh"
    )[1]

finish(paired, "06_paired_statistics")
finish(pd.DataFrame(loo_rows), "07_leave_one_out")

print("\n=== PAIRED STATISTICS ===")
print(paired[[
    "method", "reference",
    "improved", "worsened",
    "mean_difference_pp",
    "bootstrap_CI_low_pp",
    "bootstrap_CI_high_pp",
    "permutation_p", "permutation_q",
    "LOO_min_pp", "LOO_max_pp"
]].round(4).to_string(index=False))

# ============================================================
# C. BIN-LEVEL COVERAGE, MAPD AND CN DEVIATIONS
# ============================================================

coverage = []
chrom_coverage = []
reference_coords = None

truth_map = gt.set_index(
    ["sample", "chromosome"]
).expected_CN.to_dict()

for condition in ORDER:
    print(f"\nCoverage analysis: {condition}", flush=True)

    d = P / "ginkgo" / condition

    cn = pd.read_csv(d / "SegCopy", sep="\t")
    norm = pd.read_csv(d / "SegNorm", sep="\t")

    coords = ["CHR", "START", "END"]

    assert cn[coords].equals(norm[coords])

    if reference_coords is None:
        reference_coords = cn[coords].copy()
    else:
        assert cn[coords].equals(reference_coords)

    chrom = cn.CHR.to_numpy()
    auto = np.isin(chrom, AUTOSOMES)

    lengths = (
        cn.END - cn.START + 1
    ).to_numpy(dtype=float)

    assert (lengths > 0).all()

    same_chrom = chrom[1:] == chrom[:-1]

    adjacent_auto = (
        same_chrom & auto[1:] & auto[:-1]
    )

    for sample in SAMPLES:
        count_path = d / f"{sample}.counts"

        counts = np.loadtxt(count_path, skiprows=1).reshape(-1)

        assert len(counts) == len(cn)
        assert np.isfinite(counts).all()
        assert (counts >= 0).all()

        m = manifest[
            (manifest["sample"] == sample)
            & (manifest.condition == condition)
        ].iloc[0]

        assert counts.sum() == m.expected_reads

        x = counts[auto]
        y = norm[sample].to_numpy(dtype=float)
        c = cn[sample].to_numpy(dtype=float)

        assert np.isfinite(y).all()
        assert np.isfinite(c).all()

        # MAPD on log2-normalized positive bins.
        # Zero-containing pairs are excluded and reported.

        positive_pairs = (
            adjacent_auto
            & (y[1:] > 0)
            & (y[:-1] > 0)
        )

        logy = np.full(len(y), np.nan)
        logy[y > 0] = np.log2(y[y > 0])

        mapd = (
            np.median(
                np.abs(np.diff(logy)[positive_pairs])
            )
            if positive_pairs.any() else np.nan
        )

        # Linear adjacent-bin differences include zeros.
        linear_mapd = np.median(
            np.abs(np.diff(y)[adjacent_auto])
        )

        expected = np.array([
            truth_map.get((sample, ch), np.nan)
            for ch in chrom
        ])

        wrong = auto & (c != expected)

        normal_chr = auto & (expected == 2)

        gain = normal_chr & (c > 2)
        loss = normal_chr & (c < 2)

        weights = lengths[auto]

        coverage.append({
            "condition": condition,
            "sample": sample,
            "retained_reads": int(counts.sum()),
            "retention": m.expected_retention,
            "autosomal_reads": int(x.sum()),
            "n_autosomal_bins": len(x),
            "zero_bin_fraction": (x == 0).mean(),
            "bins_below_5_reads": (x < 5).mean(),
            "bins_below_10_reads": (x < 10).mean(),
            "median_bin_reads": np.median(x),
            "mean_bin_reads": x.mean(),
            "bin_count_CV": divide(x.std(), x.mean()),
            "normalized_MAD": np.median(
                np.abs(y[auto] - np.median(y[auto]))
            ),
            "MAPD_log2_positive": mapd,
            "MAPD_linear_all": linear_mapd,
            "MAPD_valid_pair_fraction": divide(
                positive_pairs.sum(),
                adjacent_auto.sum()
            ),
            "max_CN": c[auto].max(),
            "fraction_CN_above_4":
                lengths[auto & (c > 4)].sum()
                / weights.sum(),
            "incorrect_CN_span_fraction":
                lengths[wrong].sum() / weights.sum(),
            "false_gain_span_fraction":
                divide(lengths[gain].sum(),
                       lengths[normal_chr].sum()),
            "false_loss_span_fraction":
                divide(lengths[loss].sum(),
                       lengths[normal_chr].sum())
        })

        for ch in AUTOSOMES:
            mask = chrom == ch
            z = counts[mask]
            w = lengths[mask]
            expected_cn = truth_map[(sample, ch)]

            chrom_coverage.append({
                "condition": condition,
                "sample": sample,
                "chromosome": ch,
                "expected_CN": expected_cn,
                "reads": int(z.sum()),
                "n_bins": len(z),
                "zero_bin_fraction": (z == 0).mean(),
                "median_bin_reads": np.median(z),
                "incorrect_CN_span_fraction":
                    w[c[mask] != expected_cn].sum()
                    / w.sum()
            })

cov = pd.DataFrame(coverage)
cc = pd.DataFrame(chrom_coverage)

assert len(cov) == 80
assert len(cc) == 1760

cov = cov.merge(
    em[em.cutoff == 0.8][[
        "condition", "sample", "concordance",
        "FP", "no_calls"
    ]],
    on=["condition", "sample"],
    validate="one_to_one"
)

cov = cov.merge(
    samples[["sample", "pilot_group"]],
    on="sample",
    validate="many_to_one"
)

finish(cov, "08_bin_level_metrics")
finish(cc, "09_chromosome_coverage")

cov_summary = cov.groupby(
    "condition"
).median(numeric_only=True).reindex(ORDER)

cov_summary.to_csv(OUT / "10_coverage_summary.csv")

print("\n=== COVERAGE AND NOISE ===")
print(cov_summary[[
    "zero_bin_fraction",
    "median_bin_reads",
    "bin_count_CV",
    "MAPD_log2_positive",
    "MAPD_valid_pair_fraction",
    "incorrect_CN_span_fraction"
]].round(4).to_string())

# ============================================================
# D. COVERAGE: PAIRED COMPARISONS
# ============================================================

coverage_tests = []

metrics = [
    "zero_bin_fraction",
    "bins_below_5_reads",
    "bin_count_CV",
    "MAPD_log2_positive",
    "MAPD_linear_all",
    "incorrect_CN_span_fraction"
]

for metric in metrics:
    w = cov.pivot(
        index="sample",
        columns="condition",
        values=metric
    )

    for a, b in [
        ("threshold_020", "raw"),
        ("threshold_020", "depth_matched_020"),
        ("threshold_080", "raw")
    ]:
        delta = (w[a] - w[b]).dropna().to_numpy()
        n = len(delta)

        if n == 0:
            continue

        ss = np.array(list(
            product([-1, 1], repeat=n)
        ))

        null = np.abs(
            (ss * delta).mean(axis=1)
        )

        p = (
            null >= abs(delta.mean()) - 1e-12
        ).mean()

        boot = RNG.choice(
            delta, size=(10000, n), replace=True
        ).mean(axis=1)

        lo, hi = np.quantile(boot, [0.025, 0.975])

        coverage_tests.append({
            "metric": metric,
            "method": a,
            "reference": b,
            "n": n,
            "mean_difference": delta.mean(),
            "median_difference": np.median(delta),
            "CI_low": lo,
            "CI_high": hi,
            "permutation_p": p
        })

ct = pd.DataFrame(coverage_tests)

ct["permutation_q"] = multipletests(
    ct.permutation_p, method="fdr_bh"
)[1]

finish(ct, "11_coverage_paired_tests")

print("\n=== COVERAGE: 0.20 VS DEPTH-MATCHED ===")
print(ct[
    (ct.method == "threshold_020")
    & (ct.reference == "depth_matched_020")
][[
    "metric", "mean_difference",
    "CI_low", "CI_high",
    "permutation_p", "permutation_q"
]].round(5).to_string(index=False))

# ============================================================
# E. RETENTION AND COVERAGE ASSOCIATIONS
# ============================================================

correlations = []

# Separate conditions to avoid treating repeated
# measurements from the same embryo as independent.

for condition, g in cov.groupby("condition"):
    for metric in [
        "retention",
        "autosomal_reads",
        "zero_bin_fraction",
        "bin_count_CV",
        "MAPD_log2_positive"
    ]:
        h = g[[metric, "concordance"]].dropna()

        if (
            len(h) < 3
            or h[metric].nunique() < 2
            or h.concordance.nunique() < 2
        ):
            rho, p = np.nan, np.nan
        else:
            rho, p = spearmanr(
                h[metric], h.concordance
            )

        correlations.append({
            "condition": condition,
            "metric": metric,
            "n": len(h),
            "spearman_rho": rho,
            "p_value": p
        })

cor = pd.DataFrame(correlations)
valid = cor.p_value.notna()
cor["q_value"] = np.nan

if valid.any():
    cor.loc[valid, "q_value"] = multipletests(
        cor.loc[valid, "p_value"],
        method="fdr_bh"
    )[1]

finish(cor, "12_condition_specific_correlations")

# Within-embryo association across the six thresholds.
# Descriptive; not an independent pooled correlation.

threshold_conditions = ORDER[2:]
within = []

for sample, g in cov[
    cov.condition.isin(threshold_conditions)
].groupby("sample"):

    for metric in [
        "retention",
        "zero_bin_fraction",
        "MAPD_log2_positive"
    ]:
        h = g[[metric, "concordance"]].dropna()

        if (
            len(h) >= 3
            and h[metric].nunique() > 1
            and h.concordance.nunique() > 1
        ):
            rho = spearmanr(
                h[metric], h.concordance
            ).statistic
        else:
            rho = np.nan

        within.append({
            "sample": sample,
            "metric": metric,
            "spearman_rho": rho
        })

finish(
    pd.DataFrame(within),
    "13_within_embryo_correlations"
)

# ============================================================
# F. FIGURES
# ============================================================

print("\nGenerating figures...", flush=True)

# 1. Main concordance

p = ordered(primary)

plt.figure(figsize=(10, 5))
bars = plt.bar(
    LABELS, p.concordance * 100,
    color=[COLORS[c] for c in ORDER]
)

plt.bar_label(bars, fmt="%.1f", padding=3)
plt.ylabel("Autosomal concordance (%)")
plt.xlabel("C-score threshold / control")
plt.ylim(0, 100)
plt.title("CNV concordance with embryo biopsy")
plt.xticks(rotation=20)
savefig("01_CNV_concordance")

# 2. Performance by threshold

t = p.loc[threshold_conditions]
x = [0.20, 0.25, 0.30, 0.50, 0.80, 1.00]

plt.figure(figsize=(9, 5))

for metric, name in [
    ("concordance", "Concordance"),
    ("sensitivity_exact", "Exact sensitivity"),
    ("specificity_all", "Specificity incl. no-calls"),
    ("balanced_accuracy_exact", "Balanced accuracy")
]:
    plt.plot(
        x, t[metric] * 100,
        marker="o", label=name
    )

plt.axhline(
    p.loc["raw", "concordance"] * 100,
    linestyle="--", color="#64748B",
    label="Raw concordance"
)

plt.xlabel("C-score threshold")
plt.ylabel("Performance (%)")
plt.ylim(0, 105)
plt.legend()
plt.title("Threshold-dependent CNV performance")
savefig("02_threshold_performance")

# 3. Robustness

robust = perf.pivot(
    index="condition",
    columns="cutoff",
    values="concordance"
).reindex(ORDER) * 100

robust.index = LABELS

plt.figure(figsize=(7, 6))
sns.heatmap(
    robust, annot=True, fmt=".1f",
    cmap="YlGnBu", vmin=0, vmax=100,
    cbar_kws={"label": "Concordance (%)"}
)
plt.xlabel("Required chromosome span fraction")
plt.ylabel("")
plt.title("Robustness of chromosome calling")
savefig("03_calling_robustness")

# 4. Per-embryo concordance

plt.figure(figsize=(11, 6))
h = wide * 22
h.columns = LABELS

sns.heatmap(
    h.round().astype(int),
    annot=True, fmt="d",
    cmap="YlGnBu", vmin=0, vmax=22,
    cbar_kws={"label": "Correct autosomes / 22"}
)

plt.xlabel("")
plt.ylabel("")
plt.title("CNV concordance by embryo")
savefig("04_embryo_heatmap")

# 5. Known aneuploidies

events = calls[
    (calls.cutoff == 0.8)
    & (calls.expected_CN != 2)
].copy()

events["event"] = (
    events["sample"] + " "
    + events.chromosome
    + " (CN="
    + events.expected_CN.astype(str) + ")"
)

event_matrix = events.pivot(
    index="event",
    columns="condition",
    values="predicted_CN"
).reindex(columns=ORDER)

expected_matrix = events.pivot(
    index="event",
    columns="condition",
    values="expected_CN"
).reindex(columns=ORDER)

status = np.where(
    event_matrix.isna(), 0,
    np.where(
        event_matrix == expected_matrix, 2, 1
    )
)

annotations = event_matrix.map(
    lambda v: "NC" if pd.isna(v) else str(int(v))
)

from matplotlib.colors import ListedColormap

plt.figure(figsize=(11, 4))
sns.heatmap(
    status,
    annot=annotations.to_numpy(),
    fmt="",
    cmap=ListedColormap([
        "#D1D5DB", "#FCA5A5", "#86EFAC"
    ]),
    vmin=0, vmax=2,
    cbar=False,
    xticklabels=LABELS,
    yticklabels=event_matrix.index,
    linewidths=0.5
)

plt.title("Known aneuploidies: predicted copy number")
savefig("05_known_aneuploidies")

# 6. Paired depth-matched comparison

subset = [
    "raw", "depth_matched_020", "threshold_020"
]

plt.figure(figsize=(7, 5))

for sample, row in wide.iterrows():
    plt.plot(
        range(3), row[subset] * 100,
        color="#94A3B8", alpha=0.65,
        marker="o"
    )

plt.plot(
    range(3), wide[subset].mean() * 100,
    color="#B91C1C", linewidth=3,
    marker="o", label="Mean"
)

plt.xticks(
    range(3),
    ["Raw", "Depth-matched", "C-score 0.20"]
)

plt.ylabel("Autosomal concordance (%)")
plt.ylim(0, 105)
plt.legend()
plt.title("Paired comparison at matched read depth")
savefig("06_depth_matched_concordance")

# 7. Empty bins

plt.figure(figsize=(10, 5))

sns.boxplot(
    data=cov, x="condition",
    y="zero_bin_fraction",
    order=ORDER, color="#93C5FD"
)

sns.stripplot(
    data=cov, x="condition",
    y="zero_bin_fraction",
    order=ORDER, color="#334155",
    size=4
)

plt.xticks(range(8), LABELS, rotation=20)
plt.xlabel("")
plt.ylabel("Fraction of empty autosomal bins")
plt.title("Loss of genomic bin coverage")
savefig("07_empty_bins")

# 8. MAPD

plt.figure(figsize=(10, 5))

sns.boxplot(
    data=cov, x="condition",
    y="MAPD_log2_positive",
    order=ORDER, color="#99D5C9"
)

sns.stripplot(
    data=cov, x="condition",
    y="MAPD_log2_positive",
    order=ORDER, color="#334155",
    size=4
)

plt.xticks(range(8), LABELS, rotation=20)
plt.xlabel("")
plt.ylabel("MAPD (positive adjacent bins)")
plt.title("Local variability of normalized CNV signal")
savefig("08_MAPD")

# 9. Genome-span disagreement

plt.figure(figsize=(10, 5))

sns.boxplot(
    data=cov, x="condition",
    y="incorrect_CN_span_fraction",
    order=ORDER, color="#F4B4A6"
)

sns.stripplot(
    data=cov, x="condition",
    y="incorrect_CN_span_fraction",
    order=ORDER, color="#334155",
    size=4
)

plt.xticks(range(8), LABELS, rotation=20)
plt.xlabel("")
plt.ylabel("Fraction of represented autosomal span")
plt.title("Genomic span with CN differing from biopsy")
savefig("09_incorrect_CN_span")

# 10. Retention and concordance

plt.figure(figsize=(8, 6))

for condition in threshold_conditions:
    g = cov[cov.condition == condition]

    plt.scatter(
        g.retention * 100,
        g.concordance * 100,
        color=COLORS[condition],
        label=LABEL[condition],
        s=45, alpha=0.8
    )

plt.xlabel("Retained nuclear reads (%)")
plt.ylabel("Autosomal concordance (%)")
plt.legend(title="C-score")
plt.title("Read retention and CNV concordance")
savefig("10_retention_concordance")

# 11. False positives and no-calls

plt.figure(figsize=(10, 5))

plt.bar(
    LABELS, p.FP,
    label="Incorrect abnormal calls",
    color="#D97757"
)

plt.bar(
    LABELS, p.no_calls,
    bottom=p.FP,
    label="No calls",
    color="#94A3B8"
)

plt.xticks(rotation=20)
plt.ylabel("Number of autosomes")
plt.legend()
plt.title("False positives and ambiguous predictions")
savefig("11_FP_no_calls")

# 12. Paired effect sizes

r = paired.copy()

names = [
    f"{LABEL[a]} vs {LABEL[b]}"
    for a, b in zip(r.method, r.reference)
]

y = np.arange(len(r))

plt.figure(figsize=(9, 6))

plt.errorbar(
    r.mean_difference_pp, y,
    xerr=[
        r.mean_difference_pp - r.bootstrap_CI_low_pp,
        r.bootstrap_CI_high_pp - r.mean_difference_pp
    ],
    fmt="o", capsize=4,
    color="#334155"
)

plt.axvline(0, color="#94A3B8", linestyle="--")
plt.yticks(y, names)
plt.gca().invert_yaxis()
plt.xlabel("Paired concordance difference (percentage points)")
plt.title("Mean paired effects and bootstrap 95% CIs")
savefig("12_paired_effect_sizes")

# 13. Chromosome-specific empty bins

heat = cc.groupby(
    ["condition", "chromosome"]
).zero_bin_fraction.median().unstack()

heat = heat.reindex(
    index=ORDER, columns=AUTOSOMES
)

heat.index = LABELS

plt.figure(figsize=(13, 5))

sns.heatmap(
    heat * 100, cmap="OrRd",
    cbar_kws={"label": "Median empty bins (%)"}
)

plt.xlabel("Chromosome")
plt.ylabel("")
plt.title("Chromosome-specific coverage loss")
savefig("13_chromosome_coverage_heatmap")

# ============================================================
# G. FINAL INTEGRATED TABLE
# ============================================================

final = primary.merge(
    cov_summary.reset_index()[[
        "condition",
        "retention",
        "retained_reads",
        "zero_bin_fraction",
        "median_bin_reads",
        "MAPD_log2_positive",
        "MAPD_linear_all",
        "MAPD_valid_pair_fraction",
        "normalized_MAD",
        "incorrect_CN_span_fraction"
    ]],
    on="condition",
    validate="one_to_one"
)

final = ordered(final).reset_index()

finish(final, "14_integrated_summary")

print("\n=== FINAL INTEGRATED SUMMARY ===")
print(final[[
    "condition",
    "retention",
    "concordance",
    "sensitivity_exact",
    "specificity_all",
    "zero_bin_fraction",
    "MAPD_log2_positive",
    "incorrect_CN_span_fraction"
]].round(4).to_string(index=False))

print("\n=== OUTPUT FILES ===")
print("CSV tables:", len(list(OUT.glob("*.csv"))))
print("PNG figures:", len(list(FIG.glob("*.png"))))
print("PDF figures:", len(list(FIG.glob("*.pdf"))))

print("\n=== COMPREHENSIVE CNV VALIDATION COMPLETE ===")

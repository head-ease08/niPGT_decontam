from pathlib import Path
from itertools import product
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
import pysam

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings(
    "ignore", message="All-NaN slice encountered"
)

BASE = Path.home() / "validation"
P = BASE / "results/cnv_pilot"
OUT = P / "regional_bias"
FIG = BASE / "figures/regional_bias"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

ORDER = [
    "raw", "depth_matched_020",
    "threshold_020", "threshold_025",
    "threshold_030", "threshold_050",
    "threshold_080", "threshold_100"
]

AUTO = [f"chr{i}" for i in range(1, 23)]

def chrname(x):
    return "chr" + str(x).removeprefix("chr")

gt = pd.read_csv(P / "pilot_ground_truth_autosomes.csv")
gt["chromosome"] = gt.chromosome.map(chrname)

manifest = pd.read_csv(P / "experiment_manifest.csv")
samples = manifest.loc[
    manifest.condition == "raw", "sample"
].tolist()

truth = gt.set_index(
    ["sample", "chromosome"]
).expected_CN.to_dict()

coords = pd.read_csv(
    P / "ginkgo/raw/SegCopy", sep="\t"
)[["CHR", "START", "END"]]

chrom = coords.CHR.map(chrname).to_numpy()
lengths = (coords.END - coords.START + 1).to_numpy()
auto = np.isin(chrom, AUTO)

adj = (
    (chrom[1:] == chrom[:-1])
    & auto[1:] & auto[:-1]
)

assert len(samples) == 10
assert len(coords) == 5452
assert len(truth) == 220

sns.set_theme(style="whitegrid")

def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=300)
    plt.savefig(FIG / f"{name}.pdf")
    plt.close()

def load_counts(condition, sample):
    path = P / "ginkgo" / condition / f"{sample}.counts"

    with path.open() as f:
        assert f.readline().strip() == sample

    x = np.loadtxt(
        path, skiprows=1, dtype=np.int64
    ).reshape(-1)

    assert len(x) == len(coords)
    assert (x >= 0).all()
    return x

def rho(x, y):
    valid = np.isfinite(x) & np.isfinite(y)

    if valid.sum() < 3:
        return np.nan

    if (
        np.unique(x[valid]).size < 2
        or np.unique(y[valid]).size < 2
    ):
        return np.nan

    return spearmanr(
        x[valid], y[valid]
    ).statistic

counts, norms, copies = {}, {}, {}

for condition in ORDER:
    d = P / "ginkgo" / condition

    n = pd.read_csv(d / "SegNorm", sep="\t")
    c = pd.read_csv(d / "SegCopy", sep="\t")

    assert n[["CHR", "START", "END"]].equals(coords)
    assert c[["CHR", "START", "END"]].equals(coords)

    counts[condition] = np.column_stack([
        load_counts(condition, s)
        for s in samples
    ])

    norms[condition] = n[samples].to_numpy(dtype=float)
    copies[condition] = c[samples].to_numpy(dtype=float)

    assert np.isfinite(norms[condition]).all()
    assert np.isfinite(copies[condition]).all()

raw = counts["raw"]
scored = counts["threshold_100"]
strict = counts["threshold_020"]

assert (strict <= scored).all()
assert (scored <= raw).all()

print("INPUT QC PASSED", flush=True)

# 1. Stage-specific regional retention

def ratio(a, b):
    result = np.full(a.shape, np.nan, dtype=float)
    np.divide(a, b, out=result, where=b > 0)
    return result

preprocessing = ratio(scored, raw)
filtering = ratio(strict, scored)
overall = ratio(strict, raw)

def relative_log_retention(retained, original, min_count=20):
    result = np.full(original.shape, np.nan)

    for j in range(len(samples)):
        for ch in np.unique(chrom):
            mask = chrom == ch

            n = original[mask, j].sum()
            k = retained[mask, j].sum()

            if n == 0 or k == 0:
                continue

            expected = k / n

            # Stabilization centered on the chromosome's
            # expected retention rather than 50%.
            local = (
                retained[mask, j] + expected
            ) / (
                original[mask, j] + 1
            )

            v = np.log2(local / expected)
            v[original[mask, j] < min_count] = np.nan

            result[mask, j] = v

    return result

bias = {
    condition: relative_log_retention(
        counts[condition], raw
    )
    for condition in ORDER[1:]
}

bias["preprocessing"] = relative_log_retention(
    scored, raw
)

bias["score_filtering"] = relative_log_retention(
    strict, scored
)

regional = coords.copy()
regional["bin_length"] = lengths
regional["median_raw_reads"] = np.median(raw, axis=1)

regional["median_preprocessing_retention"] = np.nanmedian(
    preprocessing, axis=1
)
regional["median_score_filtering_retention"] = np.nanmedian(
    filtering, axis=1
)
regional["median_overall_retention"] = np.nanmedian(
    overall, axis=1
)

for condition, values in bias.items():
    regional[f"{condition}_median_log2_bias"] = np.nanmedian(
        values, axis=1
    )
    regional[f"{condition}_n_valid"] = np.isfinite(
        values
    ).sum(axis=1)

regional["strict_underretained_fraction"] = ratio(
    np.sum(bias["threshold_020"] < -1, axis=1),
    np.isfinite(bias["threshold_020"]).sum(axis=1)
)

# 2. Reference sequence composition

regional["GC_fraction"] = np.nan
regional["CpG_per_kb"] = np.nan
regional["reference_valid_fraction"] = np.nan

refdir = Path("/opt/shared/group4/ref")

candidates = list(refdir.rglob("hg19.fa"))

ref = next(
    (
        p for p in candidates
        if Path(str(p) + ".fai").exists()
    ),
    None
)

if ref is None:
    print(
        "Indexed hg19 FASTA unavailable; "
        "GC/CpG annotation skipped.",
        flush=True
    )

else:
    try:
        fasta = pysam.FastaFile(str(ref))
        records = set(fasta.references)

        gc, cpg, valid_fraction = [], [], []

        for row in coords.itertuples(index=False):
            name = chrname(row.CHR)

            if name not in records:
                name = name.removeprefix("chr")

            if name not in records:
                gc.append(np.nan)
                cpg.append(np.nan)
                valid_fraction.append(np.nan)
                continue

            start = max(0, int(row.START) - 1)
            end = min(
                int(row.END),
                fasta.get_reference_length(name)
            )

            if end <= start:
                gc.append(np.nan)
                cpg.append(np.nan)
                valid_fraction.append(np.nan)
                continue

            seq = fasta.fetch(name, start, end).upper()
            valid = sum(seq.count(b) for b in "ACGT")

            gc.append(
                (seq.count("G") + seq.count("C")) / valid
                if valid else np.nan
            )

            cpg.append(
                seq.count("CG") * 1000 / valid
                if valid else np.nan
            )

            valid_fraction.append(
                valid / len(seq) if seq else np.nan
            )

        fasta.close()

        regional["GC_fraction"] = gc
        regional["CpG_per_kb"] = cpg
        regional["reference_valid_fraction"] = valid_fraction

        print("GC/CpG annotation complete", flush=True)

    except Exception as e:
        print(
            f"Reference annotation skipped: {e}",
            flush=True
        )

regional.to_csv(
    OUT / "01_regional_retention.csv", index=False
)

# 3. Sample-level associations

associations = []

for stage in [
    "preprocessing",
    "score_filtering",
    "threshold_020",
    "threshold_080",
    "depth_matched_020"
]:
    for j, s in enumerate(samples):
        for feature in [
            "GC_fraction",
            "CpG_per_kb",
            "bin_length",
            "raw_bin_reads"
        ]:
            if feature == "raw_bin_reads":
                x = np.log1p(raw[:, j])
            else:
                x = regional[feature].to_numpy()

            y = bias[stage][:, j]

            valid = (
                auto & np.isfinite(x)
                & np.isfinite(y)
            )

            if feature in [
                "GC_fraction", "CpG_per_kb"
            ]:
                valid &= (
                    regional.reference_valid_fraction
                    .to_numpy() >= 0.8
                )

            associations.append({
                "stage": stage,
                "sample": s,
                "feature": feature,
                "n_bins": int(valid.sum()),
                "spearman_rho": rho(x[valid], y[valid])
            })

assoc = pd.DataFrame(associations)

assoc.to_csv(
    OUT / "02_sample_feature_associations.csv",
    index=False
)

assoc_summary = assoc.groupby(
    ["stage", "feature"]
).spearman_rho.agg(
    ["count", "median", "min", "max"]
).reset_index()

assoc_summary.to_csv(
    OUT / "03_feature_association_summary.csv",
    index=False
)

print("\n=== REGIONAL ASSOCIATIONS ===")
print(assoc_summary.round(4).to_string(index=False))

# 4. Leave-one-embryo-out prediction

loo, predictions = [], []

for condition in [
    "depth_matched_020",
    "preprocessing",
    "score_filtering",
    "threshold_020",
    "threshold_080"
]:
    values = bias[condition]

    for j, sample in enumerate(samples):
        train = np.delete(values, j, axis=1)
        n_train = np.isfinite(train).sum(axis=1)

        pred = np.nanmedian(train, axis=1)
        obs = values[:, j]

        valid = (
            auto & (n_train >= 5)
            & np.isfinite(pred)
            & np.isfinite(obs)
        )

        predicted_low = valid & (pred < -1)
        observed_low = valid & (obs < -1)

        tp = (predicted_low & observed_low).sum()
        fp = (predicted_low & ~observed_low).sum()
        fn = (~predicted_low & observed_low).sum()

        loo.append({
            "condition": condition,
            "held_out_sample": sample,
            "n_bins": int(valid.sum()),
            "spearman_rho": rho(
                pred[valid], obs[valid]
            ),
            "predicted_vulnerable_bins":
                int(predicted_low.sum()),
            "observed_vulnerable_bins":
                int(observed_low.sum()),
            "precision": tp / (tp + fp)
                if tp + fp else np.nan,
            "recall": tp / (tp + fn)
                if tp + fn else np.nan
        })

        if condition == "threshold_020":
            frame = coords.loc[valid].copy()
            frame["sample"] = sample
            frame["predicted_log2_bias"] = pred[valid]
            frame["observed_log2_bias"] = obs[valid]
            predictions.append(frame)

loo = pd.DataFrame(loo)

loo.to_csv(
    OUT / "04_LOO_bias_prediction.csv", index=False
)

pd.concat(predictions).to_csv(
    OUT / "05_LOO_bin_predictions.csv", index=False
)

print("\n=== LOO PREDICTABILITY ===")
print(loo.groupby("condition")[
    ["spearman_rho", "precision", "recall"]
].median().round(4).to_string())

# 5. Track the signal of known abnormalities

events = gt[gt.expected_CN != 2]
event_rows = []

for row in events.itertuples(index=False):
    sample = row.sample
    ch = row.chromosome
    expected_cn = row.expected_CN

    j = samples.index(sample)
    affected = chrom == ch

    normal = auto & np.array([
        truth.get((sample, c), np.nan) == 2
        for c in chrom
    ])

    for condition in ORDER:
        x = counts[condition][:, j]
        y = norms[condition][:, j]
        c = copies[condition][:, j]

        affected_density = (
            x[affected].sum() / lengths[affected].sum()
        )

        normal_density = (
            x[normal].sum() / lengths[normal].sum()
        )

        count_ratio = (
            affected_density / normal_density
            if normal_density > 0 else np.nan
        )

        norm_ratio = (
            np.median(y[affected])
            / np.median(y[normal])
            if np.median(y[normal]) > 0 else np.nan
        )

        correct_span = (
            lengths[affected & (c == expected_cn)].sum()
            / lengths[affected].sum()
        )

        event_rows.append({
            "sample": sample,
            "chromosome": ch,
            "event": "Gain" if expected_cn > 2 else "Loss",
            "expected_CN": expected_cn,
            "expected_ratio": expected_cn / 2,
            "condition": condition,
            "count_density_ratio": count_ratio,
            "normalized_signal_ratio": norm_ratio,
            "segmented_mean_CN": np.average(
                c[affected], weights=lengths[affected]
            ),
            "correct_CN_span": correct_span,
            "zero_bin_fraction": (x[affected] == 0).mean()
        })

ev = pd.DataFrame(event_rows)

ev.to_csv(
    OUT / "06_gain_loss_signal.csv", index=False
)

print("\n=== GAIN / LOSS SIGNAL ===")
print(ev[[
    "sample", "chromosome", "event",
    "condition", "normalized_signal_ratio",
    "segmented_mean_CN", "correct_CN_span"
]].round(4).to_string(index=False))

# 6. Exploratory cross-validated correction
# Learn from normal chromosomes of OTHER embryos only.

correction_rows = []
correction_events = []

for condition in [
    "threshold_020", "threshold_080"
]:
    values = bias[condition]

    for j, sample in enumerate(samples):

        train_idx = [
            k for k in range(len(samples)) if k != j
        ]

        train = values[:, train_idx].copy()

        for k, idx in enumerate(train_idx):
            s = samples[idx]

            normal_train = np.array([
                truth.get((s, ch), np.nan) == 2
                for ch in chrom
            ])

            train[~normal_train, k] = np.nan

        support = np.isfinite(train).sum(axis=1)
        learned = np.nanmedian(train, axis=1)

        usable = (
            auto & (support >= 5)
            & np.isfinite(learned)
        )

        learned[~usable] = 0

        # Fixed conservative shrinkage.
        # Correction capped at two-fold.
        factor = np.exp2(
            np.clip(0.5 * learned, -1, 1)
        )

        y = norms[condition][:, j].copy()
        corrected = y / factor

        if np.median(y[auto]) > 0:
            y = y / np.median(y[auto])

        if np.median(corrected[auto]) > 0:
            corrected = corrected / np.median(
                corrected[auto]
            )

        expected = np.array([
            truth.get((sample, ch), np.nan) / 2
            for ch in chrom
        ])

        normal = auto & (expected == 1)

        for label, signal in [
            ("original", y),
            ("corrected", corrected)
        ]:
            valid = (
                adj & (signal[1:] > 0)
                & (signal[:-1] > 0)
            )

            log_signal = np.full(len(signal), np.nan)
            log_signal[signal > 0] = np.log2(
                signal[signal > 0]
            )

            mapd = (
                np.median(
                    np.abs(np.diff(log_signal)[valid])
                )
                if valid.any() else np.nan
            )

            correction_rows.append({
                "condition": condition,
                "sample": sample,
                "signal": label,
                "fraction_bins_corrected":
                    usable.sum() / auto.sum(),
                "MAPD": mapd,
                "MAPD_valid_pair_fraction":
                    valid.sum() / adj.sum(),
                "normal_bin_MAE":
                    np.mean(np.abs(signal[normal] - 1)),
                "autosomal_MAE":
                    np.mean(
                        np.abs(signal[auto] - expected[auto])
                    )
            })

            for ch in AUTO:
                mask = chrom == ch
                expected_ratio = truth[(sample, ch)] / 2

                if expected_ratio == 1:
                    continue

                median_signal = np.median(signal[mask])

                correction_events.append({
                    "condition": condition,
                    "sample": sample,
                    "chromosome": ch,
                    "signal": label,
                    "expected_ratio": expected_ratio,
                    "observed_ratio": median_signal,
                    "absolute_error":
                        abs(median_signal - expected_ratio)
                })

cor = pd.DataFrame(correction_rows)

cor.to_csv(
    OUT / "07_exploratory_correction.csv", index=False
)

pd.DataFrame(correction_events).to_csv(
    OUT / "08_correction_aneuploidy_signal.csv", index=False
)

print("\n=== EXPLORATORY CORRECTION ===")
print(cor.groupby(
    ["condition", "signal"]
)[[
    "MAPD", "normal_bin_MAE", "autosomal_MAE"
]].median().round(5).to_string())

# 7. Exploratory paired statistics

rng = np.random.default_rng(42)
signs = np.array(list(product([-1, 1], repeat=10)))
tests = []

def paired_test(name, delta):
    delta = np.asarray(delta, dtype=float)

    if len(delta) != 10 or not np.isfinite(delta).all():
        return

    null = np.abs((signs * delta).mean(axis=1))

    p = (
        null >= abs(delta.mean()) - 1e-12
    ).mean()

    boot = rng.choice(
        delta, size=(10000, 10), replace=True
    ).mean(axis=1)

    lo, hi = np.quantile(boot, [0.025, 0.975])

    tests.append({
        "comparison": name,
        "n": 10,
        "mean_difference": delta.mean(),
        "CI_low": lo,
        "CI_high": hi,
        "p_value": p
    })

w = loo.pivot(
    index="held_out_sample",
    columns="condition",
    values="spearman_rho"
)

paired_test(
    "LOO_rho_strict_vs_random",
    w["threshold_020"] - w["depth_matched_020"]
)

for condition in [
    "threshold_020", "threshold_080"
]:
    g = cor[cor.condition == condition]

    for metric in [
        "MAPD", "normal_bin_MAE", "autosomal_MAE"
    ]:
        w = g.pivot(
            index="sample",
            columns="signal",
            values=metric
        )

        paired_test(
            f"{condition}_{metric}_corrected_minus_original",
            w.corrected - w.original
        )

tests = pd.DataFrame(tests)

if len(tests):
    tests["q_value"] = multipletests(
        tests.p_value, method="fdr_bh"
    )[1]

tests.to_csv(
    OUT / "09_exploratory_statistics.csv", index=False
)

print("\n=== EXPLORATORY STATISTICS ===")
print(tests.round(5).to_string(index=False))

# 8. Figures

plt.figure(figsize=(15, 5))
sns.heatmap(
    bias["threshold_020"][auto].T,
    cmap="vlag", center=0,
    vmin=-3, vmax=3,
    yticklabels=samples,
    xticklabels=False,
    cbar_kws={
        "label": "Within-chromosome log2 retention"
    }
)
plt.xlabel("Autosomal bins")
plt.title("Regional retention bias across embryos")
save("01_regional_bias_heatmap")

plt.figure(figsize=(7, 6))

x = regional.median_preprocessing_retention.to_numpy()
y = regional.median_score_filtering_retention.to_numpy()
valid = auto & np.isfinite(x) & np.isfinite(y)

plt.scatter(x[valid], y[valid], s=5, alpha=0.25)
plt.xlabel("Preprocessing retention")
plt.ylabel("Retention after score filtering")
plt.title("Stage-specific regional read loss")
save("02_stage_specific_loss")

for feature in ["GC_fraction", "CpG_per_kb"]:
    x = regional[feature].to_numpy()
    y = regional.threshold_020_median_log2_bias.to_numpy()

    valid = (
        auto & np.isfinite(x) & np.isfinite(y)
        & (regional.reference_valid_fraction.to_numpy() >= 0.8)
    )

    if valid.sum() > 10:
        plt.figure(figsize=(7, 5))
        plt.hexbin(
            x[valid], y[valid],
            gridsize=40, mincnt=1,
            cmap="viridis"
        )
        plt.colorbar(label="Number of bins")
        plt.xlabel(feature)
        plt.ylabel("Median log2 relative retention")
        plt.title("Sequence composition and regional bias")
        save(f"03_{feature}")

plt.figure(figsize=(10, 5))
sns.boxplot(
    data=loo, x="condition",
    y="spearman_rho"
)
sns.stripplot(
    data=loo, x="condition",
    y="spearman_rho", color="black"
)
plt.xticks(rotation=25, ha="right")
plt.axhline(0, color="gray", linestyle="--")
plt.title("Held-out embryo prediction of regional bias")
save("04_LOO_predictability")

for row in events.itertuples(index=False):
    s = row.sample
    ch = row.chromosome
    j = samples.index(s)

    mask = chrom == ch
    x = coords.loc[mask, "START"].to_numpy() / 1e6

    conditions = [
        "raw",
        "depth_matched_020",
        "threshold_020",
        "threshold_080"
    ]

    fig, axes = plt.subplots(
        4, 1, figsize=(11, 8),
        sharex=True
    )

    for ax, condition in zip(axes, conditions):
        signal = norms[condition][:, j].copy()
        center = np.median(signal[auto])

        if center > 0:
            signal /= center

        ax.scatter(
            x, signal[mask],
            s=8, alpha=0.6
        )

        ax.step(
            x, copies[condition][mask, j] / 2,
            where="post", color="#B45309"
        )

        ax.axhline(
            row.expected_CN / 2,
            color="#047857", linestyle="--"
        )

        ax.set_ylabel(condition)

    axes[-1].set_xlabel(f"{ch} position (Mb)")
    fig.suptitle(
        f"{s}: {ch}, expected CN={row.expected_CN}"
    )

    save(f"05_{s}_{ch}_signal")

for metric in [
    "MAPD", "normal_bin_MAE", "autosomal_MAE"
]:
    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=cor, x="condition",
        y=metric, hue="signal"
    )
    plt.title(f"Exploratory regional correction: {metric}")
    save(f"06_correction_{metric}")

print("\n=== REGIONAL BIAS ANALYSIS COMPLETE ===")

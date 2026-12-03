from pathlib import Path
from itertools import product
import subprocess
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path.home() / "validation"
P = BASE / "results/cnv_pilot"
G = BASE / "ginkgo"
GENOME = G / "genomes/hg19/original"
BIN = "variable_500000_150_bowtie"

OUT = P / "multiseed_controls"
FIG = BASE / "figures/multiseed_controls"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEEDS = [101, 202, 303, 404, 505]
AUTO = [f"chr{i}" for i in range(1, 23)]

def chrname(x):
    return "chr" + str(x).removeprefix("chr")

gt = pd.read_csv(P / "pilot_ground_truth_autosomes.csv")
gt["chromosome"] = gt.chromosome.map(chrname)

manifest = pd.read_csv(P / "experiment_manifest.csv")
samples = manifest.loc[
    manifest.condition == "raw", "sample"
].tolist()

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

truth = gt.set_index(
    ["sample", "chromosome"]
).expected_CN.to_dict()

assert len(samples) == 10
assert len(coords) == 5452
assert len(gt) == 220
assert len(truth) == 220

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

raw = {s: load_counts("raw", s) for s in samples}
strict = {
    s: load_counts("threshold_020", s)
    for s in samples
}

for s in samples:
    assert (strict[s] <= raw[s]).all()
    assert strict[s].sum() > 0

print("INPUT QC PASSED", flush=True)

# Generate two types of matched controls.
# Five seeds for each control type.

runs = [
    (f"random_{seed}", seed, False)
    for seed in SEEDS
] + [
    (f"chromosome_matched_{seed}", seed, True)
    for seed in SEEDS
]

audit = []
all_counts = {}

for name, seed, matched in runs:
    rng = np.random.default_rng(seed)
    counts = {}

    for s in samples:
        x = raw[s]
        target = strict[s]

        if not matched:
            y = rng.multivariate_hypergeometric(
                x, int(target.sum())
            )
        else:
            y = np.zeros_like(x)

            for ch in np.unique(chrom):
                mask = chrom == ch
                n = int(target[mask].sum())

                if n > 0:
                    y[mask] = rng.multivariate_hypergeometric(
                        x[mask], n
                    )

                assert y[mask].sum() == n

        assert y.sum() == target.sum()
        assert (y <= x).all()
        assert (y >= 0).all()

        counts[s] = y

        audit.append({
            "condition": name,
            "seed": seed,
            "sample": s,
            "raw_reads": int(x.sum()),
            "target_reads": int(target.sum()),
            "actual_reads": int(y.sum()),
            "chromosome_matched": matched,
            "zero_bin_fraction": (y[auto] == 0).mean()
        })

    all_counts[name] = counts

pd.DataFrame(audit).to_csv(
    OUT / "01_sampling_audit.csv", index=False
)

print("ALL RANDOM CONTROLS GENERATED", flush=True)

# Run the validated fast Ginkgo pipeline.

for name, seed, matched in runs:
    d = OUT / name
    d.mkdir(exist_ok=True)

    counts = all_counts[name]

    pd.DataFrame(counts).to_csv(
        d / "data", sep="\t", index=False
    )

    (d / "ploidyDummy.txt").touch()
    (d / "refDummy.bed_mapped").touch()

    cmd = [
        "Rscript",
        str(G / "scripts/process_seeded_fast.R"),
        str(GENOME), str(d),
        "status.xml", "data", "0", BIN,
        "ward", "euclidean", "3",
        str(d / "refDummy.bed_mapped"),
        "0", str(d / "ploidyDummy.txt"),
        "1", "0"
    ]

    print(f"Running Ginkgo: {name}", flush=True)

    with (d / "process.log").open("w") as log:
        subprocess.run(
            cmd, cwd=d, stdout=log,
            stderr=subprocess.STDOUT,
            check=True
        )

    for f in ["SegCopy", "SegNorm", "SegStats"]:
        assert (d / f).stat().st_size > 0

    cn = pd.read_csv(d / "SegCopy", sep="\t")
    assert cn[["CHR", "START", "END"]].equals(coords)

    values = cn[samples].to_numpy()
    assert np.isfinite(values).all()
    assert (values >= 0).all()
    assert np.allclose(values, np.round(values))

    print(f"{name}: COMPLETE", flush=True)

# Evaluate chromosome-level and bin-level performance.

calls = []
metrics = []

conditions = {
    "raw": P / "ginkgo/raw",
    "original_depth_matched": P / "ginkgo/depth_matched_020",
    "threshold_020": P / "ginkgo/threshold_020",
    "threshold_080": P / "ginkgo/threshold_080"
}

conditions.update({
    name: OUT / name for name, _, _ in runs
})

for name, d in conditions.items():

    cn = pd.read_csv(d / "SegCopy", sep="\t")
    norm = pd.read_csv(d / "SegNorm", sep="\t")

    assert cn[["CHR", "START", "END"]].equals(coords)
    assert norm[["CHR", "START", "END"]].equals(coords)

    for s in samples:
        c = cn[s].to_numpy()
        y = norm[s].to_numpy(dtype=float)

        if name in all_counts:
            x = all_counts[name][s]
        elif name == "original_depth_matched":
            x = load_counts("depth_matched_020", s)
        else:
            x = load_counts(name, s)

        valid = adj & (y[1:] > 0) & (y[:-1] > 0)
        logy = np.full(len(y), np.nan)
        logy[y > 0] = np.log2(y[y > 0])

        mapd = (
            np.median(np.abs(np.diff(logy)[valid]))
            if valid.any() else np.nan
        )

        expected = np.array([
            truth.get((s, ch), np.nan)
            for ch in chrom
        ])

        metrics.append({
            "condition": name,
            "sample": s,
            "reads": int(x.sum()),
            "zero_bin_fraction": (x[auto] == 0).mean(),
            "coverage_CV": x[auto].std() / x[auto].mean(),
            "MAPD": mapd,
            "MAPD_valid_pair_fraction":
                valid.sum() / adj.sum(),
            "incorrect_CN_span":
                lengths[auto & (c != expected)].sum()
                / lengths[auto].sum()
        })

        for ch in AUTO:
            mask = chrom == ch

            weights = pd.Series(
                lengths[mask]
            ).groupby(c[mask]).sum()

            best = weights.max()
            support = best / weights.sum()

            pred = (
                float(weights.idxmax())
                if support >= 0.8
                and (weights == best).sum() == 1
                else np.nan
            )

            expected_cn = truth[(s, ch)]

            calls.append({
                "condition": name,
                "sample": s,
                "chromosome": ch,
                "expected_CN": expected_cn,
                "predicted_CN": pred,
                "support": support,
                "correct": bool(pred == expected_cn),
                "no_call": bool(np.isnan(pred))
            })

calls = pd.DataFrame(calls)
metrics = pd.DataFrame(metrics)

calls.to_csv(
    OUT / "02_chromosome_calls.csv", index=False
)

summary = []

for name, g in calls.groupby("condition"):
    abnormal = g.expected_CN != 2
    normal = ~abnormal

    tp = int((abnormal & g.correct).sum())
    tn = int((normal & g.correct).sum())

    fp = int((
        normal & g.predicted_CN.notna()
        & (g.predicted_CN != 2)
    ).sum())

    sens = tp / abnormal.sum()
    spec = tn / normal.sum()

    summary.append({
        "condition": name,
        "concordance": g.correct.mean(),
        "sensitivity_exact": sens,
        "specificity_all": spec,
        "balanced_accuracy": (sens + spec) / 2,
        "TP_exact": tp,
        "FP": fp,
        "no_calls": int(g.no_call.sum())
    })

summary = pd.DataFrame(summary)
summary.to_csv(
    OUT / "03_performance_summary.csv", index=False
)

print("\n=== PERFORMANCE ===")
print(summary.round(4).to_string(index=False))

# Average technical replicates within each embryo.
# Do not treat random seeds as independent embryos.

emb = calls.groupby(
    ["condition", "sample"]
).correct.mean().reset_index(name="concordance")

metrics = metrics.merge(
    emb, on=["condition", "sample"],
    validate="one_to_one"
)

metrics.to_csv(
    OUT / "04_all_sample_metrics.csv", index=False
)

random_names = [f"random_{s}" for s in SEEDS]
matched_names = [
    f"chromosome_matched_{s}" for s in SEEDS
]

random = metrics[metrics.condition.isin(random_names)]
matched = metrics[metrics.condition.isin(matched_names)]

avg = random.groupby("sample").mean(numeric_only=True)
chr_avg = matched.groupby("sample").mean(numeric_only=True)

strict_m = metrics[
    metrics.condition == "threshold_020"
].set_index("sample")

raw_m = metrics[
    metrics.condition == "raw"
].set_index("sample")

stability = []

for label, g in [
    ("random", random),
    ("chromosome_matched", matched)
]:
    z = g.groupby("sample").concordance.agg(
        ["mean", "min", "max", "std"]
    ).reset_index()

    z["control"] = label
    stability.append(z)

pd.concat(stability).to_csv(
    OUT / "05_seed_stability.csv", index=False
)

rng = np.random.default_rng(42)
signs = np.array(list(product([-1, 1], repeat=10)))
tests = []

for metric in [
    "concordance",
    "zero_bin_fraction",
    "coverage_CV",
    "MAPD",
    "incorrect_CN_span"
]:
    for label, a, b in [
        ("random_vs_raw", avg, raw_m),
        ("strict_vs_random", strict_m, avg),
        ("strict_vs_chromosome_matched", strict_m, chr_avg),
        ("chromosome_matched_vs_random", chr_avg, avg)
    ]:
        delta = (a[metric] - b[metric]).to_numpy()

        if not np.isfinite(delta).all():
            continue

        null = np.abs((signs * delta).mean(axis=1))
        p = (
            null >= abs(delta.mean()) - 1e-12
        ).mean()

        boot = rng.choice(
            delta, size=(10000, 10), replace=True
        ).mean(axis=1)

        lo, hi = np.quantile(boot, [0.025, 0.975])

        tests.append({
            "metric": metric,
            "comparison": label,
            "n_embryos": 10,
            "mean_difference": delta.mean(),
            "CI_low": lo,
            "CI_high": hi,
            "permutation_p": p
        })

tests = pd.DataFrame(tests)
tests["q_value"] = multipletests(
    tests.permutation_p, method="fdr_bh"
)[1]

tests.to_csv(
    OUT / "06_paired_tests.csv", index=False
)

print("\n=== PAIRED TESTS ===")
print(tests.round(5).to_string(index=False))

# Figures

sns.set_theme(style="whitegrid")

def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=300)
    plt.savefig(FIG / f"{name}.pdf")
    plt.close()

groups = {
    "Raw": raw_m,
    "Random matched": avg,
    "Chromosome matched": chr_avg,
    "Strict filtering": strict_m
}

plot = pd.DataFrame({
    name: g.concordance
    for name, g in groups.items()
})

plot.to_csv(
    OUT / "07_control_comparison.csv"
)

plt.figure(figsize=(10, 5))
for _, r in plot.iterrows():
    plt.plot(
        range(4), r, marker="o",
        alpha=0.5, color="gray"
    )

plt.plot(
    range(4), plot.mean(),
    marker="o", linewidth=3,
    color="#B45309"
)

plt.xticks(range(4), plot.columns)
plt.ylabel("Concordance")
plt.ylim(0, 1.05)
plt.title("Separating depth and regional selection effects")
save("01_matched_controls")

for metric in [
    "concordance",
    "zero_bin_fraction",
    "coverage_CV",
    "MAPD",
    "incorrect_CN_span"
]:
    frame = pd.concat([
        g[[metric]].assign(control=name)
        for name, g in groups.items()
    ]).reset_index()

    plt.figure(figsize=(9, 5))
    sns.boxplot(
        data=frame, x="control", y=metric
    )
    sns.stripplot(
        data=frame, x="control", y=metric,
        color="black", alpha=0.6
    )
    plt.title(metric)
    save(f"02_{metric}")

plt.figure(figsize=(14, 5))
sns.barplot(
    data=summary,
    x="condition", y="concordance"
)
plt.xticks(rotation=40, ha="right")
plt.ylim(0, 1)
plt.title("Concordance across technical replicates")
save("03_seed_performance")

print("\n=== MULTISEED VALIDATION COMPLETE ===")

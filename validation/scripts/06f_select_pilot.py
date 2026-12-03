from pathlib import Path
from itertools import combinations
import json
import numpy as np
import pandas as pd

BASE = Path.home() / "validation"
OUT = BASE / "results/cnv_pilot"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
THRESHOLDS = [0.20, 0.25, 0.30, 0.50, 0.80, 1.00]
CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]

# ==========================================
# 1. LOAD DATA
# ==========================================

meta = pd.read_csv(
    BASE / "results/dataset_metadata_curated.csv"
)

qc = pd.read_csv(
    BASE / "results/read_level/read_id_validation.csv"
)

events = pd.read_csv(
    BASE / "results/chromosome_events_final.csv"
)

ret = pd.read_csv(
    BASE / "results/read_level/all_chromosome_thresholds.csv"
)

assert meta["sample"].is_unique
assert qc["sample"].is_unique

def flag(df, col):
    return df[col].astype(str).str.lower().isin(
        ["true", "1", "1.0"]
    )

def chrom_name(x):
    return str(x).replace("chr", "")

def expected_path(sample, kind):
    if kind == "raw":
        return Path(
            f"/opt/shared/group4/secm_data/"
            f"{sample}/{sample}.rmdup.bam"
        )

    root = (
        Path.home() / "shared_groups/group4/nice_results"
        / sample
    )

    if kind == "scores":
        return root / f"{sample}.rmdup.scores.csv"

    return root / f"{sample}.rmdup.decontam.bam"

print("=== 1. INPUT DATA ===")
print("Metadata:", len(meta))
print("Read ID QC:", len(qc))
print("Biopsy events:", len(events))
print("Retention rows:", len(ret))

# ==========================================
# 2. ELIGIBILITY AND FILE CHECKS
# ==========================================

valid = qc.loc[
    qc["id_validation"].eq("PASS"), "sample"
]

pool = meta[meta["sample"].isin(valid)].copy()

excluded_flags = [
    "needs_manual_review",
    "is_mosaic",
    "has_sex_chromosome_abnormality",
    "extreme_low_depth",
    "manually_curated",
    "has_upd"
]

for col in excluded_flags:
    pool = pool[~flag(pool, col)].copy()

file_audit = []

for sample in pool["sample"]:
    for kind in ["raw", "scores", "filtered"]:
        path = expected_path(sample, kind)

        file_audit.append({
            "sample": sample,
            "kind": kind,
            "path": str(path),
            "available": (
                path.is_file()
                and path.stat().st_size > 0
            )
        })

file_audit = pd.DataFrame(file_audit)

file_audit.to_csv(
    OUT / "input_file_audit.csv", index=False
)

file_ok = file_audit.groupby("sample")[
    "available"
].all()

pool = pool[
    pool["sample"].isin(file_ok[file_ok].index)
].copy()

# ==========================================
# 3. ACTUAL READ COUNTS
# ==========================================

required = {
    "sample", "chromosome", "threshold",
    "raw_reads", "scored_reads", "retained_reads"
}

assert required.issubset(ret.columns), (
    f"Missing columns: {required-set(ret.columns)}"
)

ret["chromosome"] = ret["chromosome"].astype(str)
ret["threshold"] = pd.to_numeric(ret["threshold"])

ret = ret[ret["chromosome"].isin(CHROMS)].copy()

assert not ret.duplicated(
    ["sample", "chromosome", "threshold"]
).any()

ret["is_autosome"] = ret["chromosome"].isin(
    CHROMS[:22]
)

agg = ret.groupby(
    ["sample", "threshold"], as_index=False
).agg(
    raw_reads=("raw_reads", "sum"),
    scored_reads=("scored_reads", "sum"),
    retained_reads=("retained_reads", "sum"),
    n_chromosomes=("chromosome", "nunique")
)

auto = ret[ret["is_autosome"]].groupby(
    ["sample", "threshold"], as_index=False
).agg(
    raw_autosomal_reads=("raw_reads", "sum"),
    retained_autosomal_reads=("retained_reads", "sum")
)

agg = agg.merge(
    auto, on=["sample", "threshold"],
    validate="one_to_one"
)

agg["overall_retention"] = (
    agg["retained_reads"] / agg["raw_reads"]
)

agg["scored_retention"] = (
    agg["retained_reads"]
    / agg["scored_reads"].replace(0, np.nan)
)

agg["preprocessing_retention"] = (
    agg["scored_reads"] / agg["raw_reads"]
)

depth = agg[np.isclose(
    agg["threshold"], 0.20
)][[
    "sample", "raw_reads",
    "raw_autosomal_reads"
]].copy()

depth = depth.rename(columns={
    "raw_reads": "actual_raw_reads"
})

pool = pool.merge(
    depth, on="sample", validate="one_to_one"
)

# Require complete threshold data.

complete = []

for sample in pool["sample"]:
    sub = agg[agg["sample"].eq(sample)]

    ok = all(
        np.isclose(sub["threshold"], t).sum() == 1
        for t in THRESHOLDS
    )

    ok = ok and sub["n_chromosomes"].eq(24).all()

    if ok:
        complete.append(sample)

pool = pool[
    pool["sample"].isin(complete)
].copy()

# ==========================================
# 4. ELIGIBLE CONTROL AND PATHOLOGY COHORTS
# ==========================================

controls = pool[
    pool["TE biopsy"].astype(str).str.strip()
    .eq("46,XY")
].copy()

pathology = pool[
    flag(pool, "has_whole_chromosome")
    & ~flag(pool, "has_segmental")
    & pool["n_events"].eq(1)
].copy()

event_rows = []

for sample in pathology["sample"]:
    ev = events[events["sample"].eq(sample)]

    if len(ev) != 1:
        continue

    e = ev.iloc[0]

    if e["event_type"] != "Whole-chromosome":
        continue

    chrom = chrom_name(e["chromosome"])

    try:
        chrom = str(int(float(chrom)))
    except ValueError:
        continue

    if chrom not in [str(i) for i in range(1, 23)]:
        continue

    if e["direction"] not in ["Gain", "Loss"]:
        continue

    event_rows.append({
        "sample": sample,
        "event_chromosome": "chr" + chrom,
        "event_direction": e["direction"]
    })

event_info = pd.DataFrame(
    event_rows,
    columns=[
        "sample",
        "event_chromosome",
        "event_direction"
    ]
)

pathology = pathology.merge(
    event_info, on="sample",
    validate="one_to_one"
)

print("\n=== 2. ELIGIBLE COHORTS ===")
print("Euploid XY:", len(controls))
print("Simple aneuploid:", len(pathology))
print(pathology["event_direction"].value_counts())

assert len(controls) >= 5
assert len(pathology) >= 5

pool.to_csv(
    OUT / "eligible_samples.csv", index=False
)

pathology.to_csv(
    OUT / "eligible_pathology.csv", index=False
)

# ==========================================
# 5. SAMPLE SELECTION
# ==========================================

# Controls span the actual sequencing-depth range.

controls = controls.sort_values(
    ["actual_raw_reads", "sample"]
).reset_index(drop=True)

idx = np.linspace(
    0, len(controls)-1, 5
).round().astype(int)

a = controls.iloc[idx].copy()

# Pathology: prioritize both gain and loss,
# then XY, chromosome diversity and depth coverage.
# Never use filtered retention for selection.

pathology = pathology.sort_values(
    "sample"
).reset_index(drop=True)

xy_path = pathology[
    pathology["sex"].astype(str).str.upper().eq("XY")
].copy()

both_directions = (
    pathology["event_direction"].nunique() == 2
)

xy_sufficient = (
    len(xy_path) >= 5
    and (
        not both_directions
        or xy_path["event_direction"].nunique() == 2
    )
)

if xy_sufficient:
    candidates = xy_path.reset_index(drop=True)
    sex_strategy = "XY pathology only"
else:
    candidates = pathology.copy()
    sex_strategy = "Both sexes allowed"

log_depth = np.log10(
    candidates["actual_raw_reads"].to_numpy()
)

target_depth = np.quantile(
    log_depth, [0, .25, .5, .75, 1]
)

directions = candidates["event_direction"].to_numpy()
chromosomes = candidates["event_chromosome"].to_numpy()

sex_xy = (
    candidates["sex"].astype(str)
    .str.upper().eq("XY").to_numpy()
)

best_key = None
best_combo = None

for combo in combinations(range(len(candidates)), 5):

    ii = list(combo)

    gains = int(np.sum(directions[ii] == "Gain"))
    losses = 5 - gains

    if both_directions and min(gains, losses) == 0:
        continue

    balance = min(gains, losses)
    xy_count = int(sex_xy[ii].sum())
    diversity = len(set(chromosomes[ii]))

    depth_error = float(np.mean(
        np.abs(
            np.sort(log_depth[ii]) - target_depth
        )
    ))

    key = (
        balance,
        xy_count,
        diversity,
        -depth_error
    )

    if best_key is None or key > best_key:
        best_key = key
        best_combo = ii

assert best_combo is not None, (
    "No valid pathology combination"
)

b = candidates.iloc[best_combo].copy()

a["pilot_group"] = "Euploid_XY"
b["pilot_group"] = "Whole_chromosome_aneuploid"

selected = pd.concat(
    [a, b], ignore_index=True
)

assert len(selected) == 10
assert selected["sample"].is_unique

print("\n=== 3. SELECTED SAMPLES ===")
print("Sex strategy:", sex_strategy)

print(selected[[
    "sample",
    "TE biopsy",
    "sex",
    "actual_raw_reads",
    "pilot_group"
]].to_string(index=False))

print("\nSelected pathology directions:")
print(b["event_direction"].value_counts())

if not both_directions:
    print("WARNING: only one event direction available")

selected.to_csv(
    OUT / "pilot_samples.csv", index=False
)

# ==========================================
# 6. BIOPSY REFERENCE
# ==========================================

truth = []

for _, s in selected.iterrows():

    sample = s["sample"]
    sex = str(s["sex"]).upper()

    assert sex in ["XX", "XY"], (
        f"Unexpected sex: {sample}, {sex}"
    )

    copies = {c: 2 for c in CHROMS[:22]}

    copies["chrX"] = 1 if sex == "XY" else 2
    copies["chrY"] = 1 if sex == "XY" else 0

    ev = events[events["sample"].eq(sample)]

    if s["pilot_group"] == "Euploid_XY":
        assert ev.empty, f"Unexpected event: {sample}"

    else:
        assert len(ev) == 1

        chrom = s["event_chromosome"]
        direction = s["event_direction"]

        copies[chrom] += (
            1 if direction == "Gain" else -1
        )

    for chrom, cn in copies.items():

        autosomal = chrom in CHROMS[:22]

        if autosomal:
            status = (
                "Gain" if cn > 2 else
                "Loss" if cn < 2 else "Normal"
            )
        else:
            status = "Sex_chromosome"

        truth.append({
            "sample": sample,
            "chromosome": chrom,
            "expected_CN": cn,
            "expected_status": status,
            "autosomal": autosomal,
            "sex": sex,
            "pilot_group": s["pilot_group"],
            "biopsy": s["TE biopsy"]
        })

truth = pd.DataFrame(truth)

assert len(truth) == 240
assert truth["autosomal"].sum() == 220

assert truth.loc[
    truth["autosomal"], "expected_CN"
].ne(2).sum() == 5

truth.to_csv(
    OUT / "pilot_ground_truth.csv", index=False
)

truth[truth["autosomal"]].to_csv(
    OUT / "pilot_ground_truth_autosomes.csv",
    index=False
)

print("\n=== 4. EXPECTED ANEUPLOIDIES ===")
print(
    truth[
        truth["autosomal"]
        & truth["expected_CN"].ne(2)
    ].to_string(index=False)
)

# ==========================================
# 7. THRESHOLD RETENTION
# ==========================================

pilot_ret = agg[
    agg["sample"].isin(selected["sample"])
    & agg["threshold"].isin(THRESHOLDS)
].copy()

assert len(pilot_ret) == 60

pilot_ret = pilot_ret.merge(
    selected[[
        "sample", "pilot_group", "TE biopsy"
    ]],
    on="sample", validate="many_to_one"
)

assert (
    pilot_ret["retained_reads"]
    <= pilot_ret["scored_reads"]
).all()

assert (
    pilot_ret["scored_reads"]
    <= pilot_ret["raw_reads"]
).all()

for sample, sub in pilot_ret.groupby("sample"):
    sub = sub.sort_values("threshold")

    assert sub["raw_reads"].nunique() == 1
    assert sub["scored_reads"].nunique() == 1
    assert sub["retained_reads"].is_monotonic_increasing

    at_one = sub[np.isclose(sub["threshold"], 1.0)]

    assert (
        at_one["retained_reads"]
        == at_one["scored_reads"]
    ).all()

pilot_ret.to_csv(
    OUT / "pilot_threshold_retention.csv",
    index=False
)

print("\n=== 5. EXPECTED READ YIELD ===")

print(pilot_ret.groupby("threshold").agg(
    median_reads=("retained_reads", "median"),
    min_reads=("retained_reads", "min"),
    max_reads=("retained_reads", "max"),
    median_retention=("overall_retention", "median")
).to_string())

# ==========================================
# 8. EXPERIMENT MANIFEST
# ==========================================

manifest = []

for _, s in selected.iterrows():

    sample = s["sample"]

    sub = pilot_ret[
        pilot_ret["sample"].eq(sample)
    ]

    r020 = sub[
        np.isclose(sub["threshold"], .20)
    ].iloc[0]

    conditions = [
        ("raw", None, int(r020["raw_reads"])),
        (
            "depth_matched_020",
            None,
            int(r020["retained_reads"])
        )
    ]

    for t in THRESHOLDS:
        row = sub[
            np.isclose(sub["threshold"], t)
        ].iloc[0]

        name = f"threshold_{round(t*100):03d}"

        conditions.append((
            name, t, int(row["retained_reads"])
        ))

    for condition, threshold, n in conditions:

        manifest.append({
            "run_id": f"{sample}__{condition}",
            "sample": sample,
            "pilot_group": s["pilot_group"],
            "biopsy": s["TE biopsy"],
            "condition": condition,
            "threshold": threshold,
            "expected_reads": n,
            "expected_retention": (
                n / r020["raw_reads"]
            ),
            "raw_bam": str(expected_path(sample, "raw")),
            "scores_csv": str(expected_path(sample, "scores")),
            "filtered_bam_020": str(
                expected_path(sample, "filtered")
            ),
            "bed_path": str(
                OUT / "beds" / condition
                / f"{sample}.bed"
            ),
            "genome": "hg19",
            "binning": "variable_500000_150_bowtie",
            "segmentation": 0,
            "random_seed": (
                SEED if condition == "depth_matched_020"
                else None
            ),
            "status": "pending"
        })

manifest = pd.DataFrame(manifest)

assert len(manifest) == 80
assert manifest["run_id"].is_unique
assert manifest.groupby("condition").size().eq(10).all()

manifest["zero_read_warning"] = (
    manifest["expected_reads"].eq(0)
)

manifest.to_csv(
    OUT / "experiment_manifest.csv", index=False
)

print("\n=== 6. EXPERIMENT DESIGN ===")

print(manifest.groupby("condition").agg(
    samples=("sample", "size"),
    median_reads=("expected_reads", "median"),
    min_reads=("expected_reads", "min"),
    median_retention=("expected_retention", "median")
).to_string())

# ==========================================
# 9. REPRODUCIBILITY CONFIG
# ==========================================

config = {
    "n_samples": 10,
    "n_controls": 5,
    "n_pathology": 5,
    "n_profiles": 80,
    "thresholds": THRESHOLDS,
    "random_seed": SEED,
    "genome": "hg19",
    "binning": "variable_500000_150_bowtie",
    "binning_status": "provisional",
    "clustdist": "euclidean",
    "clustlinkage": "ward",
    "segmentation": 0,
    "excluded_bam_flags": 2308,
    "included_chromosomes": CHROMS,
    "sex_strategy": sex_strategy,
    "selection_uses_filtered_retention": False,
    "selection_depth": "actual primary mapped nuclear reads",
    "reference": "TE biopsy",
    "primary_evaluation": "autosomal CNV",
    "secondary_evaluation": "sex chromosomes",
    "depth_matching": "raw matched to threshold 0.20",
    "depth_matching_replicates": 1,
    "threshold_1_meaning": "all scored reads, not raw",
    "pair_handling": "unchanged original BAM records",
    "planned_metrics": [
        "exact_autosomal_karyotype_concordance",
        "chromosome_level_sensitivity",
        "chromosome_level_specificity",
        "precision",
        "F1",
        "false_positives",
        "false_negatives",
        "no_call_rate",
        "CNV_noise",
        "sex_chromosome_concordance"
    ]
}

with open(OUT / "experiment_config.json", "w") as f:
    json.dump(config, f, indent=2)

print("\n=== 7. FINAL CHECK ===")
print("Selected samples:", len(selected))
print("Autosomal reference labels:", 220)
print("Sex chromosome reference labels:", 20)
print("Planned CNV profiles:", len(manifest))
print("Missing selected input files: 0")
print("Zero-read conditions:", manifest["zero_read_warning"].sum())
print("Output directory:", OUT)

print("\n=== PILOT PREPARATION COMPLETE ===")

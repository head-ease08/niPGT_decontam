from pathlib import Path
import re
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, fisher_exact

# ============================================================
# 0. CONFIGURATION
# ============================================================

BASE = Path.home() / "validation"
RAW = Path("/opt/shared/group4/secm_data")
NICE = Path.home() / "shared_groups/group4/nice_results"
BIOPSY = Path("/opt/shared/group4/biopsy.csv")

RESULTS = BASE / "results"
FIGURES = BASE / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="colorblind"
)

def section(name):
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

def savefig(name):
    plt.tight_layout()
    plt.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

# ============================================================
# 1. BIOPSY METADATA AND QUALITY CONTROL
# ============================================================

section("1. BIOPSY METADATA")

df = pd.read_csv(
    BIOPSY,
    encoding="utf-8-sig",
    dtype=str
)

df.columns = df.columns.str.strip()

# Remove fully empty records only.
df = df.replace(r"^\s*$", np.nan, regex=True)

empty_rows = df[df.isna().all(axis=1)]

empty_rows.to_csv(
    RESULTS / "empty_metadata_rows.csv",
    index=False
)

print("Fully empty records removed:", len(empty_rows))

df = df.dropna(how="all").reset_index(drop=True)

df["sample"] = df["sample"].str.strip()

print("Total biopsy records:", len(df))
print("Missing values:")
print(df.isna().sum())

duplicates = df[
    df["sample"].duplicated(keep=False)
]

duplicates.to_csv(
    RESULTS / "duplicate_samples.csv",
    index=False
)

print("Duplicate records:", len(duplicates))
print("Missing sample IDs:", df["sample"].isna().sum())

if len(duplicates) or df["sample"].isna().any():
    raise ValueError(
        "Missing or duplicate sample IDs. Review metadata."
    )

df["mapped_reads"] = pd.to_numeric(
    df["Mapping_Reads"]
    .str.replace(r"\s+", "", regex=True),
    errors="coerce"
)

df["valid_depth"] = df["mapped_reads"].gt(0)

print("Invalid sequencing depths:",
      (~df["valid_depth"]).sum())

df["sample_number"] = pd.to_numeric(
    df["sample"].str.extract(r"PBAT_S(\d+)")[0],
    errors="coerce"
)

df["B_group"] = df["sample"].str.extract(
    r"_B(\d+)$"
)[0]

print("Unrecognized sample IDs:",
      df["B_group"].isna().sum())

# ============================================================
# 2. KARYOTYPE PARSING
# ============================================================

section("2. KARYOTYPE ANNOTATION")

def parse_karyotype(value):

    k = "" if pd.isna(value) else str(value)
    k = re.sub(r"\s+", "", k)
    k = k.replace("：", ":").replace("−", "-")
    k = k.upper()

    sexes = set(re.findall(r"(?<![A-Z])(XX|XY)(?![A-Z])", k))

    sex = (
        next(iter(sexes))
        if len(sexes) == 1
        else "Other/unknown"
    )

    mosaic = "MOSAIC" in k

    euploid = bool(
        re.fullmatch(r"46,(XX|XY)", k)
    )

    pattern = (
        r"([+-])"
        r"(2[0-2]|1[0-9]|[1-9]|X|Y)"
        r"(?!\d)"
        r"([PQ][^,;/+\-]*)?"
    )

    events = []

    for match in re.finditer(pattern, k):

        sign, chromosome, segment = match.groups()

        events.append({
            "chromosome": chromosome,
            "direction": "Gain" if sign == "+" else "Loss",
            "event_type": (
                "Segmental" if segment else "Whole-chromosome"
            ),
            "annotation": match.group(0)
        })

    whole = any(
        e["event_type"] == "Whole-chromosome"
        for e in events
    )

    segmental = any(
        e["event_type"] == "Segmental"
        for e in events
    )

    # Flag potentially unsupported notation.
    residual = re.sub(pattern, "", k)
    residual = re.sub(
        r"MOSAIC|XX|XY|^\d+|[,;/:\s]",
        "",
        residual
    )

    review = (
        not k
        or sex == "Other/unknown"
        or bool(residual)
        or (not euploid and not events)
        or "/" in k
    )

    if not k:
        category = "Unknown"
    elif euploid:
        category = "Euploid"
    elif review:
        category = "Other/review"
    elif mosaic:
        category = "Mosaic"
    elif whole and segmental:
        category = "Mixed"
    elif segmental:
        category = "Segmental"
    elif whole:
        category = "Whole-chromosome"
    else:
        category = "Other/review"

    chromosomes = sorted({
        e["chromosome"] for e in events
    })

    return {
        "sex": sex,
        "is_euploid": euploid,
        "is_mosaic": mosaic,
        "has_whole_chromosome": whole,
        "has_segmental": segmental,
        "has_gain": any(
            e["direction"] == "Gain" for e in events
        ),
        "has_loss": any(
            e["direction"] == "Loss" for e in events
        ),
        "n_events": len(events),
        "n_affected_chromosomes": len(chromosomes),
        "affected_chromosomes": ";".join(chromosomes),
        "category": category,
        "needs_manual_review": review,
        "events": events
    }

parsed = pd.DataFrame(
    df["TE biopsy"].apply(parse_karyotype).tolist()
)

df = pd.concat(
    [df, parsed.drop(columns="events")],
    axis=1
)

event_rows = []

for i, events in enumerate(parsed["events"]):
    for event in events:
        event_rows.append({
            "sample": df.loc[i, "sample"],
            "is_mosaic": df.loc[i, "is_mosaic"],
            "needs_manual_review":
                df.loc[i, "needs_manual_review"],
            **event
        })

events_df = pd.DataFrame(
    event_rows,
    columns=[
        "sample",
        "is_mosaic",
        "needs_manual_review",
        "chromosome",
        "direction",
        "event_type",
        "annotation"
    ]
)

events_df.to_csv(
    RESULTS / "chromosome_events.csv",
    index=False
)

review_df = df.loc[
    df["needs_manual_review"],
    ["sample", "TE biopsy", "category"]
]

review_df.to_csv(
    RESULTS / "karyotypes_manual_review.csv",
    index=False
)

print("Karyotype categories:")
print(df["category"].value_counts())

print("\nSex distribution:")
print(df["sex"].value_counts())

print("\nIndependent annotations:")
print(df[[
    "is_euploid",
    "is_mosaic",
    "has_whole_chromosome",
    "has_segmental",
    "has_gain",
    "has_loss"
]].sum())

print("\nKaryotypes requiring manual review:")
print(review_df.to_string(index=False))

# ============================================================
# 3. FILE INVENTORY
# ============================================================

section("3. FILE INVENTORY")

def inventory(root, suffix):

    records = []

    for path in sorted(root.glob(f"*/*{suffix}")):

        if path.is_file():
            records.append({
                "sample": path.name.removesuffix(suffix),
                "path": str(path),
                "size_bytes": path.stat().st_size
            })

    return pd.DataFrame(
        records,
        columns=["sample", "path", "size_bytes"]
    )

raw_files = inventory(RAW, ".rmdup.bam")
score_files = inventory(NICE, ".rmdup.scores.csv")
filtered_files = inventory(NICE, ".rmdup.decontam.bam")

biopsy_ids = set(df["sample"])

inventories = []

for name, table in [
    ("raw", raw_files),
    ("scores", score_files),
    ("decontam", filtered_files)
]:

    ids = set(table["sample"])

    print(f"\n{name}:")
    print("Files:", len(table))
    print("Unique sample IDs:", len(ids))
    print("Duplicate IDs:", table["sample"].duplicated().sum())
    print("Without biopsy:", sorted(ids - biopsy_ids))
    print("Missing from biopsy cohort:", len(biopsy_ids - ids))

    table = table.copy()
    table["file_type"] = name
    table["has_biopsy"] = table["sample"].isin(biopsy_ids)

    inventories.append(table)

inventory_df = pd.concat(
    inventories,
    ignore_index=True
)

inventory_df.to_csv(
    RESULTS / "file_inventory.csv",
    index=False
)

# ============================================================
# 4. FILE INTEGRITY
# ============================================================

section("4. FILE INTEGRITY")

def check_bam(path):

    if not path.is_file():
        return False

    if path.stat().st_size == 0:
        return False

    result = subprocess.run(
        ["samtools", "quickcheck", str(path)],
        capture_output=True,
        text=True
    )

    return result.returncode == 0

def check_index(path):

    return any(
        p.is_file() and p.stat().st_size > 0
        for p in [
            Path(str(path) + ".bai"),
            path.with_suffix(".bai"),
            Path(str(path) + ".csi"),
            path.with_suffix(".csi")
        ]
    )

def check_scores(path):

    result = {
        "scores_available": path.is_file(),
        "scores_valid_preview": False,
        "scores_preview_rows": 0,
        "scores_preview_min": np.nan,
        "scores_preview_max": np.nan,
        "scores_preview_duplicate_ids": np.nan,
        "scores_preview_missing_ids": np.nan,
        "scores_preview_leading_zeros": np.nan,
        "scores_error": ""
    }

    if not path.is_file():
        return result

    try:

        preview = pd.read_csv(
            path,
            dtype={"header": str},
            nrows=1000
        )

        required = {"header", "C-score"}

        if not required.issubset(preview.columns):
            raise ValueError("Unexpected CSV columns")

        values = pd.to_numeric(
            preview["C-score"],
            errors="coerce"
        )

        ids = preview["header"]

        result.update({
            "scores_preview_rows": len(preview),
            "scores_preview_min": values.min(),
            "scores_preview_max": values.max(),
            "scores_preview_duplicate_ids":
                int(ids.duplicated().sum()),
            "scores_preview_missing_ids":
                int(ids.isna().sum()),
            "scores_preview_leading_zeros":
                int(ids.str.startswith("0", na=False).sum()),
            "scores_valid_preview": bool(
                len(preview) > 0
                and values.notna().all()
                and values.between(0, 1).all()
                and ids.notna().all()
                and not ids.duplicated().any()
            )
        })

    except Exception as e:
        result["scores_error"] = str(e)

    return result

file_qc = []

for sample in df["sample"]:

    raw = RAW / sample / f"{sample}.rmdup.bam"

    scores = (
        NICE / sample /
        f"{sample}.rmdup.scores.csv"
    )

    filtered = (
        NICE / sample /
        f"{sample}.rmdup.decontam.bam"
    )

    row = {
        "sample": sample,
        "raw_path": str(raw),
        "scores_path": str(scores),
        "decontam_path": str(filtered),

        "raw_available": raw.is_file(),
        "raw_valid": check_bam(raw),
        "raw_index_available": check_index(raw),

        "decontam_available": filtered.is_file(),
        "decontam_valid": check_bam(filtered),
        "decontam_index_available":
            check_index(filtered),

        "raw_size_mb": (
            raw.stat().st_size / 1e6
            if raw.is_file() else np.nan
        ),

        "decontam_size_mb": (
            filtered.stat().st_size / 1e6
            if filtered.is_file() else np.nan
        ),

        "scores_size_mb": (
            scores.stat().st_size / 1e6
            if scores.is_file() else np.nan
        )
    }

    row.update(check_scores(scores))
    file_qc.append(row)

qc = pd.DataFrame(file_qc)

qc["bam_pair_valid"] = (
    qc["raw_valid"]
    & qc["decontam_valid"]
)

qc["complete_pair"] = (
    qc["bam_pair_valid"]
    & qc["scores_valid_preview"]
)

qc["file_size_ratio"] = (
    qc["decontam_size_mb"]
    / qc["raw_size_mb"].replace(0, np.nan)
)

qc.to_csv(
    RESULTS / "file_qc.csv",
    index=False
)

df = df.merge(
    qc,
    on="sample",
    validate="one_to_one"
)

qc_columns = [
    "raw_available",
    "raw_valid",
    "raw_index_available",
    "scores_available",
    "scores_valid_preview",
    "decontam_available",
    "decontam_valid",
    "decontam_index_available",
    "bam_pair_valid",
    "complete_pair"
]

print(df[qc_columns].sum())

issues = df.loc[
    (df["raw_available"] & ~df["raw_valid"])
    | (df["decontam_available"] & ~df["decontam_valid"])
    | (df["scores_available"] & ~df["scores_valid_preview"])
]

issues.to_csv(
    RESULTS / "file_qc_issues.csv",
    index=False
)

print("\nFiles with QC issues:", len(issues))

print("\nScore preview ranges:")
print(df[[
    "scores_preview_min",
    "scores_preview_max"
]].describe())

print("\nFile size ratio (NOT read retention):")
print(df["file_size_ratio"].describe())

# ============================================================
# 5. SEQUENCING DEPTH
# ============================================================

section("5. SEQUENCING DEPTH")

depth = df.loc[
    df["valid_depth"],
    "mapped_reads"
]

print(depth.describe())

q1 = depth.quantile(0.25)
q3 = depth.quantile(0.75)
iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

df["depth_outlier"] = (
    df["valid_depth"]
    & (
        (df["mapped_reads"] < lower)
        | (df["mapped_reads"] > upper)
    )
)

df["depth_millions"] = df["mapped_reads"] / 1e6

print("\nIQR:", iqr)
print("Depth outliers:", df["depth_outlier"].sum())

df.loc[df["depth_outlier"]].to_csv(
    RESULTS / "depth_outliers.csv",
    index=False
)

depth_by_category = df.loc[
    df["valid_depth"]
].groupby("category")["mapped_reads"].agg(
    ["count", "min", "median", "mean", "max", "std"]
)

depth_by_category.to_csv(
    RESULTS / "depth_by_category.csv"
)

print("\nDepth by karyotype category:")
print(depth_by_category)

# ============================================================
# 6. POTENTIAL B-GROUP EFFECTS
# ============================================================

section("6. B-GROUP DISTRIBUTION")

batch_summary = df.groupby("B_group").agg(
    n_samples=("sample", "size"),
    median_reads=("mapped_reads", "median"),
    mean_reads=("mapped_reads", "mean"),
    complete_pairs=("complete_pair", "sum"),
    euploid_fraction=("is_euploid", "mean")
)

batch_summary["processed_fraction"] = (
    batch_summary["complete_pairs"]
    / batch_summary["n_samples"]
)

batch_summary.to_csv(
    RESULTS / "B_group_summary.csv"
)

print(batch_summary)

print(
    "\nNOTE: B-group is extracted from sample IDs. "
    "Its biological or technical meaning is unconfirmed."
)

# ============================================================
# 7. SELECTION BIAS
# ============================================================

section("7. PROCESSED SUBSET REPRESENTATIVENESS")

df["processing_status"] = np.where(
    df["complete_pair"],
    "Complete pair",
    "Not complete"
)

processed = df[df["complete_pair"]]
remaining = df[~df["complete_pair"]]

selection_summary = df.groupby(
    "processing_status"
).agg(
    n_samples=("sample", "size"),
    median_reads=("mapped_reads", "median"),
    euploid_fraction=("is_euploid", "mean"),
    mosaic_fraction=("is_mosaic", "mean"),
    segmental_fraction=("has_segmental", "mean"),
    whole_chr_fraction=("has_whole_chromosome", "mean")
)

selection_summary.to_csv(
    RESULTS / "selection_bias_summary.csv"
)

print(selection_summary)

category_table = pd.crosstab(
    df["category"],
    df["processing_status"]
)

category_table.to_csv(
    RESULTS / "selection_bias_categories.csv"
)

print("\nCategory distribution:")
print(category_table)

print("\nSex distribution:")
print(pd.crosstab(
    df["sex"],
    df["processing_status"]
))

tests = []

a = processed.loc[
    processed["valid_depth"], "mapped_reads"
]

b = remaining.loc[
    remaining["valid_depth"], "mapped_reads"
]

if len(a) and len(b):

    stat, p = mannwhitneyu(
        a, b,
        alternative="two-sided"
    )

    tests.append({
        "variable": "mapped_reads",
        "test": "Mann-Whitney U",
        "statistic": stat,
        "p_value": p,
        "effect_size":
            2 * stat / (len(a) * len(b)) - 1,
        "effect_type": "Rank-biserial correlation"
    })

# Exclude uncertain karyotypes from binary comparisons.
known = df[~df["needs_manual_review"]]

for variable in [
    "is_euploid",
    "is_mosaic",
    "has_segmental",
    "has_whole_chromosome"
]:

    table = pd.crosstab(
        known["complete_pair"],
        known[variable]
    ).reindex(
        index=[False, True],
        columns=[False, True],
        fill_value=0
    )

    if (
        (table.sum(axis=0) > 0).all()
        and (table.sum(axis=1) > 0).all()
    ):

        odds, p = fisher_exact(table.values)

        tests.append({
            "variable": variable,
            "test": "Fisher exact",
            "statistic": odds,
            "p_value": p,
            "effect_size": odds,
            "effect_type": "Odds ratio"
        })

tests_df = pd.DataFrame(tests)

if not tests_df.empty:

    from statsmodels.stats.multitest import multipletests

    tests_df["p_adjusted_BH"] = multipletests(
        tests_df["p_value"],
        method="fdr_bh"
    )[1]

tests_df.to_csv(
    RESULTS / "selection_bias_tests.csv",
    index=False
)

print("\nExploratory statistical tests:")
print(tests_df.to_string(index=False))

# ============================================================
# 8. OPTIONAL PUBLISHED BASELINE
# ============================================================

section("8. PUBLISHED BASELINE")

excel_files = sorted(
    (BASE / "data").glob("*.xlsx")
)

baseline_found = False

def normalize_karyotype(series):

    return (
        series.fillna("")
        .astype(str)
        .str.upper()
        .str.replace(r"\s+", "", regex=True)
        .str.replace("：", ":", regex=False)
        .str.replace("−", "-", regex=False)
    )

for excel in excel_files:

    workbook = pd.ExcelFile(excel)

    for sheet in workbook.sheet_names:

        published = pd.read_excel(
            excel,
            sheet_name=sheet,
            dtype=str
        )

        published.columns = (
            published.columns.astype(str).str.strip()
        )

        lookup = {
            c.lower(): c for c in published.columns
        }

        if not {"sample", "te biopsy"}.issubset(lookup):
            continue

        baseline_found = True

        published = published.rename(columns={
            lookup["sample"]: "sample",
            lookup["te biopsy"]: "TE biopsy"
        })

        published["sample"] = (
            published["sample"].str.strip()
        )

        published = published.dropna(subset=["sample"])

        print("Workbook:", excel.name)
        print("Sheet:", sheet)
        print("Published records:", len(published))
        print("Published columns:", published.columns.tolist())

        if published["sample"].duplicated().any():
            print("WARNING: duplicate published sample IDs")
            continue

        matched = df[[
            "sample", "TE biopsy", "complete_pair"
        ]].merge(
            published,
            on="sample",
            how="outer",
            suffixes=("_local", "_published"),
            indicator=True
        )

        both = matched["_merge"].eq("both")

        matched["biopsy_annotation_match"] = (
            both
            & (
                normalize_karyotype(matched["TE biopsy_local"])
                == normalize_karyotype(
                    matched["TE biopsy_published"]
                )
            )
        )

        print("Sample matching:")
        print(matched["_merge"].value_counts())

        print("Matching biopsy annotations:",
              matched["biopsy_annotation_match"].sum())

        print("Annotation discrepancies:",
              (both & ~matched["biopsy_annotation_match"]).sum())

        safe_name = re.sub(
            r"[^A-Za-z0-9_-]",
            "_",
            f"{excel.stem}_{sheet}"
        )

        matched.to_csv(
            RESULTS / f"published_{safe_name}.csv",
            index=False
        )

if not baseline_found:
    print(
        "Published baseline not available or not recognized. "
        "Place the supplementary XLSX in validation/data."
    )

# ============================================================
# 9. SAVE MASTER TABLE
# ============================================================

section("9. MASTER DATASET")

df.to_csv(
    RESULTS / "dataset_metadata.csv",
    index=False
)

df[df["complete_pair"]].to_csv(
    RESULTS / "complete_samples.csv",
    index=False
)

df[
    df["complete_pair"]
    & df["sex"].eq("XY")
    & ~df["needs_manual_review"]
].to_csv(
    RESULTS / "XY_validation_candidates.csv",
    index=False
)

print("Total samples:", len(df))
print("Valid BAM pairs:", df["bam_pair_valid"].sum())
print("Complete samples:", df["complete_pair"].sum())

print("XY complete candidates:",
      (
          df["complete_pair"]
          & df["sex"].eq("XY")
          & ~df["needs_manual_review"]
      ).sum())

# ============================================================
# 10. VISUALIZATION
# ============================================================

section("10. GENERATING FIGURES")

valid = df[df["valid_depth"]].copy()

# Figure 1: Sequencing depth

plt.figure(figsize=(8, 5))

sns.histplot(
    data=valid,
    x="depth_millions",
    bins=25,
    kde=True
)

plt.axvline(
    valid["depth_millions"].median(),
    linestyle="--",
    color="black",
    label="Median"
)

plt.xlabel("Mapped reads (millions)")
plt.ylabel("Number of samples")
plt.title("Sequencing depth distribution")
plt.legend()

savefig("01_sequencing_depth.png")

# Figure 2: Karyotype categories

plt.figure(figsize=(8, 5))

counts = df["category"].value_counts()

ax = counts.sort_values().plot.barh(
    color="#4878A8"
)

ax.bar_label(ax.containers[0], padding=3)

plt.xlabel("Number of samples")
plt.ylabel("")
plt.title("TE biopsy karyotype categories")

savefig("02_karyotype_distribution.png")

# Figure 3: Chromosomal abnormalities

chromosomes = [
    str(i) for i in range(1, 23)
] + ["X", "Y"]

confirmed_events = events_df[
    ~events_df["needs_manual_review"]
]

event_counts = (
    confirmed_events
    .drop_duplicates([
        "sample", "chromosome", "direction"
    ])
    .groupby(["chromosome", "direction"])
    .size()
    .unstack(fill_value=0)
    .reindex(
        index=chromosomes,
        columns=["Gain", "Loss"],
        fill_value=0
    )
)

event_counts.to_csv(
    RESULTS / "chromosome_abnormality_counts.csv"
)

plt.figure(figsize=(12, 5))

event_counts.plot.bar(
    ax=plt.gca(),
    color=["#D65F5F", "#4878A8"]
)

plt.xlabel("Chromosome")
plt.ylabel("Number of affected samples")
plt.title("Chromosomal gains and losses")
plt.xticks(rotation=0)

savefig("03_chromosome_abnormalities.png")

# Figure 4: Depth by karyotype

plt.figure(figsize=(10, 5))

sns.boxplot(
    data=valid,
    x="category",
    y="depth_millions",
    showfliers=False
)

sns.stripplot(
    data=valid,
    x="category",
    y="depth_millions",
    color="black",
    alpha=0.4,
    size=3
)

plt.xticks(rotation=25, ha="right")
plt.xlabel("")
plt.ylabel("Mapped reads (millions)")
plt.title("Sequencing depth by karyotype")

savefig("04_depth_by_karyotype.png")

# Figure 5: Processed subset comparison

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

sns.boxplot(
    data=valid,
    x="processing_status",
    y="depth_millions",
    ax=axes[0]
)

axes[0].set_xlabel("")
axes[0].set_ylabel("Mapped reads (millions)")
axes[0].set_title("Sequencing depth")

proportions = pd.crosstab(
    df["processing_status"],
    df["category"],
    normalize="index"
) * 100

proportions.plot.bar(
    stacked=True,
    ax=axes[1],
    colormap="tab20"
)

axes[1].set_ylabel("Samples (%)")
axes[1].set_xlabel("")
axes[1].set_title("Karyotype composition")
axes[1].tick_params(axis="x", rotation=0)

axes[1].legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8
)

fig.suptitle("Processed subset representativeness")

savefig("05_selection_bias.png")

# Figure 6: Potential B-group effects

batch_order = sorted(
    valid["B_group"].dropna().unique(),
    key=int
)

plt.figure(figsize=(12, 5))

sns.boxplot(
    data=valid,
    x="B_group",
    y="depth_millions",
    order=batch_order,
    showfliers=False
)

sns.stripplot(
    data=valid,
    x="B_group",
    y="depth_millions",
    order=batch_order,
    color="black",
    alpha=0.4,
    size=3
)

plt.xlabel("B-group (meaning unconfirmed)")
plt.ylabel("Mapped reads (millions)")
plt.title("Sequencing depth across B-groups")

savefig("06_depth_by_B_group.png")

section("DONE")

print("Results:", RESULTS)
print("Figures:", FIGURES)

print(
    "\nLIMITATIONS:\n"
    "- Karyotype parsing is preliminary.\n"
    "- BAM quickcheck is not exhaustive validation.\n"
    "- Index presence does not establish index validity.\n"
    "- Only the first 1000 score rows were inspected.\n"
    "- Score previews do not establish read-level matching.\n"
    "- Mapped reads are not necessarily deduplicated counts.\n"
    "- File size ratio is not read retention.\n"
    "- Selection bias tests are exploratory.\n"
    "- B-group meaning remains unconfirmed.\n"
    "- XY candidates require chromosome-specific QC.\n"
    "- Published annotation matching is textual, not clinical."
)

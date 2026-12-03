from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import fisher_exact, mannwhitneyu
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests

BASE = Path.home() / "validation"
OUT = BASE / "results"
FIG = BASE / "figures"
DATA = BASE / "data"

sns.set_theme(style="whitegrid", palette="colorblind")

def section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=300, bbox_inches="tight")
    plt.close()

df = pd.read_csv(
    OUT / "dataset_metadata.csv",
    dtype={"sample": str, "B_group": str}
)

assert df["sample"].is_unique

# ============================================================
# 1. IMPROVED KARYOTYPE PARSING
# ============================================================

section("1. KARYOTYPE REANNOTATION")

chr_pattern = r"(?:2[0-2]|1[0-9]|[1-9]|X|Y)"

event_pattern = re.compile(
    rf"([+-])({chr_pattern})(?!\d)"
    r"([PQ][^,;/+()]*)?"
    r"(\(MOSAIC\))?"
)

def normalize(value):
    return re.sub(
        r"\s+", "", str(value).upper()
    ).replace("：", ":").replace("−", "-")

def parse(value):

    k = normalize(value)

    sex_match = re.search(
        r"(?<![A-Z])(XXX|XXY|XYY|XXXX|XX|XY|X)(?![A-Z])",
        k
    )

    sex = sex_match.group(1) if sex_match else "Unknown"

    mosaic = "MOSAIC" in k
    upd = "UPD" in k

    euploid = bool(
        re.fullmatch(r"46,(XX|XY)", k)
    )

    sex_abnormal = sex not in ["XX", "XY", "Unknown"]

    events = []

    for m in event_pattern.finditer(k):

        sign, chromosome, segment, local_mosaic = m.groups()

        events.append({
            "chromosome": chromosome,
            "direction": "Gain" if sign == "+" else "Loss",
            "event_type": (
                "Segmental" if segment else "Whole-chromosome"
            ),
            "segment": segment or "",
            "event_mosaic": bool(local_mosaic),
            "annotation": m.group(0)
        })

    whole = any(
        e["event_type"] == "Whole-chromosome"
        for e in events
    )

    segmental = any(
        e["event_type"] == "Segmental"
        for e in events
    )

    # Check unparsed notation conservatively.
    residual = event_pattern.sub("", k)

    residual = re.sub(
        r"UPD(?:2[0-2]|1[0-9]|[1-9]|X|Y)[PQ]?",
        "",
        residual
    )

    residual = re.sub(
        r"MOSAIC|\(\)|XXX|XXY|XYY|XXXX|XX|XY|"
        r"^\d+|[,;:\s]",
        "",
        residual
    )

    review = (
        bool(residual)
        or sex == "Unknown"
        or "/" in k
        or (
            not euploid
            and not events
            and not sex_abnormal
            and not upd
        )
    )

    # Flag structurally ambiguous segment notation.
    for event in events:
        if event["event_type"] == "Segmental":
            if not re.fullmatch(
                r"[PQ](?:\d+(?:\.\d+)?|TER)?"
                r"(?:-[PQ](?:\d+(?:\.\d+)?|TER))?",
                event["segment"]
            ):
                review = True

    if euploid:
        category = "Euploid"
    elif review:
        category = "Other/review"
    elif upd:
        category = "UPD/complex"
    elif mosaic:
        category = "Mosaic"
    elif sex_abnormal:
        category = "Sex-chromosome abnormality"
    elif whole and segmental:
        category = "Mixed"
    elif segmental:
        category = "Segmental"
    elif whole:
        category = "Whole-chromosome"
    else:
        category = "Other/review"

    return {
        "sex": sex,
        "is_euploid": euploid,
        "is_mosaic": mosaic,
        "has_upd": upd,
        "has_sex_chromosome_abnormality": sex_abnormal,
        "has_whole_chromosome": whole,
        "has_segmental": segmental,
        "has_gain": any(
            e["direction"] == "Gain" for e in events
        ),
        "has_loss": any(
            e["direction"] == "Loss" for e in events
        ),
        "n_events": len(events),
        "n_affected_chromosomes": len({
            e["chromosome"] for e in events
        }),
        "affected_chromosomes": ";".join(sorted({
            e["chromosome"] for e in events
        })),
        "category": category,
        "needs_manual_review": review,
        "events": events
    }

old_categories = df[["sample", "category"]].copy()

parsed = pd.DataFrame(
    df["TE biopsy"].apply(parse).tolist()
)

events = []

for i, records in enumerate(parsed["events"]):
    for record in records:
        events.append({
            "sample": df.loc[i, "sample"],
            "is_mosaic": parsed.loc[i, "is_mosaic"],
            "needs_manual_review":
                parsed.loc[i, "needs_manual_review"],
            **record
        })

events_df = pd.DataFrame(events)

events_df.to_csv(
    OUT / "chromosome_events_final.csv",
    index=False
)

for column in parsed.columns:
    if column != "events":
        df[column] = parsed[column]

changes = old_categories.merge(
    df[["sample", "category", "TE biopsy"]],
    on="sample",
    suffixes=("_old", "_new")
)

changes = changes[
    changes["category_old"] != changes["category_new"]
]

changes.to_csv(
    OUT / "karyotype_annotation_changes.csv",
    index=False
)

print("Updated categories:")
print(df["category"].value_counts())

print("\nIndependent annotations:")
print(df[[
    "is_euploid",
    "is_mosaic",
    "has_upd",
    "has_sex_chromosome_abnormality",
    "has_whole_chromosome",
    "has_segmental"
]].sum())

review = df.loc[
    df["needs_manual_review"],
    ["sample", "TE biopsy", "category"]
]

review.to_csv(
    OUT / "karyotypes_manual_review_final.csv",
    index=False
)

print("\nChanged categories:", len(changes))
print("Remaining manual review:", len(review))
print(review.to_string(index=False))

# ============================================================
# 2. MISSING BAM AND EXTREME DEPTH
# ============================================================

section("2. MISSING BAM AND DEPTH QC")

missing = df.loc[
    ~df["raw_available"],
    ["sample", "TE biopsy", "mapped_reads", "raw_path"]
]

print("Samples without raw BAM:")
print(missing.to_string(index=False))

missing.to_csv(
    OUT / "missing_raw_samples.csv",
    index=False
)

print("\nFive lowest-depth samples:")

print(
    df.nsmallest(5, "mapped_reads")[
        ["sample", "mapped_reads", "raw_available", "TE biopsy"]
    ].to_string(index=False)
)

# ============================================================
# 3. B-GROUP AND SELECTION BIAS
# ============================================================

section("3. SELECTION BIAS BY B-GROUP")

# Restrict selection analysis to samples with valid raw BAM.
eligible = df[df["raw_valid"]].copy()

eligible["processed"] = eligible["complete_pair"]

eligible["depth_millions"] = (
    eligible["mapped_reads"] / 1e6
)

eligible["processing_status"] = np.where(
    eligible["processed"],
    "Complete pair",
    "Not complete"
)

batch = eligible.groupby("B_group").agg(
    n_samples=("sample", "size"),
    n_processed=("processed", "sum"),
    euploid_fraction=("is_euploid", "mean"),
    mosaic_fraction=("is_mosaic", "mean"),
    segmental_fraction=("has_segmental", "mean"),
    median_reads=("mapped_reads", "median")
)

batch["processed_fraction"] = (
    batch["n_processed"] / batch["n_samples"]
)

batch = batch.loc[
    sorted(batch.index, key=int)
]

batch.to_csv(
    OUT / "B_group_summary_final.csv"
)

print(batch.to_string())

# Within-group comparison.

within_rows = []

for group, g in eligible.groupby("B_group"):

    for processed, sub in g.groupby("processed"):

        within_rows.append({
            "B_group": group,
            "processed": processed,
            "n_samples": len(sub),
            "n_euploid": sub["is_euploid"].sum(),
            "euploid_fraction": sub["is_euploid"].mean(),
            "median_reads": sub["mapped_reads"].median()
        })

within = pd.DataFrame(within_rows)

within.to_csv(
    OUT / "within_B_group_selection.csv",
    index=False
)

print("\nWithin-group composition:")
print(within.to_string(index=False))

# ============================================================
# 4. UNADJUSTED AND STRATIFIED STATISTICS
# ============================================================

section("4. STATISTICAL ANALYSIS OF SELECTION")

known = eligible[
    ~eligible["needs_manual_review"]
].copy()

tests = []

for variable in [
    "is_euploid",
    "is_mosaic",
    "has_segmental",
    "has_whole_chromosome"
]:

    table = pd.crosstab(
        known["processed"],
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
            "odds_ratio": odds,
            "p_value": p,
            "n_samples": len(known)
        })

tests_df = pd.DataFrame(tests)

if not tests_df.empty:

    tests_df["p_adjusted_BH"] = multipletests(
        tests_df["p_value"],
        method="fdr_bh"
    )[1]

tests_df.to_csv(
    OUT / "selection_tests_final.csv",
    index=False
)

print("Unadjusted for B-group:")
print(tests_df.to_string(index=False))

# Cochran-Mantel-Haenszel analysis.
# Only groups with both processing statuses and outcomes
# can contribute information.

tables = []
included_groups = []

for group, g in known.groupby("B_group"):

    table = pd.crosstab(
        g["processed"],
        g["is_euploid"]
    ).reindex(
        index=[False, True],
        columns=[False, True],
        fill_value=0
    )

    if (
        (table.sum(axis=0) > 0).all()
        and (table.sum(axis=1) > 0).all()
    ):

        tables.append(table.values)
        included_groups.append(group)

print("\nInformative B-groups:", included_groups)

cmh_result = {
    "n_informative_groups": len(tables),
    "groups": ";".join(included_groups),
    "n_samples": sum(t.sum() for t in tables)
}

if len(tables) >= 2:

    model = StratifiedTable(
        np.stack(tables, axis=2)
    )

    ci_low, ci_high = model.oddsratio_pooled_confint()

    cmh_result.update({
        "common_odds_ratio": model.oddsratio_pooled,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": model.test_null_odds().pvalue
    })

    print("\nB-group-stratified association:")
    print(cmh_result)

else:

    print(
        "Insufficient informative groups for "
        "a meaningful stratified analysis."
    )

pd.DataFrame([cmh_result]).to_csv(
    OUT / "selection_bias_CMH.csv",
    index=False
)

print(
    "\nNOTE: B-group adjustment is exploratory. "
    "B-group meaning is unconfirmed and groups without "
    "overlap cannot identify within-group associations."
)

# Depth comparison.

a = eligible.loc[
    eligible["processed"], "mapped_reads"
].dropna()

b = eligible.loc[
    ~eligible["processed"], "mapped_reads"
].dropna()

if len(a) and len(b):

    stat, p = mannwhitneyu(
        a, b, alternative="two-sided"
    )

    print("\nDepth comparison:")
    print("Processed median:", a.median())
    print("Unprocessed median:", b.median())
    print("Mann-Whitney p:", p)

# ============================================================
# 5. PUBLISHED BASELINE
# ============================================================

section("5. PUBLISHED BASELINE")

baseline_found = False

for excel in sorted(DATA.glob("*.xlsx")):

    workbook = pd.ExcelFile(excel)

    for sheet in workbook.sheet_names:

        pub = pd.read_excel(
            excel,
            sheet_name=sheet,
            dtype=str
        )

        pub.columns = pub.columns.astype(str).str.strip()

        lookup = {
            c.lower(): c for c in pub.columns
        }

        if not {"sample", "te biopsy"}.issubset(lookup):
            continue

        pub = pub.rename(columns={
            lookup["sample"]: "sample",
            lookup["te biopsy"]: "TE biopsy"
        })

        pub["sample"] = pub["sample"].str.strip()

        pub = pub[
            pub["sample"].str.fullmatch(
                r"PBAT_S\d+_B\d+",
                na=False
            )
        ].copy()

        if pub["sample"].duplicated().any():
            print("Duplicate published IDs:", excel.name, sheet)
            continue

        baseline_found = True

        merged = df[[
            "sample",
            "TE biopsy",
            "raw_valid",
            "complete_pair"
        ]].merge(
            pub,
            on="sample",
            how="outer",
            suffixes=("_local", "_published"),
            indicator=True
        )

        matched = merged["_merge"].eq("both")

        merged["annotation_match"] = (
            matched
            & (
                merged["TE biopsy_local"].map(normalize)
                == merged["TE biopsy_published"].map(normalize)
            )
        )

        print("\nWorkbook:", excel.name)
        print("Sheet:", sheet)
        print("Published sample count:", len(pub))
        print("Columns:", pub.columns.tolist())
        print(merged["_merge"].value_counts())

        print(
            "Biopsy annotation discrepancies:",
            (matched & ~merged["annotation_match"]).sum()
        )

        # Use the published consistency labels directly.
        # Do not infer clinical agreement from string equality.

        summary = []

        for column in pub.columns:

            if "consistency" not in column.lower():
                continue

            for cohort, subset in [
                ("Published cohort", merged[matched]),
                (
                    "Raw BAM cohort",
                    merged[matched & merged["raw_valid"].eq(True)]
                ),
                (
                    "Complete score cohort",
                    merged[
                        matched & merged["complete_pair"].eq(True)
                    ]
                )
            ]:

                labels = (
                    subset[column].astype(str)
                    .str.strip().str.lower()
                )

                yes = labels.isin(["yes", "true", "1"])
                no = labels.isin(["no", "false", "0"])

                n = int((yes | no).sum())

                summary.append({
                    "cohort": cohort,
                    "published_metric": column,
                    "n_evaluable": n,
                    "n_consistent": int(yes.sum()),
                    "n_unrecognized": len(labels) - n,
                    "concordance": (
                        yes.sum() / n if n else np.nan
                    )
                })

        baseline_summary = pd.DataFrame(summary)

        print("\nPublished consistency metrics:")
        print(baseline_summary.to_string(index=False))

        safe = re.sub(
            r"[^A-Za-z0-9_-]",
            "_",
            f"{excel.stem}_{sheet}"
        )

        merged.to_csv(
            OUT / f"baseline_matched_{safe}.csv",
            index=False
        )

        baseline_summary.to_csv(
            OUT / f"baseline_summary_{safe}.csv",
            index=False
        )

if not baseline_found:
    print("Published baseline not available or not recognized.")

# ============================================================
# 6. ANALYSIS COHORTS
# ============================================================

section("6. ANALYSIS COHORTS")

df["cohort_raw"] = df["raw_valid"]

df["cohort_retention"] = (
    df["raw_valid"]
    & df["decontam_valid"]
)

df["cohort_threshold"] = (
    df["raw_valid"]
    & df["scores_valid_preview"]
)

df["cohort_Y_candidate"] = (
    df["cohort_retention"]
    & df["sex"].eq("XY")
    & ~df["needs_manual_review"]
    & ~df["has_sex_chromosome_abnormality"]
)

df["cohort_CNV_candidate"] = (
    df["cohort_retention"]
    & ~df["needs_manual_review"]
)

df["cohort_CNV_simple"] = (
    df["cohort_CNV_candidate"]
    & ~df["is_mosaic"]
    & ~df["has_segmental"]
    & ~df["has_upd"]
    & ~df["has_sex_chromosome_abnormality"]
    & (
        df["is_euploid"]
        | df["has_whole_chromosome"]
    )
)

# Downsampling eligibility is preliminary.
# Actual deduplicated read counts will be measured in stage 02.

df["cohort_downsampling_candidate"] = (
    df["cohort_retention"]
    & df["valid_depth"]
)

cohort_columns = [
    c for c in df.columns
    if c.startswith("cohort_")
]

cohort_summary = []

for column in cohort_columns:

    subset = df[df[column]]

    subset.to_csv(
        OUT / f"{column}.csv",
        index=False
    )

    cohort_summary.append({
        "cohort": column,
        "n_samples": len(subset),
        "n_euploid": subset["is_euploid"].sum(),
        "n_XY": subset["sex"].eq("XY").sum(),
        "n_mosaic": subset["is_mosaic"].sum(),
        "median_mapped_reads": subset["mapped_reads"].median()
    })

cohorts = pd.DataFrame(cohort_summary)

cohorts.to_csv(
    OUT / "cohort_summary.csv",
    index=False
)

print(cohorts.to_string(index=False))

df.to_csv(
    OUT / "dataset_metadata_final.csv",
    index=False
)

# ============================================================
# 7. UPDATED FIGURES
# ============================================================

section("7. UPDATED VISUALIZATIONS")

# Figure 7: Revised karyotype categories.

plt.figure(figsize=(9, 5))

ax = df["category"].value_counts().sort_values().plot.barh()

ax.bar_label(ax.containers[0], padding=3)

plt.xlabel("Number of samples")
plt.title("Revised TE biopsy annotations")

savefig("07_revised_karyotypes.png")

# Figure 8: Processing availability and cohort composition.

plt.figure(figsize=(10, 5))

batch[[
    "processed_fraction",
    "euploid_fraction"
]].mul(100).plot.bar(ax=plt.gca())

plt.xlabel("B-group")
plt.ylabel("Samples (%)")
plt.title("Processing availability and euploid fraction")
plt.xticks(rotation=0)

savefig("08_B_group_selection_bias.png")

# Figure 9: Within-group composition.

plt.figure(figsize=(11, 5))

within["processing_status"] = np.where(
    within["processed"],
    "Complete pair",
    "Not complete"
)

within["euploid_percent"] = (
    within["euploid_fraction"] * 100
)

sns.barplot(
    data=within,
    x="B_group",
    y="euploid_percent",
    hue="processing_status",
    order=sorted(within["B_group"].unique(), key=int),
    errorbar=None
)

plt.ylabel("Euploid samples (%)")
plt.xlabel("B-group")
plt.title("Within-group euploid composition")

savefig("09_within_B_group_composition.png")

# Figure 10: Depth by revised category.

plt.figure(figsize=(12, 5))

sns.boxplot(
    data=eligible,
    x="category",
    y="depth_millions",
    showfliers=False
)

sns.stripplot(
    data=eligible,
    x="category",
    y="depth_millions",
    color="black",
    size=3,
    alpha=0.4
)

plt.xticks(rotation=30, ha="right")
plt.xlabel("")
plt.ylabel("Mapped reads (millions)")
plt.title("Depth by revised karyotype category")

savefig("10_revised_depth_by_category.png")

# Figure 11: Revised chromosome abnormalities.

confirmed = events_df[
    ~events_df["needs_manual_review"]
]

chromosomes = [
    str(i) for i in range(1, 23)
] + ["X", "Y"]

counts = (
    confirmed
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

counts.to_csv(
    OUT / "chromosome_abnormality_counts_final.csv"
)

plt.figure(figsize=(12, 5))

counts.plot.bar(ax=plt.gca())

plt.xlabel("Chromosome")
plt.ylabel("Affected samples")
plt.title("Parsed chromosomal gains and losses")
plt.xticks(rotation=0)

savefig("11_revised_chromosome_events.png")

# Figure 12: Analysis cohort availability.

plt.figure(figsize=(10, 5))

ax = cohorts.set_index("cohort")[
    "n_samples"
].sort_values().plot.barh()

ax.bar_label(ax.containers[0], padding=3)

plt.xlabel("Number of samples")
plt.title("Analysis-specific cohort availability")

savefig("12_analysis_cohorts.png")

section("FINALIZATION COMPLETE")

print("Remaining manual reviews:", len(review))
print("Published baseline loaded:", baseline_found)
print("Informative B-groups:", included_groups)

print(
    "\nLIMITATIONS:\n"
    "- Complex karyotypes still require manual verification.\n"
    "- UPD is not necessarily a copy-number alteration.\n"
    "- Sex chromosome abnormalities are annotated separately.\n"
    "- Selection bias is not automatically corrected.\n"
    "- B-group meaning remains unconfirmed.\n"
    "- Stratified estimates apply only to informative groups.\n"
    "- Published concordance criteria require source verification.\n"
    "- Cohorts are preliminary until read-level QC.\n"
    "- No full BAM scans were performed.\n"
)


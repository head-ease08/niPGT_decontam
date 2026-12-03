from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path.home() / "validation"
OUT = BASE / "results"
FIG = BASE / "figures"

df = pd.read_csv(
    OUT / "dataset_metadata_final.csv",
    dtype={"sample": str, "B_group": str}
)

assert df["sample"].is_unique

# Preserve automatic annotations.
df["category_automatic"] = df["category"]
df["review_automatic"] = df["needs_manual_review"]

df["manually_curated"] = False
df["manual_curation_reason"] = ""
df["segment_boundary_ambiguous"] = False

corrections = {
    "PBAT_S20_B5": (
        "Mosaic", False,
        "Mosaic prefix parsing issue"
    ),
    "PBAT_S23_B5": (
        "Mosaic", False,
        "Mosaic prefix parsing issue"
    ),
    "PBAT_S26_B5": (
        "Mosaic", False,
        "Mosaic prefix parsing issue"
    ),
    "PBAT_S196_B14": (
        "Mosaic", True,
        "Nonstandard segment boundary notation"
    ),
    "PBAT_S212_B16": (
        "Segmental", True,
        "Nonstandard segment boundary notation"
    ),
    "PBAT_S214_B16": (
        "Mosaic", True,
        "Mosaic segmental gain and whole-chromosome gain"
    )
}

for sample, (category, ambiguous, reason) in corrections.items():

    mask = df["sample"].eq(sample)

    assert mask.sum() == 1, sample

    df.loc[mask, "category"] = category
    df.loc[mask, "manually_curated"] = True
    df.loc[mask, "manual_curation_reason"] = reason
    df.loc[mask, "segment_boundary_ambiguous"] = ambiguous

    # Category resolved; exact boundaries may remain uncertain.
    df.loc[mask, "needs_manual_review"] = ambiguous

# Recalculate analysis eligibility.
df["cohort_Y_candidate"] = (
    df["cohort_retention"]
    & df["sex"].eq("XY")
    & ~df["has_sex_chromosome_abnormality"]
    & ~df["needs_manual_review"]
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

# Separate flag for the extreme low-depth sample.
df["extreme_low_depth"] = df["sample"].eq(
    "PBAT_S80_B9"
)

audit_columns = [
    "sample",
    "TE biopsy",
    "category_automatic",
    "category",
    "review_automatic",
    "needs_manual_review",
    "segment_boundary_ambiguous",
    "manual_curation_reason"
]

audit = df.loc[
    df["manually_curated"],
    audit_columns
]

audit.to_csv(
    OUT / "manual_curation_audit.csv",
    index=False
)

df.to_csv(
    OUT / "dataset_metadata_curated.csv",
    index=False
)

# Export updated cohorts separately.
for column in df.columns:
    if column.startswith("cohort_"):
        df[df[column]].to_csv(
            OUT / f"{column}_curated.csv",
            index=False
        )

print("MANUAL CURATION AUDIT")
print(audit.to_string(index=False))

print("\nUPDATED CATEGORIES")
print(df["category"].value_counts())

print("\nManually curated samples:",
      df["manually_curated"].sum())

print("Unresolved segment boundaries:",
      df["segment_boundary_ambiguous"].sum())

print("\nUPDATED COHORTS")
print(df[[
    c for c in df.columns
    if c.startswith("cohort_")
]].sum())

plt.figure(figsize=(9, 5))

ax = df["category"].value_counts().sort_values().plot.barh(
    color="#4878A8"
)

ax.bar_label(ax.containers[0], padding=3)

plt.xlabel("Number of samples")
plt.title("TE biopsy categories after manual curation")
plt.tight_layout()

plt.savefig(
    FIG / "13_curated_karyotypes.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nCURATION COMPLETE")

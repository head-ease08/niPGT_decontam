from pathlib import Path
import pandas as pd
import pysam

ROOT = Path.home() / "validation"
SHARED = Path.home() / "shared_groups/group4/nice_results"
RAW = Path("/opt/shared/group4/secm_data")

meta = pd.read_csv(
    ROOT / "results/dataset_metadata_curated.csv"
)

pilot = pd.read_csv(
    ROOT / "results/cnv_pilot/pilot_samples.csv"
)

pilot_ids = set(pilot["sample"])

qc = pd.read_csv(
    ROOT / "results/read_level/read_id_validation.csv"
)

assert not meta["sample"].duplicated().any()
assert not qc["sample"].duplicated().any()

validated = set(
    qc.loc[qc.id_validation == "PASS", "sample"]
)

rows = []

for r in meta.itertuples():
    s = r.sample

    raw = RAW / s / f"{s}.rmdup.bam"
    scores = SHARED / s / f"{s}.rmdup.scores.csv"
    filtered = SHARED / s / f"{s}.rmdup.decontam.bam"

    raw_ok = raw.is_file()
    score_ok = scores.is_file()
    filtered_ok = filtered.is_file()

    bam_ok = False

    if raw_ok and filtered_ok:
        try:
            pysam.quickcheck(str(raw))
            pysam.quickcheck(str(filtered))
            bam_ok = True
        except Exception:
            pass

    rows.append({
        "sample": s,
        "category": r.category,
        "sex": r.sex,
        "is_euploid": r.is_euploid,
        "is_mosaic": r.is_mosaic,
        "has_whole_chromosome": r.has_whole_chromosome,
        "has_segmental": r.has_segmental,
        "has_sex_chromosome_abnormality":
            r.has_sex_chromosome_abnormality,
        "needs_manual_review": r.needs_manual_review,
        "manually_curated": r.manually_curated,
        "extreme_low_depth": r.extreme_low_depth,
        "has_upd": r.has_upd,
        "n_events": r.n_events,
        "mapped_reads": r.mapped_reads,
        "B_group": r.B_group,
        "raw_path": str(raw),
        "scores_path": str(scores),
        "filtered_path": str(filtered),
        "raw_available": raw_ok,
        "scores_available": score_ok,
        "filtered_available": filtered_ok,
        "bam_quickcheck_pass": bam_ok,
        "previous_id_validation": s in validated,
        "discovery_pilot": s in pilot_ids
    })

d = pd.DataFrame(rows)

d["complete_input"] = (
    d.raw_available
    & d.scores_available
    & d.filtered_available
    & d.bam_quickcheck_pass
)

d["regional_candidate"] = (
    d.complete_input
    & ~d.extreme_low_depth
)

d["cnv_candidate"] = (
    d.regional_candidate
    & ~d.needs_manual_review
    & ~d.is_mosaic
    & ~d.has_segmental
    & ~d.has_sex_chromosome_abnormality
    & ~d.has_upd
    & (
        d.is_euploid
        | (
            d.has_whole_chromosome
            & (d.n_events == 1)
        )
    )
)

out = ROOT / "results/extended_validation"
out.mkdir(parents=True, exist_ok=True)

d.to_csv(out / "01_cohort_inventory.csv", index=False)

print("=== DATA AVAILABILITY ===")

for c in [
    "raw_available",
    "scores_available",
    "filtered_available",
    "bam_quickcheck_pass",
    "complete_input",
    "previous_id_validation",
    "regional_candidate",
    "cnv_candidate",
    "discovery_pilot"
]:
    print(c, int(d[c].sum()))

print("\n=== REGIONAL COHORT ===")
print(
    d.loc[d.regional_candidate, "category"]
    .value_counts().to_string()
)

print("\n=== CNV COHORT ===")
print(
    d.loc[d.cnv_candidate, "category"]
    .value_counts().to_string()
)

print("\n=== DISCOVERY VS VALIDATION ===")

for col in ["regional_candidate", "cnv_candidate"]:
    z = d[d[col]]

    print(col)
    print(pd.crosstab(
        z.discovery_pilot,
        z.is_euploid
    ).to_string())

print("\n=== NEW SAMPLES REQUIRING ID VALIDATION ===")

new = d[
    d.complete_input
    & ~d.previous_id_validation
]

print("N =", len(new))
print(new["sample"].to_string(index=False))

print("\n=== COHORT CHECK COMPLETE ===")

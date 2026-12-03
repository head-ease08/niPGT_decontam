from pathlib import Path
import json
import numpy as np
import pandas as pd
import pysam
import traceback

HOME = Path.home()
BASE = HOME / "validation"
RAW = Path("/opt/shared/group4/secm_data")
NICE = HOME / "shared_groups/group4/nice_results"
OUT = BASE / "results/read_level"
CHECK = OUT / "checkpoints"

CHECK.mkdir(parents=True, exist_ok=True)

THRESHOLDS = np.array([
    .10, .15, .20, .25, .30, .40,
    .50, .60, .70, .80, .90, 1.0
])

CHROMS = [f"chr{i}" for i in range(1, 23)]
CHROMS += ["chrX", "chrY", "chrY_nonPAR", "other"]
CHROMS += ["ALL"]

INDEX = {c: i for i, c in enumerate(CHROMS)}

metadata = pd.read_csv(
    BASE / "results/dataset_metadata_curated.csv"
)

assert "sample" in metadata.columns
assert metadata["sample"].is_unique

def primary(r):
    return not (
        r.is_unmapped or r.is_secondary
        or r.is_supplementary
    )

def signature(r):
    return (
        r.reference_name, r.reference_start,
        r.reference_end, r.flag, r.cigarstring,
        r.query_sequence, r.mapping_quality,
        r.get_tag("XM") if r.has_tag("XM") else None,
        r.get_tag("XG") if r.has_tag("XG") else None
    )

def nonpar_y(r):
    if r.reference_name != "chrY":
        return False

    a, b = r.reference_start, r.reference_end

    if b is None:
        return False

    # hg19 PAR intervals, zero-based
    par = [(10000, 2649520),
           (59034049, 59363566)]

    return not any(
        a < end and b > start
        for start, end in par
    )

def fingerprint(paths):
    return [
        [p.stat().st_size, p.stat().st_mtime_ns]
        for p in paths
    ]

def ratio(a, b):
    return float(a / b) if b else None

def analyze(sample, raw, scores, filtered):

    paths = [raw, scores, filtered]
    before = fingerprint(paths)

    df = pd.read_csv(
        scores,
        dtype={"header": str, "C-score": float}
    )

    assert df["header"].is_unique
    assert df["header"].str.fullmatch(r"\d{8}").all()
    assert df["C-score"].between(0, 1).all()

    ids = df["header"].astype(np.int64).to_numpy()
    values = df["C-score"].to_numpy()

    # Dense lookup: numeric read ID -> C-score
    lookup = np.full(
        int(ids.max()) + 1 if len(ids) else 0,
        np.nan, dtype=np.float64
    )
    lookup[ids] = values

    expected = int((values <= .2).sum())

    raw_counts = np.zeros(len(CHROMS), dtype=np.int64)
    scored_counts = raw_counts.copy()

    # Histogram of first threshold accepting each read
    hist = np.zeros(
        (len(CHROMS), len(THRESHOLDS)),
        dtype=np.int64
    )

    total_records = 0
    matched = 0
    located_scores = 0

    with pysam.AlignmentFile(raw, "rb") as bam, \
         pysam.AlignmentFile(filtered, "rb") as fbam:

        fit = iter(fbam)
        current = next(fit, None)

        for i, r in enumerate(bam):

            total_records += 1
            score = lookup[i] if i < len(lookup) else np.nan
            has_score = np.isfinite(score)

            if has_score:
                located_scores += 1

                if score <= .2:
                    assert current is not None
                    assert current.query_name == f"{i:08d}"
                    assert signature(r) == signature(current)

                    matched += 1
                    current = next(fit, None)

            if not primary(r):
                continue

            chrom = r.reference_name
            if chrom not in INDEX:
                chrom = "other"

            groups = [INDEX[chrom], INDEX["ALL"]]

            if nonpar_y(r):
                groups.append(INDEX["chrY_nonPAR"])

            for j in groups:
                raw_counts[j] += 1

            if not has_score:
                continue

            k = np.searchsorted(
                THRESHOLDS, score, side="left"
            )

            for j in groups:
                scored_counts[j] += 1
                hist[j, k] += 1

        assert current is None

    assert matched == expected
    assert located_scores == len(df)
    assert before == fingerprint(paths), "Files changed during scan"

    retained = np.cumsum(hist, axis=1)
    auto = slice(0, 22)

    rows = []

    for j, chrom in enumerate(CHROMS):
        for k, threshold in enumerate(THRESHOLDS):

            n_raw = int(raw_counts[j])
            n_scored = int(scored_counts[j])
            n_kept = int(retained[j, k])

            auto_raw = int(raw_counts[auto].sum())
            auto_scored = int(scored_counts[auto].sum())
            auto_kept = int(retained[auto, k].sum())

            overall = ratio(n_kept, n_raw)
            preprocessing = ratio(n_scored, n_raw)
            filtering = ratio(n_kept, n_scored)

            auto_retention = ratio(auto_kept, auto_raw)
            auto_preprocessing = ratio(auto_scored, auto_raw)
            auto_filtering = ratio(auto_kept, auto_scored)

            rows.append({
                "sample": sample,
                "chromosome": chrom,
                "threshold": float(threshold),
                "raw_reads": n_raw,
                "scored_reads": n_scored,
                "retained_reads": n_kept,
                "preprocessing_retention": preprocessing,
                "preprocessing_loss":
                    1 - preprocessing
                    if preprocessing is not None else None,
                "scored_retention": filtering,
                "scored_loss":
                    1 - filtering
                    if filtering is not None else None,
                "overall_retention": overall,
                "relative_to_autosomes":
                    ratio(overall, auto_retention)
                    if overall is not None else None,
                "preprocessing_relative_to_autosomes":
                    ratio(preprocessing, auto_preprocessing)
                    if preprocessing is not None else None,
                "filtering_relative_to_autosomes":
                    ratio(filtering, auto_filtering)
                    if filtering is not None else None,
                "raw_autosomal_reads": auto_raw,
                "retained_autosomal_reads": auto_kept
            })

    qc = {
        "sample": sample,
        "raw_records": total_records,
        "scored_records": len(df),
        "expected_filtered": expected,
        "matched_filtered": matched,
        "id_validation": "PASS"
    }

    return {
        "fingerprint": before,
        "rows": rows,
        "qc": qc
    }

# Discover currently available complete samples
jobs = []

for scores in sorted(NICE.glob("*/*.scores.csv")):

    sample = scores.parent.name
    raw = RAW / sample / f"{sample}.rmdup.bam"

    filtered = (
        scores.parent / f"{sample}.rmdup.decontam.bam"
    )

    if raw.exists() and filtered.exists():
        jobs.append((sample, raw, scores, filtered))

print("Complete samples found:", len(jobs), flush=True)

all_rows = []
all_qc = []
errors = []

for i, (sample, raw, scores, filtered) in enumerate(jobs, 1):

    print(f"\n[{i}/{len(jobs)}] {sample}", flush=True)

    checkpoint = CHECK / f"{sample}.json"

    try:
        result = None

        if checkpoint.exists():
            old = json.loads(checkpoint.read_text())

            if old["fingerprint"] == fingerprint(
                [raw, scores, filtered]
            ):
                result = old
                print("Checkpoint loaded", flush=True)

        if result is None:

            result = analyze(sample, raw, scores, filtered)

            temp = checkpoint.with_suffix(".tmp")
            temp.write_text(json.dumps(result, allow_nan=False))
            temp.replace(checkpoint)

        all_rows.extend(result["rows"])
        all_qc.append(result["qc"])

        print(result["qc"], flush=True)

    except Exception as e:

        errors.append({
            "sample": sample,
            "error": str(e)
        })

        traceback.print_exc()

pd.DataFrame(errors, columns=["sample", "error"]).to_csv(
    OUT / "errors.csv", index=False
)

pd.DataFrame(all_qc).to_csv(
    OUT / "read_id_validation.csv", index=False
)

if not all_rows:
    raise RuntimeError("No samples passed validation")

data = pd.DataFrame(all_rows)

# Link read-level summaries to curated sample metadata
data = data.merge(
    metadata,
    on="sample",
    how="left",
    validate="many_to_one",
    indicator=True
)

assert data["_merge"].eq("both").all()
data = data.drop(columns="_merge")

data.to_csv(
    OUT / "all_chromosome_thresholds.csv",
    index=False
)

overall = data[data.chromosome == "ALL"].copy()

overall.to_csv(
    OUT / "threshold_sensitivity.csv",
    index=False
)

overall[np.isclose(overall.threshold, .2)].to_csv(
    OUT / "retention_summary.csv",
    index=False
)

data[
    np.isclose(data.threshold, .2)
    & data.chromosome.isin(CHROMS[:24])
].to_csv(
    OUT / "chromosome_bias.csv",
    index=False
)

data[
    data.chromosome.isin(["chrY", "chrY_nonPAR"])
].to_csv(
    OUT / "Y_chromosome_validation.csv",
    index=False
)

print("\n=== DATASET SUMMARY ===")
print("Available samples:", len(jobs))
print("Successfully analyzed:", len(all_qc))
print("Errors:", len(errors))

print("\n=== RETENTION AT THRESHOLD 0.2 ===")

cols = [
    "preprocessing_retention",
    "scored_retention",
    "overall_retention"
]

print(
    overall.loc[
        np.isclose(overall.threshold, .2), cols
    ].describe().to_string()
)

print("\n=== THRESHOLD SENSITIVITY ===")

print(
    overall.groupby("threshold")[
        "overall_retention"
    ].agg(["count", "median", "mean", "min", "max"])
    .to_string()
)

print("\n=== READ LEVEL ANALYSIS COMPLETE ===")

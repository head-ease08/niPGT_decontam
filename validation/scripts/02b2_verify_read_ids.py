from pathlib import Path
import pandas as pd
import pysam

home = Path.home()
sample = "PBAT_S101_B10"

raw = (
    Path("/opt/shared/group4/secm_data")
    / sample / f"{sample}.rmdup.bam"
)

folder = (
    home / "shared_groups/group4/nice_results"
    / sample
)

filtered = folder / f"{sample}.rmdup.decontam.bam"
scores = folder / f"{sample}.rmdup.scores.csv"

print("=== INPUT FILES ===")
for path in [raw, filtered, scores]:
    print(path, path.exists())
    assert path.exists(), path

print("\n=== LOADING SCORES ===")

df = pd.read_csv(scores, dtype={"header": str})

assert df["header"].is_unique
assert df["header"].str.fullmatch(r"\d{8}").all()
assert df["C-score"].between(0, 1).all()

expected = set(
    df.loc[df["C-score"] <= 0.2, "header"]
)

def signature(r):
    return (
        r.reference_name,
        r.reference_start,
        r.reference_end,
        r.flag,
        r.cigarstring,
        r.query_sequence,
        r.mapping_quality,
        r.get_tag("XM") if r.has_tag("XM") else None,
        r.get_tag("XG") if r.has_tag("XG") else None
    )

print("\n=== READING FILTERED BAM ===")

observed = {}

with pysam.AlignmentFile(filtered, "rb") as bam:
    for r in bam:
        assert r.query_name not in observed
        observed[r.query_name] = signature(r)

print("Expected retained reads:", len(expected))
print("Observed retained reads:", len(observed))
print("Expected but absent:", len(expected - observed.keys()))
print("Unexpected retained:", len(observed.keys() - expected))

print("\n=== VERIFYING ORIGINAL READ ORDER ===")

matched = 0
mismatched = 0
raw_count = 0
raw_primary = 0

with pysam.AlignmentFile(raw, "rb") as bam:
    for i, r in enumerate(bam):
        raw_count += 1

        if not (
            r.is_unmapped or r.is_secondary
            or r.is_supplementary
        ):
            raw_primary += 1

        rid = f"{i:08d}"

        if rid in observed:
            if signature(r) == observed[rid]:
                matched += 1
            else:
                mismatched += 1
                if mismatched <= 5:
                    print("Mismatch:", rid)

print("\n=== RESULTS ===")
print("Raw BAM records:", raw_count)
print("Raw primary mapped:", raw_primary)
print("Scored reads:", len(df))
print("Filtered reads:", len(observed))
print("Matched signatures:", matched)
print("Mismatched signatures:", mismatched)
print("Unlocated filtered IDs:",
      len(observed) - matched - mismatched)

print("Maximum score ID:",
      df["header"].astype(int).max())

assert len(observed) > 0
assert expected == set(observed)
assert matched == len(observed)
assert mismatched == 0
assert df["header"].astype(int).max() < raw_count

print("\n=== READ ID VALIDATION PASSED ===")

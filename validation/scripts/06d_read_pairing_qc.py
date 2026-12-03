import pysam
import pandas as pd
from collections import defaultdict, Counter
from pathlib import Path
from itertools import combinations

BASE = Path.home() / "validation"
SAMPLE = "PBAT_S101_B10"

paths = {
    "raw": Path(
        f"/opt/shared/group4/secm_data/{SAMPLE}/{SAMPLE}.rmdup.bam"
    ),
    "filtered": Path.home() /
        f"shared_groups/group4/nice_results/{SAMPLE}/{SAMPLE}.rmdup.decontam.bam"
}

out = BASE / "results/read_pairing_qc"
out.mkdir(parents=True, exist_ok=True)

results = []

for condition, path in paths.items():

    print(f"\n=== {condition.upper()} ===", flush=True)

    groups = defaultdict(list)
    flags = Counter()
    tags = Counter()
    total = 0

    with pysam.AlignmentFile(path, "rb") as bam:
        for r in bam.fetch(until_eof=True):

            if r.is_unmapped or r.is_secondary or r.is_supplementary:
                continue

            total += 1
            flags[r.flag] += 1

            for tag, _ in r.get_tags():
                tags[tag] += 1

            groups[r.query_name].append((
                r.reference_name,
                r.reference_start,
                r.reference_end,
                r.is_reverse,
                r.is_read1,
                r.is_read2
            ))

    repeated = 0
    repeated_records = 0
    overlapping = 0
    different_chr = 0
    identical_coordinates = 0
    opposite_strands = 0
    group_sizes = Counter()

    for name, reads in groups.items():

        group_sizes[len(reads)] += 1

        if len(reads) < 2:
            continue

        repeated += 1
        repeated_records += len(reads)

        overlap = False
        diff_chr = False
        identical = False
        opposite = False

        for a, b in combinations(reads, 2):

            if a[0] != b[0]:
                diff_chr = True
                continue

            if a[1:3] == b[1:3]:
                identical = True

            if a[3] != b[3]:
                opposite = True

            if min(a[2], b[2]) > max(a[1], b[1]):
                overlap = True

        overlapping += overlap
        different_chr += diff_chr
        identical_coordinates += identical
        opposite_strands += opposite

    row = {
        "sample": SAMPLE,
        "condition": condition,
        "primary_mapped_records": total,
        "unique_read_names": len(groups),
        "repeated_read_names": repeated,
        "records_with_repeated_names": repeated_records,
        "repeated_record_fraction": repeated_records / total,
        "overlapping_name_groups": overlapping,
        "different_chr_name_groups": different_chr,
        "identical_coordinate_groups": identical_coordinates,
        "opposite_strand_groups": opposite_strands,
        "overlapping_group_fraction": (
            overlapping / repeated if repeated else float("nan")
        ),
        "paired_flag_records": sum(
            n for flag, n in flags.items() if flag & 1
        ),
        "read1_flag_records": sum(
            n for flag, n in flags.items() if flag & 64
        ),
        "read2_flag_records": sum(
            n for flag, n in flags.items() if flag & 128
        )
    }

    results.append(row)

    print(pd.Series(row).to_string())
    print("\nBAM flags:", dict(flags))
    print("Group sizes:", dict(group_sizes))
    print("Available tags:", dict(tags))

    del groups

pd.DataFrame(results).to_csv(
    out / "read_pairing_summary.csv", index=False
)

print("\n=== READ PAIRING QC COMPLETE ===")

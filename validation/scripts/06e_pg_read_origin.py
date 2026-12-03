import pysam
import re
import pandas as pd
from pathlib import Path
from collections import Counter

BASE = Path.home() / "validation"
SAMPLE = "PBAT_S101_B10"

BAM = Path(
    f"/opt/shared/group4/secm_data/{SAMPLE}/{SAMPLE}.rmdup.bam"
)

OUT = BASE / "results/read_pairing_qc"
OUT.mkdir(parents=True, exist_ok=True)

pg_counts = Counter()
origin_counts = Counter()
pair_counts = Counter()
overlap_counts = Counter()
different_chr_counts = Counter()

pending = {}

with pysam.AlignmentFile(BAM, "rb") as bam:

    print("=== 1. PROGRAM HEADER ===")

    pg_map = {}

    for pg in bam.header.to_dict().get("PG", []):
        pg_id = pg["ID"]
        command = pg.get("CL", "")

        matches = set(re.findall(
            r"_R([12])(?:[._/]|$)", command
        ))

        if len(matches) == 1:
            origin = "R" + next(iter(matches))
        else:
            origin = "unknown"

        pg_map[pg_id] = origin

        print(
            pg_id,
            pg.get("PN", ""),
            origin,
            sep="\t"
        )

    print("\n=== 2. SCANNING BAM ===", flush=True)

    for r in bam.fetch(until_eof=True):

        if r.is_unmapped or r.is_secondary or r.is_supplementary:
            continue

        pg = r.get_tag("PG") if r.has_tag("PG") else "missing"
        origin = pg_map.get(pg, "unknown")

        pg_counts[pg] += 1
        origin_counts[origin] += 1

        record = (
            origin,
            r.reference_name,
            r.reference_start,
            r.reference_end
        )

        name = r.query_name

        if name not in pending:
            pending[name] = record
            continue

        a = pending.pop(name)
        b = record

        pair_type = "+".join(sorted([a[0], b[0]]))
        pair_counts[pair_type] += 1

        if a[1] != b[1]:
            different_chr_counts[pair_type] += 1

        elif min(a[3], b[3]) > max(a[2], b[2]):
            overlap_counts[pair_type] += 1

print("\n=== 3. PG TAG COUNTS ===")

pg_table = pd.DataFrame([
    {
        "PG": pg,
        "origin": pg_map.get(pg, "unknown"),
        "records": n
    }
    for pg, n in pg_counts.items()
])

print(pg_table.to_string(index=False))

pg_table.to_csv(
    OUT / "pg_origin_counts.csv", index=False
)

print("\n=== 4. READ ORIGIN ===")

total = sum(origin_counts.values())

for origin, n in origin_counts.items():
    print(origin, n, f"{100*n/total:.2f}%")

print("\n=== 5. REPEATED READ NAME GROUPS ===")

pair_table = pd.DataFrame([
    {
        "pair_type": pair,
        "groups": n,
        "overlapping": overlap_counts[pair],
        "different_chromosomes": different_chr_counts[pair],
        "overlap_fraction": overlap_counts[pair] / n
    }
    for pair, n in pair_counts.items()
])

print(pair_table.to_string(index=False))

pair_table.to_csv(
    OUT / "pg_pairing_summary.csv", index=False
)

print("\nUnmatched single records:", len(pending))

print("\n=== PG ORIGIN QC COMPLETE ===")

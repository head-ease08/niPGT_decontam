#!/usr/bin/env bash
set -euo pipefail

BASE="$HOME/validation"
export PATH="$BASE/env/bin:$PATH"

SAMPLE="PBAT_S101_B10"
RAW="/opt/shared/group4/secm_data/$SAMPLE/$SAMPLE.rmdup.bam"
FILTERED="$HOME/shared_groups/group4/nice_results/$SAMPLE/$SAMPLE.rmdup.decontam.bam"

OUT="$BASE/results/ginkgo_smoke"
mkdir -p "$OUT"

echo "=== 1. INPUT CHECK ==="
ls -lh "$RAW" "$FILTERED"

echo "=== 2. BAM TO BED ==="

bam_to_bed() {
    samtools view -u -F 2308 "$1" |
    bedtools bamtobed -i stdin |
    awk '$1 ~ /^chr([1-9]|1[0-9]|2[0-2]|X|Y)$/' > "$2"
}

bam_to_bed "$RAW" "$OUT/raw.bed"
bam_to_bed "$FILTERED" "$OUT/threshold_020.bed"

echo "=== 3. DEPTH MATCHING ==="

python - "$OUT" <<'PY'
import sys
import random
from pathlib import Path

out = Path(sys.argv[1])

with open(out / "raw.bed") as f:
    n_raw = sum(1 for _ in f)

with open(out / "threshold_020.bed") as f:
    n_filtered = sum(1 for _ in f)

assert 0 < n_filtered <= n_raw

selected = set(
    random.Random(42).sample(range(n_raw), n_filtered)
)

with open(out / "raw.bed") as src, \
     open(out / "depth_matched.bed", "w") as dst:
    for i, line in enumerate(src):
        if i in selected:
            dst.write(line)

print("Raw:", n_raw)
print("Filtered:", n_filtered)
print("Depth matched:", len(selected))
PY

wc -l "$OUT"/*.bed

echo "=== 4. GINKGO ==="

cd "$OUT"

bash "$BASE/ginkgo/cli/ginkgo.sh" \
    --input "$OUT" \
    --genome hg19 \
    --binning variable_500000_150_bowtie \
    --clustdist euclidean \
    --clustlinkage ward \
    --segmentation 0

echo "=== 5. OUTPUT CHECK ==="

ls -lh

for f in SegCopy CNV1 CNV2; do
    test -s "$OUT/$f"
    echo "=== $f ==="
    head -n 5 "$OUT/$f"
done

echo "=== SMOKE TEST COMPLETE ==="

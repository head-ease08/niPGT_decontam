from pathlib import Path
import subprocess
import pandas as pd
import numpy as np

BASE = Path.home() / "validation"
PILOT = BASE / "results/cnv_pilot"
OUT = PILOT / "ginkgo"
SCRIPTS = BASE / "ginkgo/scripts"
GENOME = BASE / "ginkgo/genomes/hg19/original"
BIN = "variable_500000_150_bowtie"

manifest = pd.read_csv(PILOT / "experiment_manifest.csv")
assert len(manifest) == 80
assert not manifest.duplicated(["condition", "sample"]).any()

with open(GENOME / BIN) as f:
    n = sum(1 for _ in f)

assert n == 5453
audit = []

conditions = [
    "raw", "depth_matched_020",
    "threshold_020", "threshold_025",
    "threshold_030", "threshold_050",
    "threshold_080", "threshold_100"
]

for condition in conditions:
    print(f"\n=== {condition} ===", flush=True)

    out = OUT / condition
    out.mkdir(parents=True, exist_ok=True)

    subset = manifest[manifest.condition == condition]
    assert len(subset) == 10
    counts = {}

    if condition == "raw":
        cn = pd.read_csv(out / "SegCopy", sep="\t")
        samples = subset["sample"].tolist()
        assert set(cn.columns) == set(samples) | {"CHR", "START", "END"}
        assert len(cn) == n - 1
        assert np.isfinite(cn[samples].to_numpy()).all()

        subprocess.run([
            str(SCRIPTS / "CNVcaller"),
            str(out / "SegCopy"),
            str(out / "CNV1"),
            str(out / "CNV2")
        ], check=True)

        audit.extend(pd.read_csv(
            OUT / "binning_audit.csv"
        ).to_dict("records"))

        print("raw: COMPLETE (reused)", flush=True)
        continue


    for row in subset.itertuples():
        bed = PILOT / "beds" / condition / f"{row.sample}.bed"
        mapped = out / f"{row.sample}.counts"

        subprocess.run([
            str(SCRIPTS / "binUnsorted_fast"),
            str(GENOME / BIN), str(n),
            str(bed), row.sample, str(mapped)
        ], check=True)

        x = pd.read_csv(mapped, sep="\t").iloc[:, 0]

        assert len(x) == n - 1
        assert (x >= 0).all()
        assert x.sum() == row.expected_reads, row.sample

        counts[row.sample] = x.to_numpy()

        audit.append({
            "condition": condition,
            "sample": row.sample,
            "expected_reads": row.expected_reads,
            "binned_reads": int(x.sum()),
            "status": "PASS"
        })

        print(f"{row.sample}: BINNING PASS", flush=True)

    pd.DataFrame(audit).to_csv(
        OUT / "binning_audit.csv", index=False
    )

    pd.DataFrame(counts).to_csv(
        out / "data", sep="\t", index=False
    )

    (out / "ploidyDummy.txt").touch()
    (out / "refDummy.bed_mapped").touch()

    print("Running CBS and CNV inference", flush=True)

    with open(out / "process.log", "w") as log:
        subprocess.run([
            "Rscript",
            str(SCRIPTS / "process_seeded_fast.R"),
            str(GENOME), str(out),
            "status.xml", "data", "0", BIN,
            "ward", "euclidean", "3",
            str(out / "refDummy.bed_mapped"),
            "0", str(out / "ploidyDummy.txt"),
            "1", "0"
        ], stdout=log, stderr=subprocess.STDOUT,
           check=True)

    for name in [
        "SegCopy", "SegNorm", "SegFixed",
        "SegBreaks", "SegStats"
    ]:
        p = out / name
        assert p.exists() and p.stat().st_size > 0, p

    cn = pd.read_csv(out / "SegCopy", sep="\t")
    assert set(cn.columns) == set(counts) | {"CHR", "START", "END"}
    assert np.isfinite(cn[list(counts)].to_numpy()).all()

    subprocess.run([
        str(SCRIPTS / "CNVcaller"),
        str(out / "SegCopy"),
        str(out / "CNV1"),
        str(out / "CNV2")
    ], check=True)

    print(f"{condition}: COMPLETE", flush=True)

print("\n=== CNV PILOT COMPLETE ===", flush=True)

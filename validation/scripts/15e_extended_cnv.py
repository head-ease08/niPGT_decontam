from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import re
import numpy as np
import pandas as pd

ROOT = Path.home() / "validation"
P = ROOT / "results/extended_validation"
OUT = P / "cnv"
OUT.mkdir(exist_ok=True)

SCRIPTS = ROOT / "ginkgo/scripts"
GENOME = ROOT / "ginkgo/genomes/hg19/original"
BIN = "variable_500000_150_bowtie"

meta = pd.read_csv(
    ROOT/"results/dataset_metadata_curated.csv"
)

inventory = pd.read_csv(
    P/"01_cohort_inventory.csv"
)

samples = sorted(
    inventory.loc[
        inventory.cnv_candidate,"sample"
    ].tolist()
)

meta = meta.set_index("sample").loc[samples]

assert len(samples)==66
assert not meta.manually_curated.any()
assert not meta.needs_manual_review.any()

# Build ground truth directly from biopsy labels.
truth = []

for s,r in meta.iterrows():

    label = r["TE biopsy"].strip()

    m = re.fullmatch(
        r"(46|45|47),(XX|XY)(?:,([+-])(\d+))?",
        label
    )

    assert m is not None, (s,label)

    total,sex,sign,ch = m.groups()

    expected = {i:2 for i in range(1,23)}

    if sign is not None:
        ch = int(ch)
        assert 1 <= ch <= 22
        expected[ch] = 3 if sign=="+" else 1
        assert int(total)==46+(1 if sign=="+" else -1)
    else:
        assert int(total)==46

    for c,cn in expected.items():
        truth.append({
            "sample":s,
            "chromosome":c,
            "expected_CN":cn,
            "biopsy":label
        })

gt = pd.DataFrame(truth)

assert len(gt)==66*22
assert (gt.expected_CN!=2).sum()==18
assert (gt.expected_CN==3).sum()==10
assert (gt.expected_CN==1).sum()==8

gt.to_csv(OUT/"01_ground_truth.csv",index=False)

print("GROUND TRUTH PASS",flush=True)

conditions = [
    "raw",
    "threshold_020",
    "threshold_025",
    "threshold_030",
    "threshold_050",
    "threshold_080",
    "threshold_100"
]

for seed in [101,202,303,404,505]:
    conditions += [
        f"random_{seed}",
        f"chromosome_matched_{seed}"
    ]

counts = {}

coords = pd.read_csv(
    ROOT/"results/cnv_pilot/gc_cpg/annotated_bins.csv"
)[["CHR","START","END"]]

for s in samples:

    d = pd.read_csv(P/"bin_counts"/f"{s}.csv")

    assert d[["CHR","START","END"]].equals(coords)
    assert len(d)==5452

    a = d[conditions].to_numpy()

    assert np.isfinite(a).all()
    assert (a>=0).all()
    assert np.equal(a,np.floor(a)).all()

    counts[s] = d

print("ALL COUNT FILES PASS",flush=True)

def run(condition):

    out = OUT/"ginkgo"/condition
    out.mkdir(parents=True,exist_ok=True)

    matrix = pd.DataFrame({
        s:counts[s][condition].to_numpy()
        for s in samples
    })

    assert (matrix.sum(axis=0)>0).all()

    matrix.to_csv(
        out/"data",sep="\t",index=False
    )

    (out/"ploidyDummy.txt").touch()
    (out/"refDummy.bed_mapped").touch()

    with open(out/"process.log","w") as log:

        subprocess.run([
            "Rscript",
            str(SCRIPTS/"process_seeded_fast.R"),
            str(GENOME),str(out),
            "status.xml","data","0",BIN,
            "ward","euclidean","3",
            str(out/"refDummy.bed_mapped"),
            "0",str(out/"ploidyDummy.txt"),
            "1","0"
        ],stdout=log,stderr=subprocess.STDOUT,
          check=True)

    for name in [
        "SegCopy","SegNorm","SegFixed",
        "SegBreaks","SegStats"
    ]:
        f = out/name
        assert f.exists() and f.stat().st_size>0

    cn = pd.read_csv(out/"SegCopy",sep="\t")

    assert cn[["CHR","START","END"]].equals(coords)
    assert set(cn.columns)==set(samples)|{
        "CHR","START","END"
    }

    assert np.isfinite(cn[samples].to_numpy()).all()

    stats = pd.read_csv(out/"SegStats",sep="\t")
    assert set(stats.index.astype(str))==set(samples)

    for s in samples:
        assert int(stats.loc[s,"Reads"])==int(matrix[s].sum())

    print(condition,"GINKGO PASS",flush=True)

    return {
        "condition":condition,
        "n_samples":len(samples),
        "total_reads":int(matrix.to_numpy().sum()),
        "status":"PASS"
    }

# Four independent conditions in parallel.
with ThreadPoolExecutor(max_workers=4) as pool:
    audit = list(pool.map(run,conditions))

pd.DataFrame(audit).to_csv(
    OUT/"02_ginkgo_audit.csv",index=False
)

print("\n=== ALL GINKGO CONDITIONS COMPLETE ===")

# Chromosome-level CNV calls.
rows = []

for condition in conditions:

    cn = pd.read_csv(
        OUT/"ginkgo"/condition/"SegCopy",sep="\t"
    )

    chrom = cn.CHR.str.replace("chr","",regex=False)
    lengths = cn.END-cn.START+1

    for s in samples:

        for c in range(1,23):

            ix = chrom==str(c)

            a = pd.DataFrame({
                "CN":cn.loc[ix,s].to_numpy(),
                "length":lengths[ix].to_numpy()
            })

            support = (
                a.groupby("CN").length.sum()
                /a.length.sum()
            ).sort_values(ascending=False)

            dominant = support.index[0]
            fraction = support.iloc[0]

            tie = (
                len(support)>1
                and np.isclose(
                    support.iloc[0],support.iloc[1]
                )
            )

            for cutoff in [.5,.8,.9]:

                call = (
                    dominant
                    if fraction>=cutoff and not tie
                    else np.nan
                )

                rows.append({
                    "condition":condition,
                    "sample":s,
                    "chromosome":c,
                    "cutoff":cutoff,
                    "predicted_CN":call,
                    "dominant_CN":dominant,
                    "support":fraction
                })

calls = pd.DataFrame(rows).merge(
    gt,on=["sample","chromosome"],
    validate="many_to_one"
)

calls["no_call"] = calls.predicted_CN.isna()

calls["correct"] = (
    calls.predicted_CN==calls.expected_CN
)

calls.to_csv(
    OUT/"03_chromosome_calls.csv",index=False
)

fixed = pd.read_csv(P/"04_fixed_split_cnv.csv")

validation = fixed.loc[
    fixed.role=="validation","sample"
].tolist()

summary = []

for cohort,ids in [
    ("all",samples),
    ("validation",validation)
]:

    subset = calls[calls["sample"].isin(ids)]

    for (condition,cutoff),z in subset.groupby(
        ["condition","cutoff"]
    ):

        abnormal = z.expected_CN!=2
        called = ~z.no_call
        predicted_abnormal = (
            called & (z.predicted_CN!=2)
        )

        tp = int((abnormal & z.correct).sum())
        tn = int((~abnormal & z.correct).sum())
        fp = int((~abnormal & predicted_abnormal).sum())
        wrong = int((
            abnormal & predicted_abnormal & ~z.correct
        ).sum())

        fn = int(abnormal.sum()-tp)

        precision = (
            tp/(tp+fp+wrong)
            if tp+fp+wrong else 0
        )

        recall = tp/abnormal.sum()

        f2 = (
            5*precision*recall/(4*precision+recall)
            if precision+recall else 0
        )

        summary.append({
            "cohort":cohort,
            "condition":condition,
            "cutoff":cutoff,
            "TP_exact":tp,
            "TN":tn,
            "FP":fp,
            "FN_total":fn,
            "wrong_abnormal_CN":wrong,
            "abnormal_no_calls":int(
                (abnormal & z.no_call).sum()
            ),
            "normal_no_calls":int(
                (~abnormal & z.no_call).sum()
            ),
            "sensitivity_exact":recall,
            "specificity_conservative":tn/(~abnormal).sum(),
            "precision_exact":precision,
            "F2_exact":f2,
            "concordance":z.correct.mean(),
            "no_call_rate":z.no_call.mean()
        })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT/"04_performance_all_cutoffs.csv",
    index=False
)

primary = summary[summary.cutoff==.8]

primary.to_csv(
    OUT/"05_performance_primary.csv",
    index=False
)

print("\n=== PRIMARY CNV PERFORMANCE ===")
print(primary.to_string(index=False))

print("\n=== EXTENDED CNV COMPLETE ===")

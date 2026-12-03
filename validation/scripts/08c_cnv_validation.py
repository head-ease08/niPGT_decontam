from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path.home() / "validation"
P = BASE / "results/cnv_pilot"
OUT = P / "evaluation"
OUT.mkdir(exist_ok=True)

gt = pd.read_csv(P / "pilot_ground_truth_autosomes.csv")
manifest = pd.read_csv(P / "experiment_manifest.csv")

conditions = [
    "raw", "depth_matched_020",
    "threshold_020", "threshold_025",
    "threshold_030", "threshold_050",
    "threshold_080", "threshold_100"
]

assert len(gt) == 220
assert (gt.expected_CN != 2).sum() == 5
assert not gt.duplicated(["sample","chromosome"]).any()

calls = []
noise = []
reference_coords = None

for condition in conditions:
    d = P / "ginkgo" / condition
    cn = pd.read_csv(d / "SegCopy", sep="\t")
    norm = pd.read_csv(d / "SegNorm", sep="\t")

    coords = ["CHR", "START", "END"]
    assert cn[coords].equals(norm[coords])

    if reference_coords is None:
        reference_coords = cn[coords].copy()
    else:
        assert cn[coords].equals(reference_coords)

    cn["length"] = cn.END - cn.START + 1
    assert (cn.length > 0).all()

    auto = cn.CHR.isin([f"chr{i}" for i in range(1,23)])
    a = cn.loc[auto]

    for sample in gt["sample"].unique():
        v = norm.loc[auto, sample].to_numpy()
        assert np.isfinite(v).all()

        x = a[sample].to_numpy()
        w = a.length.to_numpy()

        noise.append({
            "condition": condition,
            "sample": sample,
            "normalized_MAD": np.median(
                np.abs(v - np.median(v))
            ),
            "max_CN": x.max(),
            "fraction_CN_above_4": (
                w[x > 4].sum() / w.sum()
            )
        })

    for r in gt.itertuples():
        c = cn[cn.CHR == r.chromosome]
        assert len(c) > 0

        fractions = (
            c.groupby(r.sample).length.sum()
            / c.length.sum()
        ).sort_values(ascending=False)

        dominant = int(fractions.index[0])
        support = float(fractions.iloc[0])

        for cutoff in [0.50, 0.80, 0.90]:
            tied = (
                len(fractions) > 1
                and np.isclose(
                    fractions.iloc[0],
                    fractions.iloc[1]
                )
            )

            pred = (
                dominant
                if support >= cutoff and not tied
                else np.nan
            )

            calls.append({
                "condition": condition,
                "sample": r.sample,
                "chromosome": r.chromosome,
                "expected_CN": r.expected_CN,
                "predicted_CN": pred,
                "dominant_CN": dominant,
                "support": support,
                "cutoff": cutoff,
                "correct": pred == r.expected_CN,
                "no_call": pd.isna(pred)
            })

calls = pd.DataFrame(calls)
noise = pd.DataFrame(noise)

calls.to_csv(OUT / "chromosome_calls.csv", index=False)
noise.to_csv(OUT / "profile_noise.csv", index=False)

summary = []
embryos = []

for (condition, cutoff), g in calls.groupby(
    ["condition", "cutoff"], sort=False
):
    abnormal = g.expected_CN != 2
    normal = ~abnormal
    called = ~g.no_call

    tp = int((abnormal & g.correct).sum())
    tn = int((normal & g.correct).sum())

    fp = int((
        normal & called & (g.predicted_CN != 2)
    ).sum())

    exact = g.groupby("sample").correct.all()

    for sample, h in g.groupby("sample"):
        embryos.append({
            "condition": condition,
            "cutoff": cutoff,
            "sample": sample,
            "correct_chromosomes": int(h.correct.sum()),
            "no_calls": int(h.no_call.sum()),
            "exact_match": bool(h.correct.all())
        })

    summary.append({
        "condition": condition,
        "cutoff": cutoff,
        "TP_exact": tp,
        "TN": tn,
        "FP": fp,
        "missed_or_wrong_aneuploidies": 5 - tp,
        "no_calls": int(g.no_call.sum()),
        "sensitivity": tp / abnormal.sum(),
        "specificity": tn / normal.sum(),
        "concordance": g.correct.mean(),
        "call_rate": called.mean(),
        "exact_embryos": int(exact.sum())
    })

summary = pd.DataFrame(summary)
embryos = pd.DataFrame(embryos)

summary.to_csv(OUT / "performance_all_cutoffs.csv", index=False)
embryos.to_csv(OUT / "embryo_concordance.csv", index=False)

main = summary[summary.cutoff == 0.80].copy()
main.to_csv(OUT / "performance_primary.csv", index=False)

print("=== PRIMARY RESULTS: 80% ===")
print(main.round(4).to_string(index=False))

print("\n=== KNOWN ANEUPLOIDIES ===")
events = calls[
    (calls.cutoff == 0.80)
    & (calls.expected_CN != 2)
]

print(events.pivot(
    index=["sample","chromosome","expected_CN"],
    columns="condition",
    values="predicted_CN"
).reindex(columns=conditions).to_string())

print("\n=== PROFILE NOISE ===")
print(noise.groupby("condition")[
    ["normalized_MAD","max_CN","fraction_CN_above_4"]
].median().round(5).to_string())

print("\n=== CNV VALIDATION COMPLETE ===")

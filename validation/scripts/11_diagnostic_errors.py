from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path.home() / "validation"
P = BASE / "results/cnv_pilot/evaluation"
OUT = P / "diagnostic_errors"
FIG = BASE / "figures/diagnostic_errors"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

ORDER = [
    "raw",
    "depth_matched_020",
    "threshold_020",
    "threshold_025",
    "threshold_030",
    "threshold_050",
    "threshold_080",
    "threshold_100"
]

df = pd.read_csv(P / "chromosome_calls.csv")

required = {
    "condition", "sample", "chromosome",
    "expected_CN", "predicted_CN", "cutoff"
}

assert required.issubset(df.columns)

df = df[df.condition.isin(ORDER)].copy()

assert len(df) == 8 * 3 * 220
assert not df.duplicated([
    "condition", "cutoff", "sample", "chromosome"
]).any()

print("INPUT QC PASSED", flush=True)

sns.set_theme(style="whitegrid")

def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=300)
    plt.savefig(FIG / f"{name}.pdf")
    plt.close()

def status(cn):
    if pd.isna(cn):
        return "No call"
    if cn < 2:
        return "Loss"
    if cn > 2:
        return "Gain"
    return "Normal"

df["truth_status"] = df.expected_CN.map(status)
df["pred_status"] = df.predicted_CN.map(status)

df["truth_abnormal"] = df.expected_CN != 2

df["pred_abnormal"] = (
    df.predicted_CN.notna()
    & (df.predicted_CN != 2)
)

df["exact_CN"] = df.expected_CN == df.predicted_CN

df["error_type"] = np.select(
    [
        df.predicted_CN.isna(),
        df.exact_CN,
        df.truth_abnormal & ~df.pred_abnormal,
        ~df.truth_abnormal & df.pred_abnormal,
        df.truth_abnormal & df.pred_abnormal
    ],
    [
        "No call",
        "Exact",
        "False negative",
        "False positive",
        "Wrong abnormal CN"
    ],
    default="Other"
)

df.to_csv(
    OUT / "01_chromosome_error_details.csv",
    index=False
)

# 1. Chromosome confusion matrices

truth_order = ["Loss", "Normal", "Gain"]
pred_order = ["Loss", "Normal", "Gain", "No call"]

matrices = []

for (condition, cutoff), g in df.groupby(
    ["condition", "cutoff"]
):
    cm = pd.crosstab(
        g.truth_status, g.pred_status
    ).reindex(
        index=truth_order,
        columns=pred_order,
        fill_value=0
    )

    for t in truth_order:
        for p in pred_order:
            matrices.append({
                "condition": condition,
                "cutoff": cutoff,
                "truth": t,
                "prediction": p,
                "count": cm.loc[t, p]
            })

pd.DataFrame(matrices).to_csv(
    OUT / "02_chromosome_confusion_matrices.csv",
    index=False
)

# 2. Embryo-level classification

embryos = []

for (condition, cutoff, sample), g in df.groupby(
    ["condition", "cutoff", "sample"]
):
    assert len(g) == 22

    truth = (
        "Abnormal" if g.truth_abnormal.any()
        else "Normal"
    )

    if g.pred_abnormal.any():
        pred = "Abnormal"
    elif g.predicted_CN.isna().any():
        pred = "Inconclusive"
    else:
        pred = "Normal"

    affected = g[g.truth_abnormal]

    exact_event_detected = (
        bool(affected.exact_CN.all())
        if len(affected) else np.nan
    )

    correct_location_detected = (
        bool(affected.pred_abnormal.any())
        if len(affected) else np.nan
    )

    embryos.append({
        "condition": condition,
        "cutoff": cutoff,
        "sample": sample,
        "truth": truth,
        "prediction": pred,
        "n_true_abnormal_chromosomes":
            int(g.truth_abnormal.sum()),
        "n_pred_abnormal_chromosomes":
            int(g.pred_abnormal.sum()),
        "n_no_calls":
            int(g.predicted_CN.isna().sum()),
        "n_false_positive_chromosomes":
            int((~g.truth_abnormal & g.pred_abnormal).sum()),
        "correct_location_detected":
            correct_location_detected,
        "exact_event_detected":
            exact_event_detected,
        "exact_autosomal_karyotype":
            bool(g.exact_CN.all())
    })

emb = pd.DataFrame(embryos)

emb.to_csv(
    OUT / "03_embryo_classification.csv",
    index=False
)

# 3. Diagnostic and referral metrics

def divide(a, b):
    return a / b if b else np.nan

def fbeta(tp, fp, fn, b=2):
    return divide(
        (1 + b*b) * tp,
        (1 + b*b) * tp + b*b*fn + fp
    )

def exact_ci(k, n):
    if n == 0:
        return np.nan, np.nan

    lo = 0 if k == 0 else beta.ppf(
        0.025, k, n-k+1
    )

    hi = 1 if k == n else beta.ppf(
        0.975, k+1, n-k
    )

    return lo, hi

def evaluate(g, level, condition, cutoff, policy):

    if level == "chromosome":
        actual = g.truth_abnormal.to_numpy()
        abnormal = g.pred_abnormal.to_numpy()
        uncertain = g.predicted_CN.isna().to_numpy()

    else:
        actual = (g.truth == "Abnormal").to_numpy()
        abnormal = (g.prediction == "Abnormal").to_numpy()
        uncertain = (
            g.prediction == "Inconclusive"
        ).to_numpy()

    if policy == "positive_calls_only":
        positive = abnormal

    elif policy == "refer_uncertain":
        positive = abnormal | uncertain

    else:
        raise ValueError(policy)

    tp = int((actual & positive).sum())
    tn = int((~actual & ~positive).sum())
    fp = int((~actual & positive).sum())
    fn = int((actual & ~positive).sum())

    actual_pos = int(actual.sum())
    actual_neg = int((~actual).sum())

    sens = divide(tp, actual_pos)
    spec = divide(tn, actual_neg)

    lo, hi = exact_ci(tp, actual_pos)

    return {
        "level": level,
        "condition": condition,
        "cutoff": cutoff,
        "policy": policy,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "sensitivity": sens,
        "sensitivity_CI_low": lo,
        "sensitivity_CI_high": hi,
        "specificity": spec,
        "precision": divide(tp, tp+fp),
        "F1": fbeta(tp, fp, fn, 1),
        "F2": fbeta(tp, fp, fn, 2),
        "FNR": divide(fn, actual_pos),
        "balanced_accuracy": (sens+spec)/2,
        "definite_FN":
            int((actual & ~abnormal & ~uncertain).sum()),
        "abnormal_no_calls":
            int((actual & uncertain).sum()),
        "normal_no_calls":
            int((~actual & uncertain).sum()),
        "uncertain_total": int(uncertain.sum()),
        "positive_or_referred": int(positive.sum())
    }

metrics = []

for level, data in [
    ("chromosome", df),
    ("embryo", emb)
]:
    for (condition, cutoff), g in data.groupby(
        ["condition", "cutoff"]
    ):
        for policy in [
            "positive_calls_only",
            "refer_uncertain"
        ]:
            metrics.append(evaluate(
                g, level, condition, cutoff, policy
            ))

metrics = pd.DataFrame(metrics)

metrics.to_csv(
    OUT / "04_diagnostic_metrics.csv",
    index=False
)

# 4. Exact detection of known abnormalities

exact_rows = []

for (condition, cutoff), g in df.groupby(
    ["condition", "cutoff"]
):
    a = g[g.truth_abnormal]

    tp = int(a.exact_CN.sum())
    fp = int((g.pred_abnormal & ~g.exact_CN).sum())
    fn = len(a) - tp

    lo, hi = exact_ci(tp, len(a))

    exact_rows.append({
        "condition": condition,
        "cutoff": cutoff,
        "exact_TP": tp,
        "incorrect_positive_calls": fp,
        "missed_or_wrong_events": fn,
        "exact_sensitivity": tp / len(a),
        "exact_sensitivity_CI_low": lo,
        "exact_sensitivity_CI_high": hi,
        "exact_precision": divide(tp, tp+fp),
        "exact_F2": fbeta(tp, fp, fn, 2),
        "definite_FN": int(
            (a.predicted_CN == 2).sum()
        ),
        "abnormal_no_calls": int(
            a.predicted_CN.isna().sum()
        ),
        "wrong_abnormal_CN": int(
            (a.pred_abnormal & ~a.exact_CN).sum()
        )
    })

exact = pd.DataFrame(exact_rows)

exact.to_csv(
    OUT / "05_exact_event_detection.csv",
    index=False
)

df[df.truth_abnormal].to_csv(
    OUT / "06_known_pathology_audit.csv",
    index=False
)

# 5. Illustrative cost-sensitive evaluation

cost_rows = []

for r in metrics.itertuples(index=False):
    for fn_cost in [1, 2, 5, 10, 20]:

        cost_rows.append({
            "level": r.level,
            "condition": r.condition,
            "cutoff": r.cutoff,
            "policy": r.policy,
            "FN_cost": fn_cost,
            "FP_cost": 1,
            "FN": r.FN,
            "FP": r.FP,
            "total_cost": fn_cost*r.FN + r.FP
        })

cost = pd.DataFrame(cost_rows)

cost.to_csv(
    OUT / "07_cost_sensitive_evaluation.csv",
    index=False
)

primary_cost = cost[
    np.isclose(cost.cutoff, 0.8)
].copy()

best = primary_cost.groupby(
    ["level", "policy", "FN_cost"]
).total_cost.transform("min")

primary_cost[
    primary_cost.total_cost == best
].to_csv(
    OUT / "08_best_conditions_by_cost.csv",
    index=False
)

# 6. Explicit audit of referral burden

referral = metrics[
    metrics.policy == "refer_uncertain"
].copy()

referral["referral_fraction"] = (
    referral.positive_or_referred
    / (referral.TP + referral.TN + referral.FP + referral.FN)
)

referral["normal_referral_fraction"] = (
    referral.FP / (referral.FP + referral.TN)
)

referral.to_csv(
    OUT / "09_referral_burden.csv",
    index=False
)

# 7. Figures

primary = df[np.isclose(df.cutoff, 0.8)]
primary_emb = emb[np.isclose(emb.cutoff, 0.8)]

fig, axes = plt.subplots(
    2, 4, figsize=(17, 8)
)

for ax, condition in zip(axes.flat, ORDER):
    g = primary[primary.condition == condition]

    cm = pd.crosstab(
        g.truth_status, g.pred_status
    ).reindex(
        index=truth_order,
        columns=pred_order,
        fill_value=0
    )

    sns.heatmap(
        cm, annot=True, fmt="d",
        cmap="Blues", cbar=False,
        ax=ax
    )

    ax.set_title(condition)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Biopsy")

fig.suptitle("Chromosome-level confusion matrices")
save("01_chromosome_confusion_matrices")

fig, axes = plt.subplots(
    2, 4, figsize=(17, 8)
)

for ax, condition in zip(axes.flat, ORDER):
    g = primary[primary.condition == condition]

    cm = pd.crosstab(
        g.truth_status, g.pred_status
    ).reindex(
        index=truth_order,
        columns=pred_order,
        fill_value=0
    )

    cm = cm.div(cm.sum(axis=1), axis=0)

    sns.heatmap(
        cm, annot=True, fmt=".0%",
        vmin=0, vmax=1,
        cmap="Blues", cbar=False,
        ax=ax
    )

    ax.set_title(condition)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Biopsy")

fig.suptitle("Row-normalized diagnostic errors")
save("02_normalized_confusion_matrices")

fig, axes = plt.subplots(
    2, 4, figsize=(17, 7)
)

for ax, condition in zip(axes.flat, ORDER):
    g = primary_emb[
        primary_emb.condition == condition
    ]

    cm = pd.crosstab(
        g.truth, g.prediction
    ).reindex(
        index=["Normal", "Abnormal"],
        columns=["Normal", "Abnormal", "Inconclusive"],
        fill_value=0
    )

    sns.heatmap(
        cm, annot=True, fmt="d",
        vmin=0, vmax=5,
        cmap="Blues", cbar=False,
        ax=ax
    )

    ax.set_title(condition)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Biopsy")

fig.suptitle("Embryo-level diagnostic classification")
save("03_embryo_confusion_matrices")

a = exact[np.isclose(exact.cutoff, 0.8)]
a = a.set_index("condition").reindex(ORDER)

a[[
    "exact_TP",
    "definite_FN",
    "abnormal_no_calls",
    "wrong_abnormal_CN"
]].plot(
    kind="bar", stacked=True,
    figsize=(11, 5),
    color=["#16A34A", "#DC2626", "#9CA3AF", "#D97706"]
)

plt.ylabel("Known abnormal chromosomes")
plt.xticks(rotation=30, ha="right")
plt.title("What happened to the five known abnormalities?")
save("04_pathology_failure_modes")

m = metrics[np.isclose(metrics.cutoff, 0.8)]

for level in ["chromosome", "embryo"]:
    g = m[m.level == level]

    plt.figure(figsize=(11, 5))
    sns.barplot(
        data=g,
        x="condition", y="F2",
        hue="policy", order=ORDER
    )
    plt.xticks(rotation=30, ha="right")
    plt.ylim(0, 1)
    plt.title(f"Recall-prioritized F2: {level}")
    save(f"05_F2_{level}")

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=g,
        x="specificity", y="sensitivity",
        hue="condition", style="policy",
        s=100
    )
    plt.xlim(-0.03, 1.03)
    plt.ylim(-0.03, 1.03)
    plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )
    plt.title(f"Sensitivity-specificity trade-off: {level}")
    save(f"06_tradeoff_{level}")

for level in ["chromosome", "embryo"]:
    for policy in [
        "positive_calls_only",
        "refer_uncertain"
    ]:
        g = primary_cost[
            (primary_cost.level == level)
            & (primary_cost.policy == policy)
        ]

        mat = g.pivot(
            index="condition",
            columns="FN_cost",
            values="total_cost"
        ).reindex(ORDER)

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            mat, annot=True, fmt="g",
            cmap="YlOrRd"
        )
        plt.title(f"Illustrative cost: {level}, {policy}")
        save(f"07_cost_{level}_{policy}")

g = primary[primary.truth_abnormal].copy()

g["event"] = (
    g["sample"].astype(str)
    + " | "
    + g["chromosome"].astype(str)
    + " | CN="
    + g.expected_CN.astype(str)
)

mat = g.pivot(
    index="event",
    columns="condition",
    values="predicted_CN"
).reindex(columns=ORDER)

plt.figure(figsize=(13, 5))
sns.heatmap(
    mat.fillna(-1),
    annot=True, fmt="g",
    cmap="coolwarm", center=2
)
plt.title("Predicted CN of known events (-1 = no call)")
plt.xticks(rotation=30, ha="right")
save("08_individual_pathologies")

g = referral[
    np.isclose(referral.cutoff, 0.8)
    & (referral.level == "embryo")
]

plt.figure(figsize=(10, 5))
sns.barplot(
    data=g,
    x="condition",
    y="referral_fraction",
    order=ORDER
)
plt.xticks(rotation=30, ha="right")
plt.ylim(0, 1)
plt.title("Embryo-level referral burden")
save("09_referral_burden")

# 8. Final report

print("\n=== EXACT PATHOLOGY DETECTION ===")

print(a[[
    "exact_TP",
    "definite_FN",
    "abnormal_no_calls",
    "wrong_abnormal_CN",
    "exact_F2"
]].round(4).to_string())

print("\n=== EMBRYO LEVEL ===")

print(m[m.level == "embryo"][[
    "condition", "policy",
    "TP", "FP", "FN",
    "sensitivity", "specificity", "F2",
    "definite_FN", "abnormal_no_calls"
]].round(4).to_string(index=False))

print("\n=== BEST COST-SENSITIVE CONDITIONS ===")

print(primary_cost[
    primary_cost.total_cost == best
].to_string(index=False))

print("\n=== DIAGNOSTIC ERROR ANALYSIS COMPLETE ===")

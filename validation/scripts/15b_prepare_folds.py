from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path.home() / "validation"
OUT = ROOT / "results/extended_validation"

d = pd.read_csv(OUT / "01_cohort_inventory.csv")

assert d["sample"].is_unique

N_SPLITS = 8
N_REPEATS = 5
SEED = 42

audit = []

for cohort, flag, expected in [
    ("regional", "regional_candidate", 78),
    ("cnv", "cnv_candidate", 66)
]:

    sub = d[d[flag]].copy()
    sub = sub.sort_values("sample").reset_index(drop=True)

    assert len(sub) == expected

    y = sub["is_euploid"].astype(int).to_numpy()

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=SEED
    )

    rows = []

    for i, (train, test) in enumerate(
        cv.split(np.zeros(len(sub)), y)
    ):

        repeat = i // N_SPLITS + 1
        fold = i % N_SPLITS + 1

        assert not set(train) & set(test)
        assert len(train) + len(test) == len(sub)

        for role, indices in [
            ("train", train),
            ("test", test)
        ]:

            for j in indices:

                r = sub.iloc[j]

                rows.append({
                    "cohort": cohort,
                    "round": i+1,
                    "repeat": repeat,
                    "fold": fold,
                    "sample": r["sample"],
                    "role": role,
                    "is_euploid": r["is_euploid"],
                    "category": r["category"],
                    "sex": r["sex"],
                    "B_group": r["B_group"],
                    "discovery_pilot": r["discovery_pilot"]
                })

        audit.append({
            "cohort": cohort,
            "round": i+1,
            "repeat": repeat,
            "fold": fold,
            "n_train": len(train),
            "n_test": len(test),
            "train_euploid": int(y[train].sum()),
            "test_euploid": int(y[test].sum()),
            "train_abnormal": int((1-y[train]).sum()),
            "test_abnormal": int((1-y[test]).sum())
        })

    res = pd.DataFrame(rows)

    test = res[res.role == "test"]

    assert test.groupby("sample").size().eq(5).all()

    assert test.groupby(
        ["repeat","sample"]
    ).size().eq(1).all()

    assert res["round"].nunique() == 40

    res.to_csv(
        OUT/f"03_folds_{cohort}.csv",
        index=False
    )

    # Separate discovery / held-out validation split.
    fixed = sub.copy()

    fixed["role"] = np.where(
        fixed.discovery_pilot,
        "discovery",
        "validation"
    )

    assert fixed.discovery_pilot.sum() == 10

    fixed.to_csv(
        OUT/f"04_fixed_split_{cohort}.csv",
        index=False
    )

    print(f"\n=== {cohort.upper()} ===")
    print("Samples:", len(sub))
    print("Rounds:", res["round"].nunique())
    print("Test appearances per sample: 5")

    print("\nFixed split:")
    print(pd.crosstab(
        fixed.role, fixed.is_euploid
    ).to_string())

    print("\nCategory distribution:")
    print(sub.category.value_counts().to_string())

audit = pd.DataFrame(audit)

assert len(audit) == 80
assert (audit.test_abnormal > 0).all()
assert (audit.test_euploid > 0).all()

audit.to_csv(
    OUT/"05_fold_audit.csv",
    index=False
)

print("\n=== FOLD AUDIT ===")
print(audit.to_string(index=False))

print("\n=== CROSS-VALIDATION SPLITS COMPLETE ===")

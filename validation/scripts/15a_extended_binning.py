from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from bisect import bisect_left
import random
import numpy as np
import pandas as pd
import pysam

ROOT = Path.home() / "validation"
PILOT = ROOT / "results/cnv_pilot"
OUT = ROOT / "results/extended_validation"
COUNTS = OUT / "bin_counts"
COUNTS.mkdir(parents=True, exist_ok=True)

WORKERS = 6
THRESHOLDS = np.array([.20, .25, .30, .50, .80, 1.00])
SEEDS = [101, 202, 303, 404, 505]

BINS = pd.read_csv(
    ROOT / "ginkgo/genomes/hg19/original/variable_500000_150_bowtie",
    sep="\t"
)

assert len(BINS) == 5452

BINS["START"] = (
    BINS.groupby("CHR")["END"].shift(fill_value=0) + 1
)

BOUNDARIES = {}
for chrom, d in BINS.groupby("CHR", sort=False):
    BOUNDARIES[chrom] = (
        d.index[0],
        d.END.astype(int).tolist()
    )

N = len(BINS)

def fingerprint(p):
    s = Path(p).stat()
    return s.st_size, s.st_mtime_ns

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

def eligible(r):
    return (
        not r.is_unmapped
        and not r.is_secondary
        and not r.is_supplementary
        and r.reference_name in BOUNDARIES
    )

def process(row):
    s = row["sample"]
    paths = [
        row["raw_path"],
        row["scores_path"],
        row["filtered_path"]
    ]
    before = [fingerprint(p) for p in paths]

    scores = pd.read_csv(paths[1], dtype=str)
    assert scores.shape[1] == 2

    ids = scores.iloc[:, 0]
    assert ids.is_unique
    assert ids.str.fullmatch(r"\d{8}").all()

    ids = ids.astype(np.int64).to_numpy()
    values = pd.to_numeric(
        scores.iloc[:, 1], errors="raise"
    ).to_numpy()

    assert np.isfinite(values).all()
    assert ((values >= 0) & (values <= 1)).all()

    lookup = np.full(ids.max() + 1, np.nan)
    lookup[ids] = values
    del scores, ids, values

    raw = np.zeros(N, dtype=np.int64)
    hist = np.zeros((len(THRESHOLDS), N), dtype=np.int64)

    seen = 0

    with pysam.AlignmentFile(paths[0], "rb") as bam, \
         pysam.AlignmentFile(paths[2], "rb") as filtered:

        fi = (
            r for r in filtered.fetch(until_eof=True)
            if eligible(r)
        )

        for rid, r in enumerate(bam.fetch(until_eof=True)):
            score = lookup[rid] if rid < len(lookup) else np.nan
            valid_score = np.isfinite(score)

            if valid_score:
                seen += 1

            if not eligible(r):
                continue

            offset, ends = BOUNDARIES[r.reference_name]

            # Preserve the previous Ginkgo BED-start convention.
            local = bisect_left(ends, r.reference_start)

            assert local < len(ends), (s, r.reference_name)

            b = offset + local
            raw[b] += 1

            if not valid_score:
                continue

            if score <= .20:
                f = next(fi, None)
                assert f is not None
                assert f.query_name == f"{rid:08d}"
                assert signature(r) == signature(f)

            t = np.searchsorted(
                THRESHOLDS, score, side="left"
            )
            assert t < len(THRESHOLDS)
            hist[t, b] += 1

        assert next(fi, None) is None

    assert seen == np.isfinite(lookup).sum()
    assert before == [fingerprint(p) for p in paths]

    cumulative = np.cumsum(hist, axis=0)

    assert (cumulative[-1] <= raw).all()

    data = BINS[["CHR", "START", "END"]].copy()
    data["raw"] = raw

    for i, t in enumerate(THRESHOLDS):
        data[f"threshold_{round(t*100):03d}"] = cumulative[i]

    strict = cumulative[0]

    for seed in SEEDS:
        rng = np.random.default_rng(seed)

        matched = rng.multivariate_hypergeometric(
            raw, int(strict.sum())
        )

        assert matched.sum() == strict.sum()
        assert (matched <= raw).all()

        data[f"random_{seed}"] = matched

        chr_matched = np.zeros(N, dtype=np.int64)

        for chrom, d in BINS.groupby("CHR", sort=False):
            idx = d.index.to_numpy()
            k = int(strict[idx].sum())

            if k:
                chr_matched[idx] = rng.multivariate_hypergeometric(
                    raw[idx], k
                )

            assert chr_matched[idx].sum() == k

        assert chr_matched.sum() == strict.sum()
        assert (chr_matched <= raw).all()

        data[f"chromosome_matched_{seed}"] = chr_matched

    if row["discovery_pilot"]:
        for condition in [
            "raw",
            *[
                f"threshold_{round(t*100):03d}"
                for t in THRESHOLDS
            ]
        ]:
            p = PILOT / "ginkgo" / condition / f"{s}.counts"

            old = pd.read_csv(
                p, sep="\t"
            ).iloc[:, 0].to_numpy()

            new = data[condition].to_numpy()

            assert np.array_equal(old, new), (
                s, condition,
                "different bins",
                int((old != new).sum())
            )

    tmp = COUNTS / f"{s}.tmp.csv"
    data.to_csv(tmp, index=False)
    tmp.replace(COUNTS / f"{s}.csv")

    print(
        f"{s}: PASS | raw={raw.sum():,} | "
        f"strict={strict.sum():,} | "
        f"scored={cumulative[-1].sum():,}",
        flush=True
    )

    return {
        "sample": s,
        "raw": int(raw.sum()),
        "strict": int(strict.sum()),
        "scored": int(cumulative[-1].sum()),
        "pilot_equivalence": bool(row["discovery_pilot"]),
        "status": "PASS"
    }

def main():
    cohort = pd.read_csv(OUT / "01_cohort_inventory.csv")
    cohort = cohort[cohort.regional_candidate].copy()

    pilot = cohort[cohort.discovery_pilot]
    remaining = cohort[~cohort.discovery_pilot]

    assert len(pilot) == 10
    assert len(cohort) == 78

    audit = []

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:

        print("=== PILOT EQUIVALENCE CHECK ===", flush=True)

        for result in pool.map(
            process, pilot.to_dict("records")
        ):
            audit.append(result)

        print(
            "=== ALL 10 PILOT SAMPLES MATCH GINKGO ===",
            flush=True
        )

        print("=== EXTENDED COHORT ===", flush=True)

        for result in pool.map(
            process, remaining.to_dict("records")
        ):
            audit.append(result)

            pd.DataFrame(audit).to_csv(
                OUT / "02_binning_audit.csv", index=False
            )

    assert len(audit) == len(cohort)

    print("Successful samples:", len(audit))
    print("=== EXTENDED BINNING COMPLETE ===")

if __name__ == "__main__":
    main()

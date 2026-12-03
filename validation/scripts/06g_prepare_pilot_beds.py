from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor
import hashlib
import random
import json
import numpy as np
import pandas as pd
import pysam

BASE = Path.home() / "validation"
OUT = BASE / "results/cnv_pilot"

CHROMS = {
    f"chr{i}" for i in range(1, 23)
} | {"chrX", "chrY"}

THRESHOLDS = [.20, .25, .30, .50, .80, 1.00]
SEED = 42
WORKERS = 2


def eligible(r):
    return (
        not r.is_unmapped
        and not r.is_secondary
        and not r.is_supplementary
        and r.reference_name in CHROMS
    )


def bed_line(r):
    strand = "-" if r.is_reverse else "+"
    return (
        f"{r.reference_name}\t"
        f"{r.reference_start}\t"
        f"{r.reference_end}\t"
        f"{r.query_name}\t"
        f"{r.mapping_quality}\t"
        f"{strand}\n"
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


def fingerprint(path):
    s = Path(path).stat()
    return s.st_size, s.st_mtime_ns


def prepare_sample(sample, rows):

    rows = pd.DataFrame(rows).set_index("condition")
    raw = rows.loc["raw"]

    raw_path = raw["raw_bam"]
    score_path = raw["scores_csv"]
    filtered_path = raw["filtered_bam_020"]

    sources = [raw_path, score_path, filtered_path]
    before = [fingerprint(p) for p in sources]

    expected = rows["expected_reads"].astype(int).to_dict()

    paths = {
        c: Path(p)
        for c, p in rows["bed_path"].items()
    }

    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)

    temporary = {
        c: p.with_suffix(".bed.tmp")
        for c, p in paths.items()
    }

    print(f"[{sample}] Loading scores", flush=True)

    scores = pd.read_csv(
        score_path,
        dtype=str
    )

    assert scores.shape[1] == 2, (
        f"{sample}: unexpected score columns "
        f"{scores.columns.tolist()}"
    )

    ids = scores.iloc[:, 0]
    values = pd.to_numeric(
        scores.iloc[:, 1], errors="raise"
    ).to_numpy(dtype=np.float64)

    assert ids.str.fullmatch(r"\d{8}").all()
    assert ids.is_unique
    assert np.isfinite(values).all()
    assert ((values >= 0) & (values <= 1)).all()

    numeric_ids = ids.astype(np.int64).to_numpy()

    lookup = np.full(
        numeric_ids.max() + 1,
        np.nan,
        dtype=np.float64
    )

    lookup[numeric_ids] = values

    del scores, ids, numeric_ids, values

    matched_indices = set(
        random.Random(SEED).sample(
            range(expected["raw"]),
            expected["depth_matched_020"]
        )
    )

    counts = {c: 0 for c in paths}
    raw_index = 0
    total_records = 0
    scored_records_seen = 0

    print(f"[{sample}] Scanning BAM", flush=True)

    try:
        with ExitStack() as stack:

            handles = {
                c: stack.enter_context(
                    open(p, "w", buffering=1024*1024)
                )
                for c, p in temporary.items()
            }

            bam = stack.enter_context(
                pysam.AlignmentFile(raw_path, "rb")
            )

            filtered = stack.enter_context(
                pysam.AlignmentFile(filtered_path, "rb")
            )

            filtered_iter = (
                r for r in filtered.fetch(until_eof=True)
                if eligible(r)
            )

            for read_id, r in enumerate(
                bam.fetch(until_eof=True)
            ):

                total_records += 1

                score = (
                    lookup[read_id]
                    if read_id < len(lookup)
                    else np.nan
                )

                if np.isfinite(score):
                    scored_records_seen += 1

                if not eligible(r):
                    continue

                line = bed_line(r)

                handles["raw"].write(line)
                counts["raw"] += 1

                if raw_index in matched_indices:
                    handles["depth_matched_020"].write(line)
                    counts["depth_matched_020"] += 1

                raw_index += 1

                if not np.isfinite(score):
                    continue

                if score <= .20:

                    f = next(filtered_iter, None)

                    assert f is not None, (
                        f"{sample}: filtered BAM too short"
                    )

                    assert f.query_name == f"{read_id:08d}", (
                        f"{sample}: filtered ID mismatch"
                    )

                    assert signature(r) == signature(f), (
                        f"{sample}: filtered alignment mismatch"
                    )

                for t in THRESHOLDS:
                    if score <= t:

                        condition = (
                            f"threshold_{round(t*100):03d}"
                        )

                        handles[condition].write(line)
                        counts[condition] += 1

            assert next(filtered_iter, None) is None, (
                f"{sample}: extra filtered records"
            )

        assert scored_records_seen == np.isfinite(lookup).sum(), (
            f"{sample}: score IDs outside BAM"
        )

        for condition, n in counts.items():
            assert n == expected[condition], (
                f"{sample} {condition}: "
                f"expected {expected[condition]}, got {n}"
            )

        assert counts["threshold_020"] == counts[
            "depth_matched_020"
        ]

        after = [fingerprint(p) for p in sources]

        assert before == after, (
            f"{sample}: source files changed during processing"
        )

        for condition in paths:
            temporary[condition].replace(paths[condition])

    except Exception:
        for p in temporary.values():
            p.unlink(missing_ok=True)
        raise

    audit = []

    for condition, path in paths.items():
        audit.append({
            "sample": sample,
            "condition": condition,
            "expected_reads": expected[condition],
            "actual_reads": counts[condition],
            "bed_path": str(path),
            "size_mb": path.stat().st_size / 1e6,
            "status": "PASS"
        })

    print(
        f"[{sample}] PASS | "
        f"raw={counts['raw']:,} | "
        f"filtered={counts['threshold_020']:,}",
        flush=True
    )

    return audit


def main():

    manifest = pd.read_csv(
        OUT / "experiment_manifest.csv"
    )

    assert len(manifest) == 80
    assert manifest["run_id"].is_unique

    jobs = [
        (sample, sub.to_dict("records"))
        for sample, sub in manifest.groupby("sample")
    ]

    all_audit = []
    errors = []

    print("=== PILOT BED PREPARATION ===", flush=True)
    print("Samples:", len(jobs), flush=True)
    print("Workers:", WORKERS, flush=True)

    with ProcessPoolExecutor(
        max_workers=WORKERS
    ) as executor:

        futures = {
            sample: executor.submit(
                prepare_sample, sample, rows
            )
            for sample, rows in jobs
        }

        for sample, future in futures.items():
            try:
                all_audit.extend(future.result())
            except Exception as e:
                errors.append({
                    "sample": sample,
                    "error": repr(e)
                })
                print(
                    f"[{sample}] ERROR: {e}",
                    flush=True
                )

    audit = pd.DataFrame(all_audit)

    audit.to_csv(
        OUT / "bed_preparation_audit.csv",
        index=False
    )

    pd.DataFrame(
        errors, columns=["sample", "error"]
    ).to_csv(
        OUT / "bed_preparation_errors.csv",
        index=False
    )

    print("\n=== FINAL CHECK ===")

    print("Successful BED files:", len(audit))
    print("Failed samples:", len(errors))

    if not audit.empty:
        print(
            "Total BED size (GB):",
            round(audit["size_mb"].sum()/1000, 3)
        )

        print(audit.groupby("condition").agg(
            files=("sample", "size"),
            total_reads=("actual_reads", "sum"),
            median_reads=("actual_reads", "median")
        ).to_string())

    assert not errors, "Some samples failed"
    assert len(audit) == 80

    manifest["status"] = "bed_ready"

    manifest.to_csv(
        OUT / "experiment_manifest_bed_ready.csv",
        index=False
    )

    print("\n=== PILOT BED PREPARATION COMPLETE ===")


if __name__ == "__main__":
    main()

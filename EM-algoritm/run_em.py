#!/usr/bin/env python3
"""
Пакетный запуск ThreeComponentCelFiEISH (celfie_ish.py) по всем CSV из epireads_out/.

Сохраняет:
- <out_dir>/<sample_id>_em.csv  — поридовые вероятности (p_fetal_em, p_maternal_em, p_unknown_em и др.)
- <out_dir>/em_summary.csv      — сводка долей alpha по всем образцам

Уже посчитанные файлы (*_em.csv) автоматически пропускаются.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from celfie_ish import ThreeComponentCelFiEISH


def subset_atlas_for_sample(epiread_df: pd.DataFrame, atlas_df: pd.DataFrame) -> pd.DataFrame:
    """Оставляет в атласе только CpG, реально встретившиеся в текущем образце (ускоряет EM в 10-20x)."""
    used_ids = set()
    for s in epiread_df["cpg_ids"].dropna():
        s_str = str(s).strip()
        if s_str:
            for tok in s_str.split(","):
                used_ids.add(int(tok))
    return atlas_df[atlas_df["cpg_id"].isin(used_ids)].reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Запуск ThreeComponentCelFiEISH по папке epireads_out/")
    p.add_argument("--epireads-dir", required=True, help="Папка с CSV от bam_em_parser.py")
    p.add_argument("--atlas", required=True, help="Путь к atlas.csv")
    p.add_argument("--out-dir", required=True, help="Папка для сохранения результатов EM")
    p.add_argument("--n-components", type=int, default=3, choices=[2, 3])
    p.add_argument("--min-cpg", type=int, default=1)
    p.add_argument("--max-iter", type=int, default=200)
    p.add_argument("--n-restarts", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    epireads_dir = Path(args.epireads_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Загружаю атлас: {args.atlas} ...")
    atlas_df = pd.read_csv(args.atlas)
    print(f"[INFO] В атласе {len(atlas_df)} CpG.")

    csv_files = sorted(epireads_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"В папке {epireads_dir} не найдено *.csv файлов.")

    summary_rows = []
    for csv_path in csv_files:
        sample_id = csv_path.stem
        out_csv = out_dir / f"{sample_id}_em.csv"

        if out_csv.exists() and out_csv.stat().st_size > 0:
            print(f"[SKIP] {sample_id}: уже готов ({out_csv.name})")
            continue

        epiread_df = pd.read_csv(
            csv_path,
            dtype={"read_id": str, "chrom": str, "cpg_ids": str, "pattern": str, "sample_id": str},
        )
        if epiread_df.empty:
            print(f"[WARN] {sample_id}: пустой файл, пропускаю.")
            continue

        sample_atlas = subset_atlas_for_sample(epiread_df, atlas_df)
        if sample_atlas.empty:
            print(f"[WARN] {sample_id}: 0 совпадений с атласом, пропускаю.")
            continue

        model = ThreeComponentCelFiEISH(
            n_components=args.n_components,
            min_cpg=args.min_cpg,
            max_iter=args.max_iter,
            n_restarts=args.n_restarts,
            seed=args.seed,
        )
        res_df = model.fit_transform_reads(epiread_df, sample_atlas)
        res_df.to_csv(out_csv, index=False)

        a = model.alpha_
        alpha_f = float(a[0])
        alpha_m = float(a[1])
        alpha_u = float(a[2]) if len(a) == 3 else 0.0

        print(
            f"[OK] {sample_id}: valid={model.n_valid_reads_}, iters={model.n_iter_}, "
            f"alpha=[fetal={alpha_f:.3f}, mat={alpha_m:.3f}, unk={alpha_u:.3f}] -> {out_csv.name}"
        )
        summary_rows.append(
            {
                "sample_id": sample_id,
                "n_valid_reads": model.n_valid_reads_,
                "n_excluded_reads": model.n_excluded_reads_,
                "n_iter": model.n_iter_,
                "alpha_fetal": alpha_f,
                "alpha_maternal": alpha_m,
                "alpha_unknown": alpha_u,
                "log_likelihood": model.log_likelihood_,
            }
        )

    if summary_rows:
        summary_path = out_dir / "em_summary.csv"
        new_sum = pd.DataFrame(summary_rows)
        if summary_path.exists() and summary_path.stat().st_size > 0:
            old_sum = pd.read_csv(summary_path)
            new_sum = pd.concat([old_sum, new_sum], ignore_index=True).drop_duplicates(
                subset=["sample_id"], keep="last"
            )
        new_sum.sort_values("sample_id").to_csv(summary_path, index=False)
        print(f"[OK] Сводка сохранена: {summary_path} (образцов: {len(new_sum)})")


if __name__ == "__main__":
    main()

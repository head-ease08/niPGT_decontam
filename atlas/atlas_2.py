#!/usr/bin/env python3
"""
Сборка atlas_ovary.csv (hg19):
- fetal:    GSE49828_WGBS_ICM_methylation_calling.bed.txt.gz
- maternal: Roadmap Epigenomics E097 (Ovary, adult female, hg19) bigWig
"""

from __future__ import annotations

import argparse
import gzip
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import pyBigWig


def read_gse49828_cg(
    gz_path: str | Path,
    min_depth: int = 5,
) -> Dict[str, Dict[int, List[int]]]:
    """Возвращает {chrom: {pos_0based: [meth_sum, depth_sum]}}."""
    by_chrom: Dict[str, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 10 or parts[9].upper() not in ("CPG", "CG"):
                continue

            chrom = parts[0]
            pos_1based = int(parts[1])
            chain = parts[3]
            depth = int(parts[4])
            meth = int(parts[5])

            pos_0based = pos_1based - 1 if chain == "+" else pos_1based - 2
            if pos_0based < 0:
                continue

            rec = by_chrom[chrom][pos_0based]
            rec[0] += meth
            rec[1] += depth

    if min_depth > 1:
        by_chrom = {
            ch: {p: v for p, v in d.items() if v[1] >= min_depth}
            for ch, d in by_chrom.items()
        }
    return by_chrom


def build_atlas(
    fetal_gz: str | Path,
    maternal_meth_bw: str | Path,
    maternal_cov_bw: str | Path,
    out_csv: str | Path,
    min_depth: int = 5,
    min_delta_beta: float = 0.2,
    window_size: int = 1000,
    pseudocount: float = 0.5,
) -> pd.DataFrame:
    print(f"[1/3] Читаю fetal (ICM): {fetal_gz} ...")
    fetal_by_chrom = read_gse49828_cg(fetal_gz, min_depth=min_depth)
    total_fetal = sum(len(d) for d in fetal_by_chrom.values())
    print(f"      CpG с глубиной >= {min_depth}: {total_fetal}")

    print(f"[2/3] Читаю maternal (Ovary E097): {maternal_meth_bw} ...")
    bw_meth = pyBigWig.open(str(maternal_meth_bw))
    bw_cov = pyBigWig.open(str(maternal_cov_bw))
    bw_chroms = set(bw_meth.chroms().keys()) & set(bw_cov.chroms().keys())

    rows = []
    cid = 0

    print("[3/3] Объединяю общие CpG и собираю atlas_ovary.csv ...")
    for chrom in sorted(fetal_by_chrom.keys()):
        if chrom not in bw_chroms:
            continue
        fetal_pos = fetal_by_chrom[chrom]
        if not fetal_pos:
            continue

        # Собираем покрытие и метилирование по координатам, попавшим в ICM (учитывая обе цепи CpG)
        mat_cov: Dict[int, float] = defaultdict(float)
        for start, end, val in bw_cov.intervals(chrom) or []:
            if val is None or val <= 0:
                continue
            for p in range(start, end):
                if p in fetal_pos:
                    mat_cov[p] += float(val)
                elif (p - 1) in fetal_pos:
                    mat_cov[p - 1] += float(val)

        mat_meth: Dict[int, float] = defaultdict(float)
        mat_weight: Dict[int, float] = defaultdict(float)
        for start, end, beta in bw_meth.intervals(chrom) or []:
            if beta is None or beta < 0:
                continue
            for p in range(start, end):
                target = p if p in mat_cov else (p - 1 if (p - 1) in mat_cov else None)
                if target is not None:
                    mat_meth[target] += float(beta)
                    mat_weight[target] += 1.0

        for pos in sorted(mat_cov.keys()):
            m_d = mat_cov[pos]
            w = mat_weight.get(pos, 0.0)
            if m_d < min_depth or w == 0.0:
                continue
            raw_m_beta = mat_meth[pos] / w
            m_m = round(raw_m_beta * m_d)

            f_m, f_d = fetal_pos[pos]
            f_beta = (f_m + pseudocount) / (f_d + 2.0 * pseudocount)
            m_beta = (m_m + pseudocount) / (m_d + 2.0 * pseudocount)
            d_beta = abs(m_beta - f_beta)
            if d_beta < min_delta_beta:
                continue

            rows.append(
                {
                    "cpg_id": cid,
                    "chrom": chrom,
                    "pos": pos,
                    "reg_id": f"{chrom}:{pos // window_size}",
                    "fetal_meth": float(f_m),
                    "fetal_depth": float(f_d),
                    "fetal_beta": float(f_beta),
                    "maternal_meth": float(m_m),
                    "maternal_depth": float(m_d),
                    "maternal_beta": float(m_beta),
                    "delta_beta": float(d_beta),
                }
            )
            cid += 1

    bw_meth.close()
    bw_cov.close()

    atlas_df = pd.DataFrame(rows)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atlas_df.to_csv(out_path, index=False)
    print(f"[OK] Атлас сохранён: {out_path} (информативных CpG: {len(atlas_df)})")
    return atlas_df


def main() -> None:
    p = argparse.ArgumentParser(description="Сборка atlas.csv из ICM (GSE49828) + Ovary E097 (Roadmap hg19)")
    p.add_argument("--fetal", required=True, help="GSE49828_WGBS_ICM_methylation_calling.bed.txt.gz")
    p.add_argument("--maternal-meth", required=True, help="E097_WGBS_FractionalMethylation.bigwig")
    p.add_argument("--maternal-cov", required=True, help="E097_WGBS_ReadCoverage.bigwig")
    p.add_argument("--out", required=True, help="Выходной файл atlas_ovary.csv")
    p.add_argument("--min-depth", type=int, default=5)
    p.add_argument("--min-delta-beta", type=float, default=0.2)
    p.add_argument("--window-size", type=int, default=1000)
    args = p.parse_args()

    build_atlas(
        fetal_gz=args.fetal,
        maternal_meth_bw=args.maternal_meth,
        maternal_cov_bw=args.maternal_cov,
        out_csv=args.out,
        min_depth=args.min_depth,
        min_delta_beta=args.min_delta_beta,
        window_size=args.window_size,
    )


if __name__ == "__main__":
    main()
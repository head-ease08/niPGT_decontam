#!/usr/bin/env python3
"""
Простой парсер BSseeker v2.1.1 BAM/BAI -> epiread_df для ThreeComponentCelFiEISH (celfie_ish.py).

Поддерживает как один BAM-файл (--bam), так и папку с подпапками образцов (--bam-dir),
например /shared/group4/secm_data/PBAT_S4_B1/*.bam.

Выходная таблица содержит колонки:
    bam_idx, read_id, chrom, start, end, flag, cpg_ids, pattern, frag_len, sample_id
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import pysam


def extract_cpg_calls(read: pysam.AlignedSegment, collapse_strands: bool = True) -> List[Tuple[int, int]]:
    """Извлекает (0-based pos CpG, bit 0/1) из тега XM:Z (BSseeker2: X=мет., x=немет.)."""
    if not read.has_tag("XM"):
        return []
    xm = read.get_tag("XM")
    if not isinstance(xm, str) or ("X" not in xm and "x" not in xm):
        return []

    seq_len = len(read.query_sequence) if read.query_sequence else 0
    cigartuples = read.cigartuples or []
    aligned_len = sum(l for op, l in cigartuples if op in (0, 1, 2, 7, 8))

    raw: List[Tuple[int, int]] = []
    if seq_len > 0 and len(xm) == seq_len:
        for qpos, rpos in read.get_aligned_pairs(matches_only=True):
            ch = xm[qpos]
            if ch == "X":
                raw.append((rpos, 1))
            elif ch == "x":
                raw.append((rpos, 0))
    elif aligned_len > 0 and len(xm) == aligned_len:
        xm_i, rpos = 0, read.reference_start
        for op, length in cigartuples:
            if op in (0, 7, 8):  # M, =, X
                for i in range(length):
                    ch = xm[xm_i + i]
                    if ch == "X":
                        raw.append((rpos + i, 1))
                    elif ch == "x":
                        raw.append((rpos + i, 0))
                xm_i += length
                rpos += length
            elif op == 1:  # I
                xm_i += length
            elif op == 2:  # D
                xm_i += length
                rpos += length
            elif op == 3:  # N
                rpos += length
    else:
        for qpos, rpos in read.get_aligned_pairs(matches_only=True):
            if qpos < len(xm):
                ch = xm[qpos]
                if ch == "X":
                    raw.append((rpos, 1))
                elif ch == "x":
                    raw.append((rpos, 0))

    if not raw:
        return []

    # Схлопываем минус-цепь (-FW/-RC или is_reverse) на координату C плюс-цепи (-1)
    is_minus = (
        str(read.get_tag("XO")).startswith("-")
        if read.has_tag("XO")
        else bool(read.is_reverse)
    )
    shift = -1 if (collapse_strands and is_minus) else 0

    calls = sorted((pos + shift, bit) for pos, bit in raw if pos + shift >= 0)
    dedup: List[Tuple[int, int]] = []
    for pos, bit in calls:
        if not dedup or dedup[-1][0] != pos:
            dedup.append((pos, bit))
    return dedup


def parse_bam_for_em(
    bam_path: str | Path,
    atlas_df: Optional[pd.DataFrame] = None,
    sample_id: Optional[str] = None,
    min_mapq: int = 20,
    min_cpg: int = 1,
    chroms: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Парсит один индексированный BAM (.bam + .bai) в epiread_df для ThreeComponentCelFiEISH.

    - Если передан atlas_df (колонки: chrom, pos, cpg_id), маппит CpG на его cpg_id.
    - Если atlas_df=None, присваивает cpg_id автоматически и возвращает cpg_index_df.
    - Сохраняет bam_idx (0-based индекс записи в BAM при обходе без --chroms) и координаты
      (chrom, start, end, flag) для однозначного сопоставления с исходным BAM / id_bam.
    """
    bam_path = Path(bam_path)
    sample_id = sample_id or bam_path.stem

    cpg_lookup: Optional[Dict[Tuple[str, int], int]] = None
    if atlas_df is not None:
        cpg_lookup = {
            (str(c), int(p)): int(cid)
            for c, p, cid in zip(atlas_df["chrom"], atlas_df["pos"], atlas_df["cpg_id"])
        }

    denovo_cpg: Dict[Tuple[str, int], int] = {}
    rows: List[Dict[str, object]] = []

    with pysam.AlignmentFile(str(bam_path), "rb") as bam:
        if chroms:
            reads_iter = (r for c in chroms if c in bam.references for r in bam.fetch(c))
        else:
            reads_iter = bam.fetch(until_eof=True)

        for bam_idx, read in enumerate(reads_iter):
            if (
                read.is_unmapped
                or read.is_secondary
                or read.is_supplementary
                or read.is_qcfail
                or read.is_duplicate
                or read.mapping_quality < min_mapq
            ):
                continue
            # BSseeker2: XS == 1 означает неполную бисульфитную конверсию
            if read.has_tag("XS") and read.get_tag("XS") == 1:
                continue

            calls = extract_cpg_calls(read)
            if not calls:
                continue

            chrom = read.reference_name
            mapped: List[Tuple[int, int]] = []
            if cpg_lookup is not None:
                for pos, bit in calls:
                    cid = cpg_lookup.get((chrom, pos))
                    if cid is not None:
                        mapped.append((cid, bit))
            else:
                for pos, bit in calls:
                    key = (chrom, pos)
                    cid = denovo_cpg.get(key)
                    if cid is None:
                        cid = len(denovo_cpg)
                        denovo_cpg[key] = cid
                    mapped.append((cid, bit))

            if len(mapped) < min_cpg:
                continue

            # Только прямое (single-end) прочтение: не используем template_length
            frag_len = float(read.reference_length or read.query_length or 0)

            rows.append(
                {
                    "bam_idx": bam_idx,
                    "read_id": str(read.query_name),
                    "chrom": str(chrom),
                    "start": int(read.reference_start),
                    "end": int(read.reference_end) if read.reference_end is not None else -1,
                    "flag": int(read.flag),
                    "cpg_ids": ",".join(str(cid) for cid, _ in mapped),
                    "pattern": "".join("1" if bit else "0" for _, bit in mapped),
                    "frag_len": frag_len,
                    "sample_id": sample_id,
                }
            )

    epiread_df = pd.DataFrame(
        rows,
        columns=[
            "bam_idx",
            "read_id",
            "chrom",
            "start",
            "end",
            "flag",
            "cpg_ids",
            "pattern",
            "frag_len",
            "sample_id",
        ],
    )
    cpg_index_df = (
        pd.DataFrame(
            [{"cpg_id": cid, "chrom": c, "pos": p} for (c, p), cid in denovo_cpg.items()],
            columns=["cpg_id", "chrom", "pos"],
        ).sort_values("cpg_id").reset_index(drop=True)
        if atlas_df is None
        else None
    )
    return epiread_df, cpg_index_df


def _save_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def main() -> None:
    p = argparse.ArgumentParser(description="Парсер BSseeker2 BAM/BAI -> epiread_df для EM")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--bam", help="Путь к одному .bam файлу")
    src.add_argument("--bam-dir", help="Корневая папка с подпапками образцов (например, /shared/group4/secm_data)")
    p.add_argument("--out", required=True, help="Выходной файл (для --bam) или папка для результатов (для --bam-dir)")
    p.add_argument("--atlas", default=None, help="CSV атласа (chrom, pos, cpg_id)")
    p.add_argument("--fmt", default="csv", choices=["csv", "parquet"], help="Формат файлов при --bam-dir")
    p.add_argument("--sample-id", default=None, help="ID образца (только для --bam)")
    p.add_argument("--min-mapq", type=int, default=20)
    p.add_argument("--min-cpg", type=int, default=1)
    p.add_argument("--chroms", nargs="*", default=None, help="Опционально: список хромосом")
    args = p.parse_args()

    atlas_df = pd.read_csv(args.atlas) if args.atlas else None

    if args.bam:
        epiread_df, cpg_index_df = parse_bam_for_em(
            bam_path=args.bam,
            atlas_df=atlas_df,
            sample_id=args.sample_id,
            min_mapq=args.min_mapq,
            min_cpg=args.min_cpg,
            chroms=args.chroms,
        )
        out_path = Path(args.out)
        _save_df(epiread_df, out_path)
        print(f"[OK] {out_path.name}: {len(epiread_df)} ридов")
        if cpg_index_df is not None:
            idx_path = out_path.with_name(f"{out_path.stem}_cpg_index.csv")
            _save_df(cpg_index_df, idx_path)
            print(f"[OK] {idx_path.name}: {len(cpg_index_df)} CpG")
        return

    # Пакетный режим: обходим все подпапки вида PBAT_S4_B1/*.bam (без записи в исходную папку)
    bam_dir = Path(args.bam_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    bam_files = sorted(bam_dir.rglob("*.bam"))
    if not bam_files:
        raise FileNotFoundError(f"В папке {bam_dir} не найдено ни одного .bam файла.")

    for bam_path in bam_files:
        # Берём имя папки образца (например, PBAT_S4_B1), если BAM лежит в подпапке
        sample_id = bam_path.parent.name if bam_path.parent != bam_dir else bam_path.stem
        epiread_df, cpg_index_df = parse_bam_for_em(
            bam_path=bam_path,
            atlas_df=atlas_df,
            sample_id=sample_id,
            min_mapq=args.min_mapq,
            min_cpg=args.min_cpg,
            chroms=args.chroms,
        )
        out_path = out_dir / f"{sample_id}.{args.fmt}"
        _save_df(epiread_df, out_path)
        print(f"[OK] {sample_id} ({bam_path.name}): {len(epiread_df)} ридов -> {out_path}")
        if cpg_index_df is not None:
            _save_df(cpg_index_df, out_dir / f"{sample_id}_cpg_index.csv")


if __name__ == "__main__":
    main()
# Methylation-Based Decontamination Bias in niPGT

**Author:** Serafima Karimova
**Project:** Bioinformatics Hackathon BHT'26 — Case 4

## Research objective

Investigation of systematic biases introduced by
methylation-based DNA decontamination in non-invasive
preimplantation genetic testing (niPGT) and their
downstream impact on CNV detection.

## Dataset

- 193 available sequencing samples
- 78 samples with validated DECENT-plus outputs
- 66 embryos included in extended CNV evaluation
- 1,122 extended CNV profiles
- 2.66 million informative CpG sites

Original dataset:
https://ngdc.cncb.ac.cn/gsa-human/browse/HRA000332

## Analytical workflow

1. Dataset QC and karyotype annotation
2. Read-level identity verification
3. Threshold sensitivity and information loss
4. Chromosome-specific retention bias
5. Y-chromosome validation
6. Ginkgo CNV benchmarking
7. Multi-seed downsampling controls
8. Regional bias mapping
9. Multivariable regression and feature ablation
10. Diagnostic error analysis
11. Extended cohort validation
12. ICM-cumulus methylation atlas integration

## Key findings

- Median read retention at threshold 0.2: 4.24%.
- Extended chromosome-level CNV concordance:
  raw 81.1%, random depth-matched 74.9%,
  chromosome-matched 30.2%, threshold 0.2 28.7%.
- Regional bias maps trained on 10 embryos achieved
  median Spearman rho = 0.846 on 68 held-out embryos.
- Adjusted CpG density association: rho = 0.425.
- Methylation atlas integration improved held-out
  correlation by 0.061 and reduced MAE by 0.044.

These findings suggest that sequencing depth alone
does not explain downstream CNV deterioration.

## Repository structure

- scripts/ — 29 analysis scripts
- results/ — 70 selected statistical tables
- figures/ — 15 selected visualizations
- patches/ — modified Ginkgo components
- docs/ — computational environment information
- requirements.txt — Python dependencies

## Computational environment

Python, R, pysam, NumPy, pandas, SciPy, scikit-learn,
statsmodels, matplotlib, samtools and Ginkgo.

## Limitations

This is exploratory research. Read retention does
not directly measure fetal DNA recovery. Y-chromosome
retention is a biological proxy, not ground truth.
Methylation associations do not establish causality.
Extended CNV comparisons are descriptive.
Repeated CV folds are not independent replicates.

Scripts retain server-specific paths and require
external datasets and reference files.
Large intermediate files are not included.

## Acknowledgements

Conducted as part of the BHT'26 team project.

Team repository:
https://github.com/head-ease08/niPGT_decontam

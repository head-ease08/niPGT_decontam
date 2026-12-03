from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.home()/"validation"
OUT = ROOT/"results/extended_validation/atlas"
OUT.mkdir(parents=True,exist_ok=True)

d = pd.read_csv(
    Path.home()/
    "shared_groups/group4/atlas_2/atlas_icm_cumulus_hg19.csv"
)

ann = pd.read_csv(
    ROOT/"results/cnv_pilot/gc_cpg/annotated_bins.csv"
)

donors = [
    "beta_GSM8271492",
    "beta_GSM8271493",
    "beta_GSM8271494"
]

d["signed_delta"] = (
    d.maternal_beta-d.fetal_beta
)

d["abs_delta"] = d.signed_delta.abs()

print("Absolute delta consistency:",
      np.allclose(d.delta_beta,d.abs_delta))

print("Signed delta distribution:")
print(d.signed_delta.describe())

print("Maternal hypermethylated:",
      (d.signed_delta>0).mean())

print("Maternal hypomethylated:",
      (d.signed_delta<0).mean())

d["donor_sd"] = d[donors].std(axis=1)
d["donor_range"] = (
    d[donors].max(axis=1)-d[donors].min(axis=1)
)

d["maternal_hyper"] = d.signed_delta>0
d["strong_delta"] = d.abs_delta>=.5

d["bin_id"] = -1

for c,z in d.groupby("chrom"):

    b = ann[ann.CHR==c]

    if b.empty:
        continue

    # Convert 0-based CpG position to 1-based.
    ix = np.searchsorted(
        b.END.to_numpy(),
        z.pos.to_numpy()+1,
        side="left"
    )

    assert (ix<len(b)).all()

    d.loc[z.index,"bin_id"] = b.index.to_numpy()[ix]

assert (d.bin_id>=0).all()

g = d.groupby("bin_id").agg(
    atlas_CpG_count=("cpg_id","size"),
    ICM_beta_mean=("fetal_beta","mean"),
    cumulus_beta_mean=("maternal_beta","mean"),
    signed_delta_mean=("signed_delta","mean"),
    abs_delta_mean=("abs_delta","mean"),
    abs_delta_median=("abs_delta","median"),
    donor_sd_mean=("donor_sd","mean"),
    donor_range_mean=("donor_range","mean"),
    maternal_hyper_fraction=("maternal_hyper","mean"),
    strong_delta_fraction=("strong_delta","mean"),
    ICM_depth_mean=("fetal_depth","mean")
)

res = ann.join(g)

res["atlas_CpG_count"] = (
    res.atlas_CpG_count.fillna(0).astype(int)
)

res["atlas_CpG_per_kb"] = (
    res.atlas_CpG_count/res.bin_length*1000
)

res["atlas_CpG_fraction"] = (
    res.atlas_CpG_per_kb/
    res.CpG_per_kb.replace(0,np.nan)
)

assert res.atlas_CpG_count.sum()==len(d)

res.to_csv(
    OUT/"01_methylation_annotated_bins.csv",
    index=False
)

print("\nTotal bins:",len(res))
print("Bins with atlas CpGs:",
      (res.atlas_CpG_count>0).sum())

print("Bins with >=20 atlas CpGs:",
      (res.atlas_CpG_count>=20).sum())

print("\nAtlas features:")
print(res[g.columns.tolist()+[
    "atlas_CpG_per_kb",
    "atlas_CpG_fraction"
]].describe().to_string())

print("\n=== ATLAS BINNING COMPLETE ===")

#!/usr/bin/env python3
"""
Split-half reliability of the functional connectivity maps used for network mapping, per connectome.

Assumes the subjects of each connectome have been randomly divided into two halves (for the
pain-relevant connectome, after applying its inclusion criterion), and that seeded_connectivity_maps.py
has been run on each half separately (--primary-only: SimBio E-fields, 50 V/m), giving two
connectivity maps per observation.

Method (for one connectome):

1. For each observation, the spatial Pearson correlation between its two half maps (r_same), and its
   mean correlation with the other-half maps of 30 other, randomly chosen observations (r_diff).
   r_diff measures the part of the maps that is common to all stimulation sites.
2. Across observations, the medians of r_same and r_diff give the reliability of the part of a map
   that is specific to its stimulation site: (r_same - r_diff) / (1 - r_diff).
3. This half-cohort value is projected to the full cohort with the Spearman-Brown formula, 2r / (1 + r).

If a reference connectome and its observed correlation are given (in the paper: HCP 7T, rho = 0.55),
the correlation expected in each other connectome from its lower reliability alone is also printed:
rho x sqrt(reliability / reference reliability).

Inputs:

--connectome    name, folder of half A maps, folder of half B maps (repeat for each connectome).
                Each folder holds the <observation_id>.dscalar.nii files of one setting, e.g.
                connectivity_maps_HCP7T_halfA/simbio_thr50

Usage:

python splithalf_reliability.py \
    --connectome HCP7T maps_HCP7T_halfA/simbio_thr50 maps_HCP7T_halfB/simbio_thr50 \
    --connectome HCP3T maps_HCP3T_halfA/simbio_thr50 maps_HCP3T_halfB/simbio_thr50 \
    --connectome PAIN maps_PAIN_halfA/simbio_thr50 maps_PAIN_halfB/simbio_thr50 \
    --reference HCP7T --rho 0.55 --out splithalf_reliability.csv
"""

import argparse
import glob
import os

import nibabel as nib
import numpy as np
import pandas as pd

N_OTHER = 30  # number of other observations used for r_diff
MIN_GRAYORDINATES = 10

def load_maps(folder):
    """Connectivity maps of one half, by observation."""
    return {os.path.basename(f)[:-len(".dscalar.nii")]: np.asarray(nib.load(f).dataobj, dtype=np.float32)[0]
            for f in sorted(glob.glob(os.path.join(folder, "*.dscalar.nii")))}

def spatial_correlation(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < MIN_GRAYORDINATES:
        return np.nan
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else np.nan

def spearman_brown(r):
    return 2 * r / (1 + r)

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--connectome", nargs=3, action="append", required=True,
                    metavar=("NAME", "HALF_A", "HALF_B"))
    ap.add_argument("--reference")
    ap.add_argument("--rho", type=float)
    ap.add_argument("--out", default="splithalf_reliability.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    rows, summary = [], []
    for name, folder_a, folder_b in args.connectome:
        A, B = load_maps(folder_a), load_maps(folder_b)
        observations = sorted(set(A) & set(B))
        r_same, r_diff = [], []
        for o in observations:
            others = [x for x in observations if x != o]
            pick = rng.choice(others, size=min(N_OTHER, len(others)), replace=False)
            r_same.append(spatial_correlation(A[o], B[o]))
            r_diff.append(float(np.nanmean([spatial_correlation(A[o], B[x]) for x in pick])))
            rows.append({"connectome": name, "observation_id": o,
                         "r_same": r_same[-1], "r_diff": r_diff[-1]})
        same, diff = np.nanmedian(r_same), np.nanmedian(r_diff)
        summary.append({"connectome": name, "n_observations": len(observations),
                        "r_same": same, "r_diff": diff,
                        "reliability": spearman_brown((same - diff) / (1 - diff))})
    summary = pd.DataFrame(summary)
    if args.reference is not None and args.rho is not None:
        ref = summary.loc[summary["connectome"] == args.reference, "reliability"].iloc[0]
        summary["expected_rho"] = args.rho * np.sqrt(summary["reliability"] / ref)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

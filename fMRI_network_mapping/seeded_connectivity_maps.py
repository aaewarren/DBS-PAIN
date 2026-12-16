#!/usr/bin/env python3
"""
Functional connectivity maps of DBS stimulation sites, for input to network mapping (see network_mapping.py).

For each observation (one per lead and programming epoch), the E-field is used as a weighted seed
region in the resting-state fMRI data of a connectome, giving one whole-brain connectivity map
per observation.

Assumes E-field .nii.gz files (flipped to the same hemisphere) have already been calculated in Lead-DBS
and warped to the space of the connectome's fMRI data (MNI 6th generation space; 1.6 mm resolution for
the HCP 7T connectome and 2 mm for the HCP 3T and pain-relevant connectomes).

Note that this particular 6th gen MNI space (the FSL default/the standard HCP 91,282 grayordinate space) differs 
from the one used to calculate E-fields in Lead-DBS (which is the MNI ICBM 2009b space). Soooo before running this seeded
connectivity script, the E-fields need to be warped from 2009b to 6th gen space. 

The (nonlinear) warp used to go from 2009b to 6th gen is in this GitHub folder (6thgen_2_2009bInverseComposite.h5). 
The warp was calculated in ANTs (antsRegistration; affine followed by SyN) by registering the MNI 6th-generation T1 template (FSL, 0.5 mm) 
to the MNI 2009b T1 template (0.5 mm). The file is the inverse of that registration, saved as a single composite transform, and is available here:

https://doi.org/10.5281/zenodo.25264863

Method (for one E-field model and threshold):

1. Each observation's E-field is resampled (linear interpolation) to the subcortical voxels of the
   fMRI data (CIFTI/grayordinate format), and values below the threshold are set to zero. The remaining
   values are the seed weights. If fewer than three voxels remain, the next lower threshold (150, 100,
   then 50 V/m) that leaves at least three voxels is used for that observation; if none does, the seed
   is used as it is. An observation with no supra-threshold subcortical voxel gets no map.
2. For each run of each connectome subject, the weighted mean time series of the seed is correlated
   (Pearson) with the time series of every grayordinate, and Fisher z transformed.
3. Maps are averaged across the runs of each subject, then across subjects.

Maps are made for the settings used in network_mapping.py: SimBio E-fields at 50, 100 and 150 V/m,
and OSS-DBS E-fields at 50 V/m (--primary-only: SimBio at 50 V/m only, as for the HCP 3T connectome).

Inputs:

--observations .csv file, one row per observation (lead x programming epoch)
    observation_id       unique identifier of the observation (names its connectivity maps)
    efield_simbio        path to the SimBio E-field, in the space of the connectome's fMRI data
    efield_ossdbs        path to the OSS-DBS E-field, in the space of the connectome's fMRI data

--connectome    .csv file, one row per resting-state fMRI run of the connectome (see connectome_template.csv)
    subject              connectome subject identifier
    dtseries             path to the run's .dtseries.nii file
    surface_left         path to the subject's left midthickness surface (only needed with --fwhm)
    surface_right        path to the subject's right midthickness surface (only needed with --fwhm)

    HCP 7T (166 subjects): one row per subject (rfMRI_REST_7T_Atlas_1.6mm_MSMAll_hp2000_clean_rclean_tclean.dtseries.nii),
    with the subject's 59k_fs_LR midthickness surfaces; --fwhm 2.
    HCP 3T (100 subjects): four rows per subject (<run>_Atlas_MSMAll_hp2000_clean.dtseries.nii for rfMRI_REST1_LR,
    rfMRI_REST1_RL, rfMRI_REST2_LR and rfMRI_REST2_RL), with the subject's 32k_fs_LR midthickness surfaces; --fwhm 2.
    Pain-relevant (77 patients): one row per patient (<subject>_task-rest_space-fsLR_den-91k_desc-denoisedSmoothed_bold.dtseries.nii
    from XCP-D, see PAIN_functional_connectome.sh); no --fwhm, because these data were already smoothed (4 mm) by XCP-D.
    Only patients (not healthy controls or post-surgical follow-up scans) with at least 100 volumes remaining
    after removal of high-motion volumes were listed (volumes with framewise_displacement = 0 in XCP-D's
    <subject>_task-rest_outliers.tsv file).

--fwhm          spatial smoothing (FWHM in mm) applied to each run before the connectivity calculation,
                using wb_command -cifti-smoothing (Connectome Workbench). Default 0 = no smoothing.

Output:

<out>/<E-field model>_thr<threshold>/<observation_id>.dscalar.nii   connectivity map (Fisher z)
<out>/seeds.csv                                                     threshold used and number of seed voxels per map

Usage:

python seeded_connectivity_maps.py --observations observations_1.6mm.csv \
    --connectome HCP7T_runs.csv --fwhm 2 --out connectivity_maps_HCP7T/
"""

import argparse
import os
import subprocess
import tempfile
import warnings

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.image import resample_to_img

warnings.filterwarnings("ignore", category=FutureWarning)

SETTINGS = [("simbio", 50), ("simbio", 100), ("simbio", 150), ("ossdbs", 50)]  # E-field model, threshold (V/m)
THRESHOLDS = [50, 100, 150]
MIN_SEED_VOXELS = 3  # if fewer supra-threshold voxels than this, the next lower threshold is used for that seed.

def subcortical_geometry(dtseries):
    """Volume grid, voxel indices and column indices of the subcortical grayordinates."""
    axis = nib.load(dtseries).header.get_axis(1)
    columns = np.flatnonzero(axis.volume_mask)
    voxels = axis.voxel[columns]
    grid = nib.Nifti1Image(np.zeros(axis.volume_shape, dtype=np.float32), axis.affine)
    return axis, grid, voxels, columns

def efield_at_voxels(path, grid, voxels):
    """E-field magnitude at the subcortical voxels (linear interpolation)."""
    img = resample_to_img(nib.load(path), grid, interpolation="linear",
                          force_resample=False, copy_header=True)
    data = np.asarray(img.dataobj, dtype=np.float32)
    data[~np.isfinite(data)] = 0.0
    data[data < 0] = 0.0
    return data[voxels[:, 0], voxels[:, 1], voxels[:, 2]]

def seed_weights(magnitude, threshold):
    """Supra-threshold E-field as seed weights, and the threshold used."""
    lower = sorted([t for t in THRESHOLDS if t < threshold], reverse=True)
    for t in [threshold] + lower:
        w = magnitude.copy()
        w[w < t] = 0.0
        if (w > 0).sum() >= MIN_SEED_VOXELS:
            return w, t
    w = magnitude.copy()
    w[w < threshold] = 0.0
    return w, threshold

def run_connectivity(dtseries, weights, columns):
    """Fisher z connectivity of every seed (rows of weights) with every grayordinate, for one run."""
    data = nib.load(dtseries).get_fdata(dtype=np.float32)      # time x grayordinates
    data[:, data.std(axis=0) == 0] = 0.0
    seeds = (data[:, columns] @ weights.T) / weights.sum(axis=1)   # time x seeds
    seeds = (seeds - seeds.mean(axis=0)).astype(np.float64)
    data = (data - data.mean(axis=0)).astype(np.float64)
    norms = np.outer(np.sqrt((seeds ** 2).sum(axis=0)), np.sqrt((data ** 2).sum(axis=0)))
    r = ((seeds.T @ data) / np.maximum(norms, 1e-10)).astype(np.float32)
    return np.arctanh(np.clip(r, -0.9999, 0.9999))

def smooth(dtseries, fwhm, surface_left, surface_right, out):
    sigma = fwhm / 2.35482004503 
    subprocess.run(["wb_command", "-cifti-smoothing", dtseries, str(sigma), str(sigma),
                    "COLUMN", out, "-left-surface", surface_left,
                    "-right-surface", surface_right], check=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--observations", required=True)
    ap.add_argument("--connectome", required=True)
    ap.add_argument("--fwhm", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--primary-only", action="store_true")
    args = ap.parse_args()

    obs = pd.read_csv(args.observations)
    runs = pd.read_csv(args.connectome)
    axis, grid, voxels, columns = subcortical_geometry(runs["dtseries"].iloc[0])

    os.makedirs(args.out, exist_ok=True)
    seeds, weights, magnitudes = [], [], {}
    for model, threshold in (SETTINGS[:1] if args.primary_only else SETTINGS):
        for oid, path in zip(obs["observation_id"], obs[f"efield_{model}"]):
            if pd.isna(path):
                continue
            if path not in magnitudes:
                magnitudes[path] = efield_at_voxels(path, grid, voxels)
            w, used = seed_weights(magnitudes[path], threshold)
            seeds.append({"observation_id": oid, "efield_model": model,
                          "threshold_V_per_m": threshold, "threshold_used": used,
                          "n_seed_voxels": int((w > 0).sum())})
            weights.append(w)
    seeds = pd.DataFrame(seeds)
    weights = np.stack(weights)
    valid = weights.sum(axis=1) > 0      # seeds with at least one supra-threshold subcortical voxel

    total = np.zeros((int(valid.sum()), axis.size), dtype=np.float64)
    n_subjects = 0
    for subject, subject_runs in runs.groupby("subject", sort=False):
        z = np.zeros_like(total)
        for run in subject_runs.itertuples():
            if args.fwhm > 0:
                with tempfile.TemporaryDirectory() as tmp:
                    smoothed = os.path.join(tmp, "smoothed.dtseries.nii")
                    smooth(run.dtseries, args.fwhm, run.surface_left, run.surface_right, smoothed)
                    z += run_connectivity(smoothed, weights[valid], columns)
            else:
                z += run_connectivity(run.dtseries, weights[valid], columns)
        total += z / len(subject_runs)
        n_subjects += 1
        print(f"{subject}: done ({n_subjects} subjects)", flush=True)
    mean_z = (total / n_subjects).astype(np.float32)

    for row, z in zip(seeds[valid].itertuples(), mean_z):
        out_dir = os.path.join(args.out, f"{row.efield_model}_thr{row.threshold_V_per_m}")
        os.makedirs(out_dir, exist_ok=True)
        header = nib.Cifti2Header.from_axes(
            [nib.cifti2.ScalarAxis([row.observation_id]), axis])
        nib.save(nib.Cifti2Image(z[np.newaxis, :], header=header),
                 os.path.join(out_dir, f"{row.observation_id}.dscalar.nii"))
    seeds.assign(map_written=valid, n_connectome_subjects=n_subjects).to_csv(
        os.path.join(args.out, "seeds.csv"), index=False)


if __name__ == "__main__":
    main()

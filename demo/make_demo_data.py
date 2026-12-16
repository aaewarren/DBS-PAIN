#!/usr/bin/env python3
"""
Makes the small simulated dataset in this folder, used to demonstrate the three mapping analyses.
Nothing here comes from a patient.

16 simulated patients each have one CM lead and one VPL or VPM lead, each with a test-phase and a
chronic observation (64 observations). Pain relief is simulated so that it depends on where the lead is
for CM leads (more relief closer to a chosen point), and not for VPL or VPM leads.

Written to this folder:

observations.csv        one row per observation (the --observations file of all three analyses)
efields/<model>/        one simulated E-field per observation and E-field model (1 mm, V/m)
connectome.tck          2,500 simulated streamlines passing through the thalamus (for fiber filtering)
fmri/                   simulated resting-state fMRI of four "subjects" (CIFTI, 3 mm voxels around the thalamus)
connectome.csv          list of those fMRI runs (the --connectome file of seeded_connectivity_maps.py)

In the demo the same E-fields are used for all three analyses. In the paper, the E-fields were first
warped from MNI ICBM 2009b space to the space of the fMRI data for network mapping.

Usage (from the top folder of the repository): python demo/make_demo_data.py
"""

import os

import nibabel as nib
import numpy as np
import pandas as pd

OUT = "demo"
rng = np.random.default_rng(2026)

N_PATIENTS = 16
CENTRES = {"CM": (10.0, -19.0, -1.0), "VPL": (17.0, -20.0, 4.0), "VPM": (13.5, -20.0, 1.5)}  # mm, right hemisphere
BEST_SITE = np.array([8.5, -18.0, 0.5])   # CM leads closer to this point have more relief
OUTCOMES = ["VAS_Avg", "VAS_Max", "VAS_Pres", "VAS_Touch"]

def efield(centre, amplitude, spread):
    """Simulated E-field magnitude (V/m) on a 24 mm box of 1 mm voxels around the lead."""
    origin = np.round(centre) - 12
    grid = np.stack(np.meshgrid(*[np.arange(24.0)] * 3, indexing="ij"), axis=-1) + origin
    d = np.linalg.norm(grid - centre, axis=-1)
    data = np.round(400.0 * amplitude / (1.0 + (d / spread) ** 2), 1).astype(np.float32)
    affine = np.eye(4)
    affine[:3, 3] = origin
    return nib.Nifti1Image(data, affine)

rows = []
for p in range(1, N_PATIENTS + 1):
    subject = f"sub-{p:02d}"
    pre = {o: int(rng.integers(5, 10)) for o in OUTCOMES}
    for lead, target in (("E1", "CM"), ("E2", "VPL" if p <= N_PATIENTS // 2 else "VPM")):
        centre = np.array(CENTRES[target]) + rng.normal(0, 1.5, 3)
        if target == "CM":
            relief = 75.0 - 14.0 * np.linalg.norm(centre - BEST_SITE)
        else:
            relief = rng.uniform(0, 60)
        for phase, years, amplitude in (("test", 0.02, 1.0), ("chronic", round(float(rng.uniform(0.5, 2.5)), 2), 1.2)):
            oid = f"{subject}_{lead}_{phase}"
            for model, scale, spread in (("simbio", 1.0, 1.2), ("ossdbs", 0.9, 1.3)):
                os.makedirs(f"{OUT}/efields/{model}", exist_ok=True)
                efield(centre, amplitude * scale, spread).to_filename(f"{OUT}/efields/{model}/{oid}.nii.gz")
            row = {"observation_id": oid, "subject_id": subject, "lead_id": f"{subject}_{lead}", "target": target,
                   "phase": phase, "years_post_surgery": years,
                   "efield_simbio": f"{OUT}/efields/simbio/{oid}.nii.gz",
                   "efield_ossdbs": f"{OUT}/efields/ossdbs/{oid}.nii.gz"}
            for o in OUTCOMES:
                r = float(np.clip(relief + rng.normal(0, 10), -30, 95))
                row[f"pre_{o}"] = pre[o]
                row[f"post_{o}"] = round(pre[o] * (1 - r / 100), 1)
            rows.append(row)
pd.DataFrame(rows).to_csv(f"{OUT}/observations.csv", index=False)

# simulated tractogram: gently curved streamlines, 50-90 mm long, passing within about 8 mm of the thalamus
streamlines = []
for _ in range(2500):
    through = np.array([13.0, -20.0, 1.0]) + rng.normal(0, 4.0, 3)
    direction = rng.normal(0, 1, 3)
    direction /= np.linalg.norm(direction)
    bend = np.cross(direction, rng.normal(0, 1, 3))
    bend /= np.linalg.norm(bend)
    s = np.arange(-0.5, 0.5001, 1.5 / 70) * rng.uniform(50, 90)
    streamlines.append((through + np.outer(s, direction) + np.outer(0.002 * s ** 2, bend)).astype(np.float32))
nib.streamlines.save(nib.streamlines.Tractogram(streamlines, affine_to_rasmm=np.eye(4)), f"{OUT}/connectome.tck")

# simulated fMRI: 3 mm voxels in a box around the thalamus; six spatial patterns shared by all subjects,
# each with its own time course in each subject, plus noise
shape, affine = (14, 14, 10), np.array([[3.0, 0, 0, -21], [0, 3.0, 0, -42], [0, 0, 3.0, -15], [0, 0, 0, 1]])
axis = nib.cifti2.BrainModelAxis.from_mask(np.ones(shape, bool), affine=affine, name="other")
xyz = nib.affines.apply_affine(affine, axis.voxel)
patterns = np.stack([np.exp(-((xyz - c) ** 2).sum(1) / (2 * 8.0 ** 2))
                     for c in xyz[rng.choice(len(xyz), 6, replace=False)]])
os.makedirs(f"{OUT}/fmri", exist_ok=True)
runs = []
for s in range(1, 5):
    data = rng.normal(0, 1, (120, 6)) @ patterns + rng.normal(0, 0.5, (120, len(xyz)))
    header = nib.Cifti2Header.from_axes([nib.cifti2.SeriesAxis(0, 1, 120), axis])
    path = f"{OUT}/fmri/subject-{s}.dtseries.nii"
    nib.save(nib.Cifti2Image(data.astype(np.float32), header=header), path)
    runs.append({"subject": f"subject-{s}", "dtseries": path, "surface_left": "", "surface_right": ""})
pd.DataFrame(runs).to_csv(f"{OUT}/connectome.csv", index=False)

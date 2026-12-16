#!/usr/bin/env python3
"""
Sweet spot mapping for thalamic DBS, using voxel-wise association between local
E-field magnitude and pain relief, tested by leave-one-patient-out cross-validation.

Assumes E-field .nii.gz files (in MNI ICBM 2009b space, flipped to the same hemisphere)
have already been calculated in Lead-DBS.

Method (for one group of leads, outcome, E-field threshold and coverage level):

1. Each observation's E-field (one per lead and programming epoch) is resampled to the reference grid (bb_orig_0p5mm.nii)
2. Coverage mask: voxels where the E-field exceeds the threshold in at least
   the given fraction of patients (a patient's E-fields are combined first, so
   each patient counts once).
3. Voxel-wise t-map: within the coverage mask, percentage pain relief from baseline is regressed on the
   local E-field magnitude, adjusting for total E-field dose (sum of
   supra-threshold E-field) and years since surgery, with
   cluster-robust standard errors clustered by patient.
4. Leave-one-patient-out cross-validation: steps 2-3 are repeated without one
   patient, and each of that patient's E-fields is scored against the resulting
   t-map (mean of E-field multiplied by the voxel-wise t-score over the mask).
5. Scores and relief are averaged within each patient and their association is
   tested via Spearman corr.

Analyses:

Primary = SimBio E-fields, 50 V/m, 25% coverage, all observations; CM and VPL-VPM leads; each outcome.
Sensitivity = CM and VPL-VPM, changing one setting at a time: OSS-DBS E-fields; 100 or 150 V/m; 30% or 35% coverage; chronic follow-up observations only (t-maps are still built from all observations; only the final correlation is restricted to chronic observations).
Subgroup = VPL and VPM leads separately using same settings as in primary analysis.
Pooled = all leads together using same settings as in primary analysis.

p-values are uncorrected. FDR correction across the primary tests of the
sweet spot, fiber filtering, and network mapping analyses is applied separately (not in this script)

Inputs:

--observations .csv file, one row per observation (lead x programming epoch) - an example one included here (see observations_template.csv)
    subject_id           patient identifier
    lead_id              lead identifier
    target               CM, VPL, or VPM
    phase                test or chronic
    years_post_surgery   time of the observation since surgery (years)
    efield_simbio        path to the SimBio E-field
    efield_ossdbs        path to the OSS-DBS E-field
    pre_<outcome>        pre-operative score, for each outcome in OUTCOMES
    post_<outcome>       score at this observation, for each outcome

--reference     .nii file defining the analysis grid (here an empty 0.5 mm grid in MNI ICBM 2009b space
                covering the thalamus and surrounding regions - see bb_orig_0p5mm.nii).

Usage:

python sweetspot_mapping.py --observations observations.csv \
    --reference bb_orig_0p5mm.nii --out results/
"""

import argparse
import json
import os
import warnings

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.image import resample_to_img
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

OUTCOMES = ["VAS_Avg", "VAS_Max", "VAS_Pres", "VAS_Touch"]
GROUPS = {"CM": ["CM"], "VPL-VPM": ["VPL", "VPM"], "VPL": ["VPL"],
          "VPM": ["VPM"], "ALL": ["CM", "VPL", "VPM"]}
PRIMARY = {"model": "simbio", "threshold": 50, "coverage": 0.25,
           "eval_set": "all"}
SENSITIVITY = [("model", "ossdbs"), ("threshold", 100), ("threshold", 150),
               ("coverage", 0.30), ("coverage", 0.35), ("eval_set", "chronic")]
MIN_PATIENTS = 6  # if fewer than six patients, the Spearman correlation (after LOOCV step) is not computed.
MIN_TRAIN_OBS = 6  # if fewer than six observations remain after leaving a patient out, that patient is not scored.

def analysis_plan():
    plan = []
    for outcome in OUTCOMES:
        for group in ("CM", "VPL-VPM"):
            plan.append({**PRIMARY, "group": group, "outcome": outcome,
                         "role": "primary"})
            for key, value in SENSITIVITY:
                plan.append({**PRIMARY, key: value, "group": group,
                             "outcome": outcome, "role": "sensitivity"})
        for group in ("VPL", "VPM"):
            plan.append({**PRIMARY, "group": group, "outcome": outcome,
                         "role": "subgroup"})
        plan.append({**PRIMARY, "group": "ALL", "outcome": outcome,
                     "role": "pooled"})
    return plan

def load_observations(path, group, outcome, model):
    """Observations of one lead group with a defined relief score."""
    obs = pd.read_csv(path)
    obs = obs[obs["target"].isin(GROUPS[group])]
    pre, post = obs[f"pre_{outcome}"], obs[f"post_{outcome}"]
    keep = (pre > 0) & post.notna() & obs["years_post_surgery"].notna() \
        & obs[f"efield_{model}"].notna()
    obs = obs[keep].copy()
    obs["relief"] = 100.0 * (pre[keep] - post[keep]) / pre[keep]
    return obs.reset_index(drop=True)

class EfieldCache:
    """E-fields resampled to the reference grid, kept for one E-field model."""

    def __init__(self, reference):
        self.ref = nib.load(reference)
        self.model, self.arrays = None, {}

    def get(self, paths, model):
        if model != self.model:
            self.model, self.arrays = model, {}
        for p in paths:
            if p not in self.arrays:
                img = resample_to_img(nib.load(p), self.ref)
                self.arrays[p] = np.asarray(img.get_fdata(), dtype=np.float32)
        return [self.arrays[p] for p in paths]

def coverage_mask(patients, arrays, threshold, coverage):
    """Voxels above threshold in at least `coverage` of patients."""
    count = np.zeros(arrays[0].shape, dtype=np.float32)
    ids = pd.unique(patients)
    for pid in ids:
        union = np.zeros(arrays[0].shape, dtype=bool)
        for i in np.flatnonzero(patients == pid):
            union |= arrays[i] > threshold
        count += union
    return count >= len(ids) * coverage

def zscore(x):
    sd = np.std(x, ddof=1)
    return (x - np.mean(x)) / (sd if np.isfinite(sd) and sd > 0 else 1.0)

def voxel_tmap(X, y, covariates, clusters):
    """t-statistic of each column of X in y ~ X[:, v] + covariates.

    OLS with cluster-robust standard errors, computed for all voxels at
    once by partialling the covariates out of X and y (Frisch-Waugh-Lovell).
    """
    n, n_vox = X.shape
    groups, _ = pd.factorize(clusters, sort=False)
    n_groups = groups.max() + 1
    Z = np.column_stack([np.ones(n), covariates])
    Z_pinv = np.linalg.pinv(Z)
    Xr = X - Z @ (Z_pinv @ X)
    yr = y - Z @ (Z_pinv @ y)
    xx = (Xr ** 2).sum(axis=0)
    valid = xx > 1e-12
    beta = np.where(valid, (Xr.T @ yr) / np.where(valid, xx, 1.0), 0.0)
    resid = yr[:, None] - Xr * beta[None, :]
    cluster_scores = np.zeros((n_groups, n_vox))
    np.add.at(cluster_scores, groups, Xr * resid)
    k = Z.shape[1] + 1
    cr1 = (n_groups / (n_groups - 1)) * ((n - 1) / max(n - k, 1))
    var = cr1 * (cluster_scores ** 2).sum(axis=0) / np.where(valid, xx, 1.0) ** 2
    t = np.full(n_vox, np.nan)
    ok = valid & (var > 0)
    t[ok] = beta[ok] / np.sqrt(var[ok])
    return t

def masked_tmap(arrays, idx, relief, dose, years, patients, threshold,
                coverage):
    """Coverage mask and t-map from the observations in `idx`."""
    mask = coverage_mask(patients[idx], [arrays[i] for i in idx], threshold,
                         coverage)
    vox = np.flatnonzero(mask.ravel())
    if vox.size == 0:
        return mask, vox, None
    X = np.stack([arrays[i].ravel()[vox] for i in idx]).astype(np.float64)
    covariates = np.column_stack([zscore(dose[idx]), years[idx]])
    return mask, vox, voxel_tmap(X, relief[idx], covariates, patients[idx])

def cross_validate(obs, arrays, threshold, coverage, out_dir, reference):
    """Leave-one-patient-out scores; also saves the full-cohort mask and t-map."""
    patients = obs["subject_id"].to_numpy()
    relief = obs["relief"].to_numpy(np.float64)
    years = obs["years_post_surgery"].to_numpy(np.float64)
    dose = np.array([a[a > threshold].sum(dtype=np.float64) for a in arrays])

    mask, vox, t = masked_tmap(arrays, np.arange(len(obs)), relief, dose, years,
                               patients, threshold, coverage)
    affine = reference.affine
    nib.Nifti1Image(mask.astype(np.uint8), affine).to_filename(
        os.path.join(out_dir, "coverage_mask.nii.gz"))
    if t is not None:
        vol = np.zeros(mask.size, dtype=np.float32)
        vol[vox] = np.nan_to_num(t)
        nib.Nifti1Image(vol.reshape(mask.shape), affine).to_filename(
            os.path.join(out_dir, "tmap.nii.gz"))

    scores = np.full(len(obs), np.nan)
    for pid in pd.unique(patients):
        test = np.flatnonzero(patients == pid)
        train = np.flatnonzero(patients != pid)
        if len(train) < MIN_TRAIN_OBS:
            continue
        _, vox, t = masked_tmap(arrays, train, relief, dose, years, patients,
                                threshold, coverage)
        if t is None or not np.isfinite(t).any():
            continue
        use = vox[np.isfinite(t)]
        E = np.stack([arrays[i].ravel()[use] for i in test]).astype(np.float64)
        scores[test] = (E * t[np.isfinite(t)][None, :]).mean(axis=1)
    return scores

def evaluate(obs, scores, eval_set):
    """Spearman correlation of patient-mean score and patient-mean relief."""
    d = obs.assign(score=scores)
    if eval_set == "chronic":
        d = d[d["phase"] == "chronic"]
    per_patient = d.dropna(subset=["score"]).groupby("subject_id")[
        ["score", "relief"]].mean()
    n = len(per_patient)
    if n < MIN_PATIENTS or per_patient["score"].std() == 0:
        return n, np.nan, np.nan, per_patient
    rho, p = stats.spearmanr(per_patient["score"], per_patient["relief"])
    return n, float(rho), float(p), per_patient

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--observations", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cache = EfieldCache(args.reference)
    plan = sorted(analysis_plan(), key=lambda a: a["model"] != PRIMARY["model"])
    scores_by_map, rows = {}, []
    for a in plan:
        name = (f"{a['model']}_{a['group']}_{a['outcome']}"
                f"_thr{a['threshold']}_cov{int(round(a['coverage'] * 100))}")
        out_dir = os.path.join(args.out, "maps", name)
        obs = load_observations(args.observations, a["group"], a["outcome"],
                                a["model"])
        if name not in scores_by_map:      # the chronic set reuses its map
            os.makedirs(out_dir, exist_ok=True)
            arrays = cache.get(list(obs[f"efield_{a['model']}"]), a["model"])
            scores_by_map[name] = cross_validate(obs, arrays, a["threshold"],
                                                 a["coverage"], out_dir, cache.ref)
            obs.assign(score=scores_by_map[name]).drop(
                columns=[c for c in obs if c.startswith(("pre_", "post_", "efield_"))]
            ).to_csv(os.path.join(out_dir, "scores.csv"), index=False)
        n, rho, p, per_patient = evaluate(obs, scores_by_map[name], a["eval_set"])
        per_patient.to_csv(os.path.join(out_dir, f"patients_{a['eval_set']}.csv"))
        rows.append({"role": a["role"], "group": a["group"],
                     "outcome": a["outcome"], "efield_model": a["model"],
                     "threshold_V_per_m": a["threshold"],
                     "coverage": a["coverage"], "observations": a["eval_set"],
                     "n_patients": n, "rho": rho, "p": p})
        print(f"{a['role']:11s} {a['group']:7s} {a['outcome']:9s} {a['model']:6s} "
              f"{a['threshold']:3d} V/m  cov {a['coverage']:.2f}  {a['eval_set']:7s}"
              f"  n={n:2d}  rho={rho:+.3f}  p={p:.4f}", flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(args.out, "sweetspot_results.csv"), index=False)
    with open(os.path.join(args.out, "settings.json"), "w") as f:
        json.dump({"outcomes": OUTCOMES, "groups": GROUPS, "primary": PRIMARY,
                   "sensitivity": SENSITIVITY, "min_patients": MIN_PATIENTS,
                   "min_train_obs": MIN_TRAIN_OBS},
                  f, indent=2)


if __name__ == "__main__":
    main()

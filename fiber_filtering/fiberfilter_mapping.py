#!/usr/bin/env python3
"""
Fiber filtering for thalamic DBS, using streamline-wise association between
E-field engagement and pain relief, tested by leave-one-patient-out cross-validation.

Assumes E-field .nii.gz files (in MNI ICBM 2009b space, flipped to the same hemisphere)
have already been calculated in Lead-DBS, and that a whole-brain tractogram (.tck, in the same space)
has already been generated. The script is run once per connectome.

Method (for one group of leads, outcome, E-field threshold and coverage level):

1. Each observation's E-field (one per lead and programming epoch) is resampled to the reference grid (bb_orig_0p5mm.nii)
2. Streamlines shorter than 30 mm are discarded. Each remaining streamline is resampled to a point
   spacing of at most 0.25 mm and mapped to the voxels of the reference grid that it traverses.
3. Engagement: for each observation, each streamline is assigned the mean E-field magnitude over
   the supra-threshold voxels it traverses (zero if it traverses none).
4. Coverage: streamlines engaged in at least the given fraction of patients are analysed
   (a patient's observations are combined first; each patient counts once).
5. Streamline-wise t-values: for each analysed streamline, percentage pain relief from baseline is regressed on
   engagement, adjusting for total E-field dose (sum of supra-threshold E-field) and years since surgery, with
   cluster-robust standard errors clustered by patient.
6. Leave-one-patient-out cross-validation: steps 4-5 are repeated without one
   patient, and each of that patient's observations is scored against the resulting
   t-values (mean of engagement multiplied by the streamline-wise t-score over the analysed streamlines).
7. Scores and relief are averaged within each patient and their association is
   tested via a Spearman corr.

Analyses:

Primary = SimBio E-fields, 50 V/m, 25% coverage, all observations; CM and VPL-VPM leads; each outcome.
Sensitivity = CM and VPL-VPM, changing one setting at a time: OSS-DBS E-fields; 100 or 150 V/m; 30% or 35% coverage; chronic follow-up observations only (t-values are still estimated from all observations; only the final correlation is restricted to chronic observations).
Subgroup = VPL and VPM leads separately using same settings as in primary analysis.
Pooled = all leads together using same settings as in primary analysis.

p-values are uncorrected. FDR correction across the primary tests of the
sweet spot, fiber filtering, and network mapping analyses is applied separately (not in this script)

Inputs:

--observations .csv file, one row per observation (lead x programming epoch) - same file as for sweet spot mapping (see observations_template.csv)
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

--connectome    .tck file, whole-brain tractogram (here the normative or the pain-relevant connectome).

Usage:

python fiberfilter_mapping.py --observations observations.csv \
    --reference bb_orig_0p5mm.nii --connectome connectome.tck --out results/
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
MIN_LENGTH_MM = 30  # streamlines shorter than this are discarded.
STEP_MM = 0.25  # maximum point spacing along a streamline before it is mapped to voxels.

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

def load_efields(paths, reference, lowest_threshold):
    """E-fields resampled to the reference grid. Only voxels above the lowest
    threshold analysed are kept (voxel index, value), as no other voxel is used."""
    fields = {}
    for p in paths:
        img = resample_to_img(nib.load(p), reference)
        flat = np.asarray(img.get_fdata(), dtype=np.float32).ravel()
        idx = np.flatnonzero(flat > lowest_threshold)
        fields[p] = (idx, flat[idx])
    return fields

def densify(pts, step):
    """Insert points along a streamline so that none are more than `step` mm apart."""
    seg = np.diff(pts, axis=0)
    n = np.maximum(1, np.ceil(np.linalg.norm(seg, axis=1) / step).astype(np.int64))
    seg_id = np.repeat(np.arange(n.size), n)
    starts = np.concatenate([[0], np.cumsum(n)[:-1]])
    frac = ((np.arange(int(n.sum())) - starts[seg_id]) / n[seg_id])[:, None]
    return np.vstack([pts[seg_id] + frac * seg[seg_id], pts[-1:]])

def streamline_voxels(tck, reference, stimulated):
    """Voxels traversed by each streamline, restricted to voxels where at least one
    E-field is supra-threshold (`stimulated`). Streamlines traversing none are left
    out, as their engagement is zero in every observation.

    Returns the position of each retained streamline in the .tck, and, for every
    (streamline, voxel) pair, the voxel index and the streamline it belongs to.
    """
    shape = reference.shape[:3]
    inv = np.linalg.inv(reference.affine)
    R, shift = inv[:3, :3], inv[:3, 3]
    # box around the stimulated voxels (mm), to skip distant streamlines quickly
    ijk = np.array(np.unravel_index(np.flatnonzero(stimulated), shape)).T
    corners = np.array(np.meshgrid(*zip(ijk.min(axis=0), ijk.max(axis=0)))).reshape(3, -1).T
    world = corners @ reference.affine[:3, :3].T + reference.affine[:3, 3]
    lo, hi = world.min(axis=0) - 1.0, world.max(axis=0) + 1.0

    index, counts, voxels = [], [], []
    for i, pts in enumerate(nib.streamlines.load(tck, lazy_load=True).streamlines):
        pts = np.asarray(pts, dtype=np.float32)
        if len(pts) < 2 or (pts.max(axis=0) < lo).any() or (pts.min(axis=0) > hi).any():
            continue
        pts = pts.astype(np.float64)
        if np.linalg.norm(np.diff(pts, axis=0), axis=1).sum() < MIN_LENGTH_MM:
            continue
        ijk = np.rint(densify(pts, STEP_MM) @ R.T + shift).astype(np.int64)
        ijk = ijk[((ijk >= 0) & (ijk < shape)).all(axis=1)]
        flat = np.unique(np.ravel_multi_index(ijk.T, shape))
        flat = flat[stimulated[flat]]
        if flat.size:
            index.append(i)
            counts.append(flat.size)
            voxels.append(flat)
    owner = np.repeat(np.arange(len(index)), counts)
    return np.array(index), np.concatenate(voxels), owner

def engagement(fields, paths, voxels, owner, n_streamlines, n_voxels, threshold):
    """Mean E-field over the supra-threshold voxels each streamline traverses
    (zero if none). One row per E-field, one column per streamline."""
    X = np.zeros((len(paths), n_streamlines), dtype=np.float32)
    volume = np.zeros(n_voxels, dtype=np.float32)
    for j, p in enumerate(paths):
        idx, values = fields[p]
        volume[idx] = values
        v = volume[voxels]
        above = v > threshold
        total = np.bincount(owner[above], weights=v[above].astype(np.float64),
                            minlength=n_streamlines)
        n = np.bincount(owner[above], minlength=n_streamlines)
        X[j] = np.divide(total, n, out=total, where=n > 0)
        volume[idx] = 0
    return X

def coverage_keep(X, patients, coverage):
    """Streamlines engaged in at least `coverage` of patients."""
    ids = pd.unique(patients)
    count = np.zeros(X.shape[1])
    for pid in ids:
        count += (X[patients == pid] > 0).any(axis=0)
    return count >= len(ids) * coverage

def zscore(x):
    sd = np.std(x, ddof=1)
    return (x - np.mean(x)) / (sd if np.isfinite(sd) and sd > 0 else 1.0)

def streamline_tvalues(X, y, covariates, clusters):
    """t-statistic of each column of X in y ~ X[:, s] + covariates.

    OLS with cluster-robust standard errors, computed for all streamlines at
    once by partialling the covariates out of X and y (Frisch-Waugh-Lovell).
    """
    n, n_str = X.shape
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
    cluster_scores = np.zeros((n_groups, n_str))
    np.add.at(cluster_scores, groups, Xr * resid)
    k = Z.shape[1] + 1
    cr1 = (n_groups / (n_groups - 1)) * ((n - 1) / max(n - k, 1))
    var = cr1 * (cluster_scores ** 2).sum(axis=0) / np.where(valid, xx, 1.0) ** 2
    t = np.full(n_str, np.nan)
    ok = valid & (var > 0)
    t[ok] = beta[ok] / np.sqrt(var[ok])
    return t

def covered_tvalues(X, idx, relief, dose, years, patients, coverage):
    """Coverage and t-values from the observations in `idx`."""
    keep = np.flatnonzero(coverage_keep(X[idx], patients[idx], coverage))
    if keep.size == 0:
        return keep, None
    covariates = np.column_stack([zscore(dose[idx]), years[idx]])
    return keep, streamline_tvalues(X[np.ix_(idx, keep)].astype(np.float64),
                                    relief[idx], covariates, patients[idx])

def cross_validate(obs, X, dose, coverage, out_dir, tck_index):
    """Leave-one-patient-out scores; also saves the full-cohort t-values."""
    patients = obs["subject_id"].to_numpy()
    relief = obs["relief"].to_numpy(np.float64)
    years = obs["years_post_surgery"].to_numpy(np.float64)

    scores = np.full(len(obs), np.nan)
    keep, t = covered_tvalues(X, np.arange(len(obs)), relief, dose, years,
                              patients, coverage)
    if t is None:
        return scores, 0
    pd.DataFrame({"streamline": tck_index[keep], "t": t}).to_csv(
        os.path.join(out_dir, "streamline_tvalues.csv.gz"), index=False)
    n_analysed = keep.size

    for pid in pd.unique(patients):
        test = np.flatnonzero(patients == pid)
        train = np.flatnonzero(patients != pid)
        if len(train) < MIN_TRAIN_OBS:
            continue
        keep, t = covered_tvalues(X, train, relief, dose, years, patients, coverage)
        if t is None or not np.isfinite(t).any():
            continue
        use = keep[np.isfinite(t)]
        E = X[np.ix_(test, use)].astype(np.float64)
        scores[test] = (E * t[np.isfinite(t)][None, :]).mean(axis=1)
    return scores, n_analysed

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
    ap.add_argument("--connectome", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    plan = sorted(analysis_plan(), key=lambda a: (a["model"] != PRIMARY["model"],
                                                  a["threshold"]))
    table = pd.read_csv(args.observations)
    reference = nib.load(args.reference)
    n_voxels = int(np.prod(reference.shape[:3]))
    lowest = min(a["threshold"] for a in plan)

    # E-fields of every model, and the voxels where at least one is supra-threshold
    paths = {m: sorted(table[f"efield_{m}"].dropna().unique())
             for m in sorted({a["model"] for a in plan})}
    fields = load_efields([p for m in paths for p in paths[m]], reference, lowest)
    stimulated = np.zeros(n_voxels, dtype=bool)
    for idx, _ in fields.values():
        stimulated[idx] = True

    tck_index, voxels, owner = streamline_voxels(args.connectome, reference, stimulated)
    print(f"{len(tck_index)} streamlines traverse the stimulated voxels", flush=True)

    current, scores_by_map, rows = None, {}, []
    for a in plan:
        name = (f"{a['model']}_{a['group']}_{a['outcome']}"
                f"_thr{a['threshold']}_cov{int(round(a['coverage'] * 100))}")
        out_dir = os.path.join(args.out, "maps", name)
        obs = load_observations(args.observations, a["group"], a["outcome"],
                                a["model"])
        if (a["model"], a["threshold"]) != current:      # engagement is reused across groups, outcomes and coverage levels
            current = (a["model"], a["threshold"])
            row_of = {p: j for j, p in enumerate(paths[a["model"]])}
            X_all = engagement(fields, paths[a["model"]], voxels, owner,
                               len(tck_index), n_voxels, a["threshold"])
            dose_all = np.array([float(v[v > a["threshold"]].sum())
                                 for _, v in (fields[p] for p in paths[a["model"]])])
        if name not in scores_by_map:      # the chronic set reuses its t-values
            os.makedirs(out_dir, exist_ok=True)
            rows_obs = [row_of[p] for p in obs[f"efield_{a['model']}"]]
            scores_by_map[name] = cross_validate(obs, X_all[rows_obs], dose_all[rows_obs],
                                                 a["coverage"], out_dir, tck_index)
            obs.assign(score=scores_by_map[name][0]).drop(
                columns=[c for c in obs if c.startswith(("pre_", "post_", "efield_"))]
            ).to_csv(os.path.join(out_dir, "scores.csv"), index=False)
        scores, n_analysed = scores_by_map[name]
        n, rho, p, per_patient = evaluate(obs, scores, a["eval_set"])
        per_patient.to_csv(os.path.join(out_dir, f"patients_{a['eval_set']}.csv"))
        rows.append({"connectome": os.path.basename(args.connectome),
                     "role": a["role"], "group": a["group"],
                     "outcome": a["outcome"], "efield_model": a["model"],
                     "threshold_V_per_m": a["threshold"],
                     "coverage": a["coverage"], "observations": a["eval_set"],
                     "n_streamlines": n_analysed,
                     "n_patients": n, "rho": rho, "p": p})
        print(f"{a['role']:11s} {a['group']:7s} {a['outcome']:9s} {a['model']:6s} "
              f"{a['threshold']:3d} V/m  cov {a['coverage']:.2f}  {a['eval_set']:7s}"
              f"  streamlines={n_analysed:6d}  n={n:2d}  rho={rho:+.3f}  p={p:.4f}", flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(args.out, "fiberfilter_results.csv"), index=False)
    with open(os.path.join(args.out, "settings.json"), "w") as f:
        json.dump({"outcomes": OUTCOMES, "groups": GROUPS, "primary": PRIMARY,
                   "sensitivity": SENSITIVITY, "min_patients": MIN_PATIENTS,
                   "min_train_obs": MIN_TRAIN_OBS, "min_length_mm": MIN_LENGTH_MM,
                   "step_mm": STEP_MM},
                  f, indent=2)


if __name__ == "__main__":
    main()

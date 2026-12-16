#!/usr/bin/env python3
"""
Network mapping for thalamic DBS, using the association between the functional
connectivity of each stimulation site and pain relief, tested by leave-one-patient-out cross-validation.

Assumes a functional connectivity map (.dscalar.nii) has already been made for each
observation with seeded_connectivity_maps.py.

Method (for one group of leads, outcome and E-field threshold):

1. Each observation (one per lead and programming epoch) has a functional connectivity map, defined by
   the connectivity (Fisher z) between its E-field-weighted stimulation site and every grayordinate,
   averaged across the subjects of the connectome.
2. Grayordinates are analysed if they have a value in at least 80% of observations and
   vary across observations.
3. Grayordinate-wise t-map: percentage pain relief from baseline is regressed on
   connectivity, adjusting for total E-field dose (sum of supra-threshold E-field)
   and years since surgery, with cluster-robust standard errors clustered by patient.
4. Leave-one-patient-out cross-validation: steps 2-3 are repeated without one
   patient, and each of that patient's connectivity maps is scored against the resulting
   t-map (spatial Pearson correlation between the connectivity map and the t-map).
5. Scores and relief are averaged within each patient and their association is
   tested via a Spearman corr.

Analyses:

Primary = SimBio E-fields, 50 V/m, all observations; CM and VPL-VPM leads; each outcome.
Sensitivity = CM and VPL-VPM, changing one setting at a time: OSS-DBS E-fields; 100 or 150 V/m; chronic follow-up observations only (t-maps are still built from all observations; only the final correlation is restricted to chronic observations).
Subgroup = VPL and VPM leads separately using same settings as in primary analysis.
Pooled = all leads together using same settings as in primary analysis.

There is no coverage setting here (unlike sweet spot mapping and fiber filtering), because every
stimulation site has a connectivity value at every grayordinate.

The script is run once per connectome (HCP 7T, pain-relevant). For the HCP 3T connectome, which was
itself a sensitivity analysis, only the primary settings were run (--primary-only).

p-values are uncorrected. FDR correction across the primary tests of the
sweet spot, fiber filtering, and network mapping analyses is applied separately (not in this script)

Inputs:

--observations .csv file, one row per observation (lead x programming epoch) - an example one included here (see observations_template.csv)
    observation_id       unique identifier of the observation (names its connectivity maps)
    subject_id          patient identifier
    lead_id              lead identifier
    target               CM, VPL, or VPM
    phase                test or chronic
    years_post_surgery   time of the observation since surgery (years)
    efield_simbio        path to the SimBio E-field (used here for the total E-field dose only)
    efield_ossdbs        path to the OSS-DBS E-field (used here for the total E-field dose only)
    pre_<outcome>        pre-operative score, for each outcome in OUTCOMES
    post_<outcome>       score at this observation, for each outcome

    For every connectome, the dose was calculated from the E-fields in MNI 6th generation
    space at 2 mm resolution.

--maps          folder of connectivity maps written by seeded_connectivity_maps.py for one connectome:
                <maps>/<E-field model>_thr<threshold>/<observation_id>.dscalar.nii

Usage:

python network_mapping.py --observations observations.csv \
    --maps connectivity_maps_HCP7T/ --out results_HCP7T/
"""

import argparse
import json
import os
import warnings

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

OUTCOMES = ["VAS_Avg", "VAS_Max", "VAS_Pres", "VAS_Touch"]
GROUPS = {"CM": ["CM"], "VPL-VPM": ["VPL", "VPM"], "VPL": ["VPL"],
          "VPM": ["VPM"], "ALL": ["CM", "VPL", "VPM"]}
PRIMARY = {"model": "simbio", "threshold": 50, "eval_set": "all"}
SENSITIVITY = [("model", "ossdbs"), ("threshold", 100), ("threshold", 150),
               ("eval_set", "chronic")]
MIN_PATIENTS = 6  # if fewer than six patients, the Spearman correlation (after LOOCV step) is not computed.
MIN_TRAIN_OBS = 6  # if fewer than six observations remain after leaving a patient out, that patient is not scored.
MIN_COVERAGE = 0.80  # a grayordinate is analysed if it has a value in at least this fraction of observations.
MIN_GRAYORDINATES = 10  # if fewer than ten grayordinates can be analysed, no t-map or score is computed.

def analysis_plan(primary_only=False):
    plan = []
    for outcome in OUTCOMES:
        for group in ("CM", "VPL-VPM"):
            plan.append({**PRIMARY, "group": group, "outcome": outcome,
                         "role": "primary"})
            if primary_only:
                continue
            for key, value in SENSITIVITY:
                plan.append({**PRIMARY, key: value, "group": group,
                             "outcome": outcome, "role": "sensitivity"})
        if primary_only:
            continue
        for group in ("VPL", "VPM"):
            plan.append({**PRIMARY, "group": group, "outcome": outcome,
                         "role": "subgroup"})
        plan.append({**PRIMARY, "group": "ALL", "outcome": outcome,
                     "role": "pooled"})
    return plan

def load_observations(path, maps_dir, group, outcome, model, threshold):
    """Observations of one lead group with a defined relief score and a connectivity map."""
    obs = pd.read_csv(path)
    obs = obs[obs["target"].isin(GROUPS[group])]
    pre, post = obs[f"pre_{outcome}"], obs[f"post_{outcome}"]
    keep = (pre > 0) & post.notna() & obs["years_post_surgery"].notna() \
        & obs[f"efield_{model}"].notna()
    obs = obs[keep].copy()
    obs["relief"] = 100.0 * (pre[keep] - post[keep]) / pre[keep]
    obs["map"] = [os.path.join(maps_dir, f"{model}_thr{threshold}", f"{i}.dscalar.nii")
                  for i in obs["observation_id"]]
    obs = obs[[os.path.exists(p) for p in obs["map"]]]
    return obs.reset_index(drop=True)

def load_maps(paths, cache):
    """Connectivity maps as an (observations x grayordinates) array."""
    for p in paths:
        if p not in cache:
            d = nib.load(p).get_fdata(dtype=np.float32)
            cache[p] = d[0] if d.ndim == 2 else d.ravel()
    return np.stack([cache[p] for p in paths])

def efield_dose(path, threshold, cache):
    """Total E-field dose: sum of the E-field over supra-threshold voxels."""
    if (path, threshold) not in cache:
        d = np.asarray(nib.load(path).dataobj, dtype=np.float32)
        cache[(path, threshold)] = float(d[d > threshold].sum())
    return cache[(path, threshold)]

def analysed_grayordinates(X):
    """Grayordinates with a value in at least MIN_COVERAGE of observations, and that vary."""
    covered = np.isfinite(X).mean(axis=0) >= MIN_COVERAGE
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sd = np.nanstd(X, axis=0)
    return covered & np.isfinite(sd) & (sd > 0)

def zscore(x, reference):
    """z-score x using the mean and standard deviation of the reference values."""
    sd = np.std(reference, ddof=1)
    return (x - np.mean(reference)) / (sd if np.isfinite(sd) and sd > 0 else 1.0)

def grayordinate_tmap(X, y, covariates, clusters):
    """t-statistic of each column of X in y ~ X[:, g] + covariates.

    OLS with cluster-robust standard errors, computed for all grayordinates at
    once by partialling the covariates out of X and y (Frisch-Waugh-Lovell).
    """
    n, n_gray = X.shape
    groups, _ = pd.factorize(clusters, sort=False)
    n_groups = groups.max() + 1
    Z = np.column_stack([np.ones(n), covariates])
    Z_pinv = np.linalg.pinv(Z)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        Xr = X - Z @ (Z_pinv @ X)
        yr = y - Z @ (Z_pinv @ y)
        xx = (Xr ** 2).sum(axis=0)
        valid = xx > 1e-12
        beta = np.where(valid, (Xr.T @ yr) / np.where(valid, xx, 1.0), 0.0)
        resid = yr[:, None] - Xr * beta[None, :]
        cluster_scores = np.zeros((n_groups, n_gray))
        np.add.at(cluster_scores, groups, Xr * resid)
        k = Z.shape[1] + 1
        cr1 = (n_groups / (n_groups - 1)) * ((n - 1) / max(n - k, 1))
        var = cr1 * (cluster_scores ** 2).sum(axis=0) / np.where(valid, xx, 1.0) ** 2
        t = np.full(n_gray, np.nan)
        ok = valid & (var > 0)
        t[ok] = beta[ok] / np.sqrt(var[ok])
    return t

def masked_tmap(X, idx, relief, dose, years, patients):
    """Analysed grayordinates and t-map from the observations in `idx`."""
    keep = analysed_grayordinates(X[idx])
    if keep.sum() < MIN_GRAYORDINATES:
        return keep, None
    covariates = np.column_stack([zscore(dose[idx], dose[idx]), years[idx]])
    t = grayordinate_tmap(X[idx][:, keep].astype(np.float64), relief[idx],
                          covariates, patients[idx])
    return keep, t

def spatial_correlation(fc, t):
    """Pearson correlation between a connectivity map and a t-map, across grayordinates."""
    ok = np.isfinite(fc) & np.isfinite(t)
    if ok.sum() < MIN_GRAYORDINATES:
        return np.nan
    a, b = fc[ok] - fc[ok].mean(), t[ok] - t[ok].mean()
    denom = np.sqrt((a ** 2).sum()) * np.sqrt((b ** 2).sum())
    if denom <= 0:
        return np.nan
    return float(np.clip((a @ b) / denom, -0.9999, 0.9999))

def cross_validate(obs, X, dose, out_dir, axis):
    """Leave-one-patient-out scores; also saves the full-cohort t-map."""
    patients = obs["subject_id"].to_numpy()
    relief = obs["relief"].to_numpy(np.float64)
    years = obs["years_post_surgery"].to_numpy(np.float64)

    keep, t = masked_tmap(X, np.arange(len(obs)), relief, dose, years, patients)
    if t is not None:
        full = np.zeros(X.shape[1], dtype=np.float32)
        full[keep] = np.nan_to_num(t)
        header = nib.Cifti2Header.from_axes([nib.cifti2.ScalarAxis(["t"]), axis])
        nib.save(nib.Cifti2Image(full[np.newaxis, :], header=header),
                 os.path.join(out_dir, "tmap.dscalar.nii"))

    scores = np.full(len(obs), np.nan)
    for pid in pd.unique(patients):
        test = np.flatnonzero(patients == pid)
        train = np.flatnonzero(patients != pid)
        if len(train) < MIN_TRAIN_OBS:
            continue
        keep, t = masked_tmap(X, train, relief, dose, years, patients)
        if t is None:
            continue
        for i in test:
            scores[i] = spatial_correlation(X[i, keep].astype(np.float64), t)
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
    ap.add_argument("--maps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--primary-only", action="store_true")
    args = ap.parse_args()

    plan = sorted(analysis_plan(args.primary_only),
                  key=lambda a: (a["model"] != PRIMARY["model"], a["threshold"]))
    map_cache, dose_cache, scores_by_map, rows = {}, {}, {}, []
    for a in plan:
        name = f"{a['model']}_{a['group']}_{a['outcome']}_thr{a['threshold']}"
        out_dir = os.path.join(args.out, "maps", name)
        obs = load_observations(args.observations, args.maps, a["group"],
                                a["outcome"], a["model"], a["threshold"])
        if len(obs) == 0:
            print(f"{name}: no connectivity maps found, skipped", flush=True)
            continue
        if name not in scores_by_map:      # the chronic set reuses its map
            os.makedirs(out_dir, exist_ok=True)
            X = load_maps(list(obs["map"]), map_cache)
            dose = np.array([efield_dose(p, a["threshold"], dose_cache)
                             for p in obs[f"efield_{a['model']}"]])
            axis = nib.load(obs["map"].iloc[0]).header.get_axis(1)
            scores_by_map[name] = cross_validate(obs, X, dose, out_dir, axis)
            obs.assign(score=scores_by_map[name]).drop(
                columns=[c for c in obs if c.startswith(("pre_", "post_", "efield_", "map"))]
            ).to_csv(os.path.join(out_dir, "scores.csv"), index=False)
        n, rho, p, per_patient = evaluate(obs, scores_by_map[name], a["eval_set"])
        per_patient.to_csv(os.path.join(out_dir, f"patients_{a['eval_set']}.csv"))
        rows.append({"role": a["role"], "group": a["group"],
                     "outcome": a["outcome"], "efield_model": a["model"],
                     "threshold_V_per_m": a["threshold"],
                     "observations": a["eval_set"],
                     "n_patients": n, "rho": rho, "p": p})
        print(f"{a['role']:11s} {a['group']:7s} {a['outcome']:9s} {a['model']:6s} "
              f"{a['threshold']:3d} V/m  {a['eval_set']:7s}"
              f"  n={n:2d}  rho={rho:+.3f}  p={p:.4f}", flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(args.out, "network_mapping_results.csv"), index=False)
    with open(os.path.join(args.out, "settings.json"), "w") as f:
        json.dump({"outcomes": OUTCOMES, "groups": GROUPS, "primary": PRIMARY,
                   "sensitivity": SENSITIVITY, "primary_only": args.primary_only,
                   "min_patients": MIN_PATIENTS, "min_train_obs": MIN_TRAIN_OBS,
                   "min_coverage": MIN_COVERAGE,
                   "min_grayordinates": MIN_GRAYORDINATES},
                  f, indent=2)


if __name__ == "__main__":
    main()

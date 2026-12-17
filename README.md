# DBS-PAIN

Code for the paper **"Medial thalamic stimulation engages an endogenous pain-modulatory network"**.

The code relates the site of thalamic deep brain stimulation (DBS) to pain relief, using three analyses. Each is tested by leave-one-patient-out cross-validation.

| Folder | Contents |
|---|---|
| `sweetspot/` | Sweet spot mapping (voxels associated with pain relief) |
| `fiber_filtering/` | Fiber filtering (streamlines associated with pain relief) |
| `fMRI_network_mapping/` | Network mapping (functional connectivity associated with pain relief) |
| `connectomes/` | Steps used to make the structural and functional connectomes |
| `demo/` | Small simulated dataset |

Each method is described in the Methods of the paper and at the top of each script.

## Before using this code

The code starts from E-fields. These steps are done first in [Lead-DBS](https://www.lead-dbs.org):

1. Electrode localization and normalization to MNI ICBM 2009b space.
2. Modelling of the E-field of each lead at each stimulation setting.
3. Export of each E-field (V/m, `.nii.gz`) in MNI ICBM 2009b space, flipped to the same hemisphere.

## 1. System requirements

- Python 3 with numpy, scipy, pandas, nibabel and nilearn.
- Connectome Workbench (`wb_command`), only for smoothing fMRI data (`--fwhm`).
- No non-standard hardware. The demo uses around 3 GB of memory.
- Tested on macOS 27.0.1 (Apple M5 Max) with Python 3.9.6, numpy 2.0.2, scipy 1.13.1, pandas 2.3.3, nibabel 5.3.3, nilearn 0.12.1 and Connectome Workbench 2.1.0.

The scripts in `connectomes/` document how the connectomes were made on a Linux cluster, and are not needed to run the analyses. They used MRtrix3 3.0.4, MRtrix3Tissue 5.2.9, ANTs 2.4.4, FreeSurfer 8.0.0, FSL 6.0.6.4, Synb0-DISCO, SynBOLD-DisCo, fMRIPrep 25.2.5, fMRIPost-AROMA 0.1.dev1 and XCP-D 26.0.2.

## 2. Installation

```bash
git clone https://github.com/aaewarren/DBS-PAIN.git
cd DBS-PAIN
pip install -r requirements.txt
```

## 3. Demo

`demo/` holds a simulated dataset of 16 simulated patients, each with one CM lead and one VPL or VPM lead (64 observations). Pain relief was simulated to depend on lead position for CM leads only. The tractogram (`demo/connectome.tck`) is a small sample of the normative structural connectome (3,000 streamlines that pass through the thalamus). 

**Nothing in the demo comes from a real patient.**

Run from the top folder of the repository:

```bash
python sweetspot/sweetspot_mapping.py --observations demo/observations.csv --reference sweetspot/bb_orig_0p5mm.nii --out demo_results/sweetspot

python fiber_filtering/fiberfilter_mapping.py --observations demo/observations.csv --reference fiber_filtering/bb_orig_0p5mm.nii --connectome demo/connectome.tck --out demo_results/fiber_filtering

python fMRI_network_mapping/seeded_connectivity_maps.py --observations demo/observations.csv --connectome demo/connectome.csv --out demo_results/connectivity_maps

python fMRI_network_mapping/network_mapping.py --observations demo/observations.csv --maps demo_results/connectivity_maps --out demo_results/network_mapping
```

**Expected output.** Each analysis writes a results table with the Spearman correlation between the cross-validated score and pain relief for every test, and a `maps/` folder with the map and scores of each test. The tables should match those in `demo/expected_output/`. For the primary test of average pain:

| Analysis | CM | VPL-VPM |
|---|---|---|
| Sweet spot mapping | rho = 0.86, p < 0.001 | rho = -0.02, p = 0.94 |
| Fiber filtering | rho = 0.67, p = 0.005 | rho = 0.09, p = 0.73 |
| Network mapping | rho = 0.76, p < 0.001 | rho = 0.16, p = 0.56 |

**Expected run time.** About 6 minutes for sweet spot mapping and about 10 seconds for each of the other three commands.

## 4. Instructions for use

1. Make a `.csv` file with one row per observation (one lead at one stimulation setting). The columns are shown in `observations_template.csv` and described at the top of each script.
2. Run sweet spot mapping as in the demo.
3. Run fiber filtering as in the demo, once per structural connectome (`--connectome`). The two tractograms used in the paper can be downloaded (see below).
4. For network mapping, first warp the E-fields to the space of the fMRI data (MNI 6th-generation space) with the warp provided (see below):

```bash
antsApplyTransforms -d 3 -i efield_MNI2009b.nii.gz -r MNI152_T1_2mm.nii.gz -t 6thgen_2_2009bInverseComposite.h5 -n Linear -o efield_MNI6thgen_2mm.nii.gz
```
Then list the fMRI runs of the connectome in a `.csv` file (see `connectome_template.csv`) and run the two network mapping commands as in the demo, once per functional connectome.

The scripts report uncorrected p-values. In the paper, the primary tests of the three analyses were corrected together for each outcome (false discovery rate), as described in the Methods.

Steps 2 to 4, run on the patients' E-fields and pain scores, are the analyses reported in the paper. The patients' E-fields are not included here.

## Other resources

Available at https://doi.org/10.5281/zenodo.25264863:

- Group-average structural connectomes in MNI ICBM 2009b space, normative (`HCP100SUBJ_`) and pain-relevant (`PAIN100SUBJ_`), including fiber orientation distribution (FOD) images, T1 images, whole-brain tractograms, and TractSeg and BrainStemSeg segmentations.
- The nonlinear warp between MNI ICBM 2009b space and MNI 6th-generation space (`6thgen_2_2009bInverseComposite.h5`).

Original data: Human Connectome Project (https://db.humanconnectome.org) and OpenNeuro dataset ds005713 (https://openneuro.org/datasets/ds005713).

## License

MIT License (see `LICENSE`).

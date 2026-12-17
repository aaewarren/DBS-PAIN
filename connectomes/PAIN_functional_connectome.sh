#!/bin/bash

#This code documents the steps used to pre-process the resting-state fMRI data of the pain-relevant functional connectome (adults with trigeminal neuralgia, 3T; OpenNeuro ds005713, version 2.0.2) for the following paper:

#Medial thalamic stimulation engages an endogenous pain-modulatory network

#Software: FreeSurfer (8.0.0), SynBOLD-DisCo, fMRIPrep (25.2.5), fMRIPost-AROMA (0.1.dev1+g96a89a22b) and XCP-D (26.0.2) (Apptainer containers)

#Usage: bash PAIN_functional_connectome.sh

#The normative functional connectomes (Human Connectome Project, 7T and 3T resting-state fMRI) needed no pre-processing code; the data were downloaded already pre-processed and denoised (CIFTI/grayordinate format, ICA-FIX). The files used were:
# 7T (166 subjects): rfMRI_REST_7T_Atlas_1.6mm_MSMAll_hp2000_clean_rclean_tclean.dtseries.nii (one file per subject, the four resting-state runs concatenated)
# 3T (100 unrelated subjects): <run>_Atlas_MSMAll_hp2000_clean.dtseries.nii for each of the four resting-state runs (rfMRI_REST1_LR, rfMRI_REST1_RL, rfMRI_REST2_LR, rfMRI_REST2_RL)

#For each subject:

#1. Generate a synthetic undistorted BOLD image from the T1 image (SynBOLD-DisCo), for correction of geometric distortions
#2. Run FreeSurfer on the T1 image
#3. Add acquisition information missing from the BOLD .json file (phase encoding direction, total readout time, slice timing)
#4. Pre-processing with fMRIPrep, including correction of geometric distortions using the image from step 1, with output in CIFTI/grayordinate format (91k)
#5. ICA-AROMA (fMRIPost-AROMA)
#6. Denoising with XCP-D: regression of the ICA-AROMA noise components, removal of volumes with framewise displacement > 0.3 mm, and 4 mm FWHM smoothing

#The functional connectome uses the denoised, smoothed output of step 6 (<subject>_task-rest_space-fsLR_den-91k_desc-denoisedSmoothed_bold.dtseries.nii).
#Only patients (not healthy controls or post-surgical follow-up scans) with at least 100 remaining volumes (5 min) were included, yielding 77 patients. This is applied when listing the fMRI runs for fMRI_network_mapping/seeded_connectivity_maps.py (not in this script).

set -e

#directories and files - edit these
BIDS_DIR=/path/to/ds005713 #where the downloaded dataset is stored (<subject>/anat and <subject>/func)
OUT_DIR=/path/to/ds005713_fMRI #where the processed data are stored
WORK_BASE=/path/to/scratch #where temporary files are stored
FS_LICENSE=/path/to/license.txt #FreeSurfer license
SYNBOLD_SIF=/path/to/synbold-disco.simg #SynBOLD-DisCo container
FMRIPREP_SIF=/path/to/fmriprep.sif #fMRIPrep container
AROMA_SIF=/path/to/fmripost-aroma.sif #fMRIPost-AROMA container
XCPD_SIF=/path/to/xcp_d.sif #XCP-D container
SUBJECTS=$(cat /path/to/PAIN_SUBJECTS.txt) #a .txt file listing the subject IDs (e.g., sub-009, sub-010, etc)
T1_LIST=/path/to/best_T1_per_subject.tsv #a .tsv file listing, for each subject, the name of the T1 image used

FMRIPREP_OUT=$OUT_DIR/derivatives/fmriprep
AROMA_OUT=$OUT_DIR/derivatives/fmripost-aroma
XCPD_OUT=$OUT_DIR/derivatives/xcp_d
mkdir -p $FMRIPREP_OUT $AROMA_OUT $XCPD_OUT
BIND="-B $BIDS_DIR -B $OUT_DIR -B $WORK_BASE -B $FS_LICENSE" #folders the containers need access to

for id in $SUBJECTS; do

	WORK_DIR=$WORK_BASE/work_$id
	mkdir -p $WORK_DIR/INPUTS $WORK_DIR/OUTPUTS
	export APPTAINER_TMPDIR=$WORK_DIR
	t1=$(grep -w "^${id}" $T1_LIST | awk '{print $2}')
	bold=$BIDS_DIR/$id/func/${id}_task-rest_bold

	#total readout time, from the BOLD .json file
	TRT=$(jq -r '.EstimatedTotalReadoutTime' ${bold}.json)

	#generate a synthetic undistorted BOLD image from the skull-stripped T1 image (SynBOLD-DisCo), and save it as a fieldmap image
	mri_synthstrip -i $BIDS_DIR/$id/anat/${t1}.nii.gz -o $WORK_DIR/INPUTS/T1.nii.gz
	cp ${bold}.nii.gz $WORK_DIR/INPUTS/BOLD_d.nii.gz
	apptainer run -e -B $WORK_DIR/INPUTS:/INPUTS -B $WORK_DIR/OUTPUTS:/OUTPUTS -B $FS_LICENSE:/opt/freesurfer/license.txt -B /tmp $SYNBOLD_SIF --skull_stripped --no_topup --total_readout_time $TRT
	mkdir -p $BIDS_DIR/$id/fmap
	cp $WORK_DIR/OUTPUTS/BOLD_s_3D.nii.gz $BIDS_DIR/$id/fmap/${id}_acq-synbold_dir-AP_epi.nii.gz

	#save a .json file next to the synthetic image so that fMRIPrep uses it for distortion correction of the BOLD data (the synthetic image is labelled with the opposite phase encoding direction and the same total readout time as the BOLD data)
	jq -n --arg trt "$TRT" --arg bold "func/${id}_task-rest_bold.nii.gz" '{"PhaseEncodingDirection": "j-", "TotalReadoutTime": ($trt | tonumber), "IntendedFor": [$bold]}' > $BIDS_DIR/$id/fmap/${id}_acq-synbold_dir-AP_epi.json

	#run freesurfer on the T1 image (output is passed to fMRIPrep)
	recon-all -i $BIDS_DIR/$id/anat/${t1}.nii.gz -subjid $id -sd $WORK_DIR -all

	#add acquisition information missing from the BOLD .json file: phase encoding direction, total readout time, and slice timing (45 slices over the 3 s TR)
	jq --arg trt "$TRT" '. + {"PhaseEncodingDirection": "j", "TotalReadoutTime": ($trt | tonumber), "SliceTiming": [0.0, 0.06667, 0.13333, 0.2, 0.26667, 0.33333, 0.4, 0.46667, 0.53333, 0.6, 0.66667, 0.73333, 0.8, 0.86667, 0.93333, 1.0, 1.06667, 1.13333, 1.2, 1.26667, 1.33333, 1.4, 1.46667, 1.53333, 1.6, 1.66667, 1.73333, 1.8, 1.86667, 1.93333, 2.0, 2.06667, 2.13333, 2.2, 2.26667, 2.33333, 2.4, 2.46667, 2.53333, 2.6, 2.66667, 2.73333, 2.8, 2.86667, 2.93333]}' ${bold}.json > $WORK_DIR/tmp.json
	mv $WORK_DIR/tmp.json ${bold}.json

	#pre-processing with fMRIPrep (including distortion correction using the synthetic image above), with output in MNI space (2mm) and in CIFTI/grayordinate format (91k)
	apptainer run --cleanenv $BIND $FMRIPREP_SIF $BIDS_DIR $FMRIPREP_OUT participant \
		--participant-label ${id#sub-} \
		--fs-license-file $FS_LICENSE \
		--fs-subjects-dir $WORK_DIR \
		--work-dir $WORK_DIR \
		--output-spaces MNI152NLin6Asym:res-2 \
		--cifti-output 91k \
		--msm \
		--ignore t2w \
		--skip_bids_validation

	#ICA-AROMA, applied to the fMRIPrep output
	apptainer run --cleanenv $BIND $AROMA_SIF $BIDS_DIR $AROMA_OUT participant \
		--participant-label ${id#sub-} \
		-d fmriprep=$FMRIPREP_OUT \
		-w $WORK_DIR \
		--skip-bids-validation

	#denoising with XCP-D: regression of the ICA-AROMA noise components, removal of volumes with framewise displacement > 0.3 mm (at least 240 s of data must remain), and 4 mm FWHM smoothing
	apptainer run --cleanenv $BIND $XCPD_SIF --mode linc $FMRIPREP_OUT $XCPD_OUT participant \
		--participant-label ${id#sub-} \
		--datasets aroma=$AROMA_OUT \
		--fs-license-file $FS_LICENSE \
		--work-dir $WORK_DIR \
		--nuisance-regressors aroma \
		--smoothing 4 \
		--fd-thresh 0.3 \
		--min-time 240 \
		--abcc-qc n

	#remove temporary files
	rm -rf $WORK_DIR

done

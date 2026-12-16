#!/bin/bash

#This code documents the steps used to create the normative structural connectome (Human Connectome Project, "100 unrelated subjects", 3T diffusion MRI) for the following paper:

#Medial thalamic stimulation engages an endogenous pain-modulatory network

#Software: MRtrix3 (3.0.4), ANTs (2.4.4), FreeSurfer (8.0.0), FSL (6.0.6.4)

#Usage: bash HCP_structural_connectome.sh

#This script follows the same steps as PAIN_structural_connectome.sh (the pain-relevant connectome). The differences are:
# the HCP data are already corrected for motion, eddy-current and geometric distortions, and are already aligned to the T1 image
# the HCP data are multi-shell, so FOD images are estimated with multi-shell, multi-tissue CSD
# registration to template space uses both the T1 and T2 images

#For each subject:

#1. Convert DWI data from .nii.gz to .mif and embed diffusion gradient encoding information within the image header
#2. Upsample DWI data to 1mm iso
#3. Bias correction of DWI data using ANTs
#4. Generate brain mask
#5. Estimate subject-specific tissue response functions using 'dhollander' method (Dhollander, Thijs, David Raffelt, and Alan Connelly. "Unsupervised 3-tissue response function estimation from single-shell or multi-shell diffusion MR data without a co-registered T1 image." ISMRM Workshop on Breaking the Barriers of Diffusion MRI. Vol. 5. No. 5. ISMRM, 2016.)

#Then, across subjects:

#6. Average the subject-specific tissue response functions

#Then, for each subject:

#7. Generate fibre orientation distribution (FOD) images using multi-shell, multi-tissue CSD and the group-averaged tissue response functions
#8. 3-tissue bias field and intensity normalisation
#9. Skull-strip the T1 and T2 images (SynthStrip)
#10. Nonlinear registration of the T1 and T2 images to the MNI ICBM 2009b template (ANTs)
#11. Warp the white matter FOD image to template space (1mm), with FOD reorientation

#Finally, across subjects:

#12. Average the warped FOD images
#13. Average the warped T1 images
#14. Generate a "5 tissue type" segmentation from the group-average T1 using hybrid surface-volume method (Smith, R, Skoch, A, Bajada, CJ, et al. Hybrid surface-volume segmentation for improved anatomically-constrained tractography. Organisation for Human Brain Mapping. 2020:1034.)
#15. Generate whole-brain tractogram (5 million streamlines) from the group-average FOD image

set -e

#directories and files 
HCP_DIR=/path/to/HCP #where the minimally pre-processed HCP data are stored (<subject>/T1w/Diffusion and <subject>/T1w)
OUT_DIR=/path/to/HCP_DWI #where the processed data are stored
TEMPLATE_DIR=/path/to/MNI2009b #where the MNI ICBM 2009b template images are stored
SUBJECTS=$(cat /path/to/HCP_SUBJECTS.txt) #a .txt file listing the included HCP subject IDs (e.g., 100307, 100408, etc)

#template images (MNI ICBM 2009b nonlinear asymmetric 0.5 mm)
FIX_T1_HEAD=$TEMPLATE_DIR/t1_head.nii.gz
FIX_T2_HEAD=$TEMPLATE_DIR/t2_head.nii.gz
FIX_T1_BRAIN=$TEMPLATE_DIR/t1_synthstrip_nocsf.nii.gz #t1_head.nii.gz after mri_synthstrip --no-csf
FIX_T2_BRAIN=$TEMPLATE_DIR/t2_synthstrip_nocsf.nii.gz #t2_head.nii.gz after mri_synthstrip --no-csf
FIX_T1_1MM=$TEMPLATE_DIR/t1_1mm.nii #template T1 at 1mm, defines the grid of the warped FOD images

RF_DIR=$OUT_DIR/GROUP-RF #where the subject-specific tissue response functions are copied to, for group averaging
FOD_DIR=$OUT_DIR/MNI2009FOD #where the warped FOD images are stored, for group averaging
T1_DIR=$OUT_DIR/MNI2009T1 #where the warped T1 images are stored, for group averaging
AVG_DIR=$OUT_DIR/GROUP-AVG #where the group-average images and the tractogram are stored

export SUBJECTS_DIR=$OUT_DIR/freesurfer #where the FreeSurfer output is stored
mkdir -p $RF_DIR $FOD_DIR $T1_DIR $AVG_DIR $SUBJECTS_DIR

export MRTRIX_NTHREADS=8
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=8

#for each subject: DWI preparation and tissue response functions

for id in $SUBJECTS; do

	RAW_DIR=$HCP_DIR/$id/T1w/Diffusion
	PP_DIR=$OUT_DIR/$id
	mkdir -p $PP_DIR

	#convert diffusion data to mrtrix's mif/non-compressed format and embed diffusion gradient encoding information within the image header
	mrconvert $RAW_DIR/data.nii.gz $PP_DIR/DWI.mif -fslgrad $RAW_DIR/bvecs $RAW_DIR/bvals

	#upsample to 1mm
	mrgrid $PP_DIR/DWI.mif regrid $PP_DIR/DWI_1MM.mif -voxel 1

	#bias field correction using ants
	dwibiascorrect ants $PP_DIR/DWI_1MM.mif $PP_DIR/DWI_1MM_BC.mif

	#brain mask creation
	dwi2mask $PP_DIR/DWI_1MM_BC.mif $PP_DIR/MASK.mif

	#estimate subject-specific tissue response functions using 'dhollander' method
	dwi2response dhollander -voxels $PP_DIR/RF_VOXELS.mif $PP_DIR/DWI_1MM_BC.mif $RF_DIR/${id}_RF_WM.txt $RF_DIR/${id}_RF_GM.txt $RF_DIR/${id}_RF_CSF.txt

done

#across subjects: average the tissue response functions

responsemean $RF_DIR/*_RF_WM.txt $RF_DIR/GROUP_RF_WM.txt
responsemean $RF_DIR/*_RF_GM.txt $RF_DIR/GROUP_RF_GM.txt
responsemean $RF_DIR/*_RF_CSF.txt $RF_DIR/GROUP_RF_CSF.txt

#for each subject: FOD images, registration to template space, warping of FOD images

for id in $SUBJECTS; do

	PP_DIR=$OUT_DIR/$id
	MOV_T1_HEAD=$HCP_DIR/$id/T1w/T1w_acpc_dc_restore.nii.gz
	MOV_T2_HEAD=$HCP_DIR/$id/T1w/T2w_acpc_dc_restore.nii.gz
	MOV_T1_BRAIN=$PP_DIR/T1_brain_nocsf.nii.gz
	MOV_T2_BRAIN=$PP_DIR/T2_brain_nocsf.nii.gz
	cd $PP_DIR

	#generate fod images using multi-shell, multi-tissue CSD and the group-averaged tissue response functions
	dwi2fod msmt_csd $PP_DIR/DWI_1MM_BC.mif $RF_DIR/GROUP_RF_WM.txt $PP_DIR/WMFOD.mif $RF_DIR/GROUP_RF_GM.txt $PP_DIR/GM.mif $RF_DIR/GROUP_RF_CSF.txt $PP_DIR/CSF.mif -mask $PP_DIR/MASK.mif

	#3-tissue bias field and intensity normalisation
	mtnormalise $PP_DIR/WMFOD.mif $PP_DIR/WMFOD_NORM.mif $PP_DIR/GM.mif $PP_DIR/GM_NORM.mif $PP_DIR/CSF.mif $PP_DIR/CSF_NORM.mif -mask $PP_DIR/MASK.mif

	#skull-strip the T1 and T2 images
	mri_synthstrip -i $MOV_T1_HEAD -o $MOV_T1_BRAIN --no-csf
	mri_synthstrip -i $MOV_T2_HEAD -o $MOV_T2_BRAIN --no-csf

	#nonlinear registration to the MNI ICBM 2009b template, driven by the T1 and T2 images (with and without skull)
	antsRegistration \
		--verbose 1 \
		--dimensionality 3 \
		--float 0 \
		--write-composite-transform 0 \
		--output [${id}2MNI2009b,${id}2MNI2009b.nii.gz] \
		--interpolation Linear \
		--use-histogram-matching 1 \
		--winsorize-image-intensities [0.005,0.995] \
		--initial-moving-transform [$FIX_T1_HEAD,$MOV_T1_HEAD,1] \
		--transform Rigid[0.15] \
			--metric MI[$FIX_T1_HEAD,$MOV_T1_HEAD,1,32,Regular,0.25] \
			--convergence [1000x500x250x100,1e-6,10] \
			--shrink-factors 8x4x2x1 \
			--smoothing-sigmas 3x2x1x0vox \
		--transform Affine[0.15] \
			--metric MI[$FIX_T1_HEAD,$MOV_T1_HEAD,1,32,Regular,0.25] \
			--convergence [1000x500x250x100,1e-6,10] \
			--shrink-factors 8x4x2x1 \
			--smoothing-sigmas 3x2x1x0vox \
		--transform SyN[0.1,3,0] \
			--metric CC[$FIX_T1_HEAD,$MOV_T1_HEAD,0.15,4] \
			--metric CC[$FIX_T2_HEAD,$MOV_T2_HEAD,0.15,4] \
			--metric CC[$FIX_T1_BRAIN,$MOV_T1_BRAIN,0.35,4] \
			--metric CC[$FIX_T2_BRAIN,$MOV_T2_BRAIN,0.35,4] \
			--convergence [100x70x50x20,1e-6,10] \
			--shrink-factors 8x4x2x1 \
			--smoothing-sigmas 3x2x1x0vox

	#convert the ants transforms to a warp that mrtrix can use
	warpinit $HCP_DIR/$id/T1w/T1w_acpc_dc_restore_brain.nii.gz ${id}_identity_warp[].nii.gz
	for p in 0 1 2; do
		WarpImageMultiTransform 3 ${id}_identity_warp${p}.nii.gz ${id}_mrtrix_warp${p}.nii.gz -R $FIX_T1_1MM ${id}2MNI2009b1Warp.nii.gz ${id}2MNI2009b0GenericAffine.mat
	done
	warpcorrect ${id}_mrtrix_warp[].nii.gz ${id}_mrtrix_warp_corrected.mif

	#warp the white matter FOD image to template space, with FOD reorientation
	mrtransform $PP_DIR/WMFOD_NORM.mif -warp ${id}_mrtrix_warp_corrected.mif -reorient_fod yes $FOD_DIR/${id}_WMFOD_NORM_WARP2MNI2009.mif

	#keep the warped T1 image (written by antsRegistration), for group averaging
	mv ${id}2MNI2009b.nii.gz $T1_DIR

done

#across subjects: group averages, 5 tissue type image, tractography 

cd $AVG_DIR

#average the warped FOD images
mrmath $FOD_DIR/*_WARP2MNI2009.mif mean -keep_unary_axes HCP100SUBJ_AVGFOD_MNI2009b.mif

#average the warped T1 images
mrmath $T1_DIR/*2MNI2009b.nii.gz mean HCP100SUBJ_AVGT1_MNI2009b.nii.gz

#run freesurfer on the group-average T1, then generate a "5 tissue type" segmentation using hybrid surface-volume method
recon-all -i HCP100SUBJ_AVGT1_MNI2009b.nii.gz -subjid HCP100SUBJ_AVGT1 -all
5ttgen hsvs $SUBJECTS_DIR/HCP100SUBJ_AVGT1 HCP100SUBJ_AVGT1_5TT.mif -nocrop

#generate whole-brain tractogram (5 mill streamlines) using iFOD2 algorithm, anatomically-constrained tractography and dynamic seeding - minimum length = 10mm and maximum length = 250mm
tckgen -algorithm iFOD2 -select 5000000 -step 0.5 -angle 45 -cutoff 0.05 -minlength 10 -maxlength 250 -act HCP100SUBJ_AVGT1_5TT.mif -backtrack -crop_at_gmwmi -seed_dynamic HCP100SUBJ_AVGFOD_MNI2009b.mif HCP100SUBJ_AVGFOD_MNI2009b.mif HCP100SUBJ_tracts_5mill_wholebrain_ds_min10mm_max250mm_backtrack_gmwmi_act.tck

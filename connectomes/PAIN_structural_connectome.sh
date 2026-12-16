#!/bin/bash

#This code documents the steps used to create the pain-relevant structural connectome (100 adults with trigeminal neuralgia, 3T diffusion MRI; OpenNeuro ds005713) for the following paper:

#Medial thalamic stimulation engages an endogenous pain-modulatory network

#Software: MRtrix3 (3.0.4), MRtrix3Tissue (5.2.9), ANTs (2.4.4), FreeSurfer (8.0.0), FSL (6.0.6.4), Synb0-DISCO (Apptainer container)

#Usage: bash PAIN_structural_connectome.sh

#This script follows the same steps as HCP_structural_connectome.sh (the normative connectome). The differences are:
# the data downloaded from OpenNeuro are not pre-processed; the DWI data are first denoised, unringed, and corrected for motion, eddy-current and geometric distortions, and the T1 image is aligned to the DWI data
# the data are single-shell, so FOD images are estimated with single-shell 3-tissue CSD (https://3tissue.github.io/doc/ss3t-csd.html; see also https://www.researchgate.net/publication/301766619_A_novel_iterative_approach_to_reap_the_benefits_of_multi-tissue_CSD_from_just_single-shell_b0_diffusion_MRI_data)
# registration to template space uses the T1 image only (no T2 image consistently available)

#For each subject:

#1. Reorient and crop the T1 image, run FreeSurfer, create head and brain masks, bias correction
#2. Convert DWI data from .nii.gz to .mif and embed diffusion gradient encoding information within the image header
#3. Denoising and removal of Gibbs ringing
#4. Correction of geometric distortions (Synb0-DISCO, which synthesises an undistorted b0 image from the T1 image, for use in FSL's topup), motion and eddy currents (FSL's eddy)
#5. Bias correction of DWI data using ANTs
#6. Estimate subject-specific tissue response functions using 'dhollander' method (Dhollander, Thijs, David Raffelt, and Alan Connelly. "Unsupervised 3-tissue response function estimation from single-shell or multi-shell diffusion MR data without a co-registered T1 image." ISMRM Workshop on Breaking the Barriers of Diffusion MRI. Vol. 5. No. 5. ISMRM, 2016.)
#7. Upsample DWI data to 1mm iso
#8. Register the DWI data to the T1 image (boundary-based registration), then bring the T1 images and brain mask into DWI space

#Then across subjects:

#9. Average the subject-specific tissue response functions

#Then for each subject:

#10. Generate fibre orientation distribution (FOD) images using single-shell 3-tissue CSD and the group-averaged tissue response functions
#11. 3-tissue bias field and intensity normalisation
#12. Skull-strip the T1 image (SynthStrip)
#13. Nonlinear registration of the T1 image to the MNI ICBM 2009b template (ANTs)
#14. Warp the white matter FOD image to template space (1mm), with FOD reorientation

#Finally, across subjects:

#15. Average the warped FOD images
#16. Average the warped T1 images
#17. Generate a "5 tissue type" segmentation from the group-average T1 using hybrid surface-volume method (Smith, R, Skoch, A, Bajada, CJ, et al. Hybrid surface-volume segmentation for improved anatomically-constrained tractography. Organisation for Human Brain Mapping. 2020:1034.)
#18. Generate whole-brain tractogram (5 million streamlines) from the group-average FOD image

set -e

#directories and files
BIDS_DIR=/path/to/ds005713 #where the downloaded dataset is stored (<subject>/anat and <subject>/dwi)
OUT_DIR=/path/to/ds005713_pp #where the processed data are stored
TEMPLATE_DIR=/path/to/MNI2009b #where the MNI ICBM 2009b template images are stored (see below)
SYNB0_SIF=/path/to/synb0_latest.sif #Synb0-DISCO container
FS_LICENSE=/path/to/license.txt #FreeSurfer license, needed by Synb0-DISCO
SUBJECTS=$(cat /path/to/PAIN_SUBJECTS.txt) #a .txt file listing the subject IDs (e.g., sub-009, sub-010, etc)
T1_LIST=/path/to/best_T1_per_subject.tsv #a .tsv file listing, for each subject, the name of the T1 image used

#template images (MNI ICBM 2009b nonlinear asymmetric)
FIX_T1_HEAD=$TEMPLATE_DIR/t1_head.nii.gz
FIX_T1_BRAIN=$TEMPLATE_DIR/t1_synthstrip_nocsf.nii.gz #t1_head.nii.gz after mri_synthstrip --no-csf
FIX_T1_1MM=$TEMPLATE_DIR/t1_1mm.nii #template T1 at 1mm, defines the grid of the warped FOD images

RF_DIR=$OUT_DIR/GROUP-RF #where the subject-specific tissue response functions are copied to, for group averaging
FOD_DIR=$OUT_DIR/MNI2009FOD #where the warped FOD images are stored, for group averaging
T1_DIR=$OUT_DIR/MNI2009T1 #where the warped T1 images are stored, for group averaging
AVG_DIR=$OUT_DIR/GROUP-AVG #where the group-average images and the tractogram are stored
export SUBJECTS_DIR=$OUT_DIR/freesurfer #where the FreeSurfer output is stored
mkdir -p $RF_DIR $FOD_DIR $T1_DIR $AVG_DIR $SUBJECTS_DIR

export MRTRIX_NTHREADS=8
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=8

#for each subject: T1 and DWI pre-processing, tissue response functions

for id in $SUBJECTS; do

	PP_DIR=$OUT_DIR/$id
	SYNB0_DIR=$PP_DIR/SynB0-DISCO
	mkdir -p $PP_DIR $SYNB0_DIR/INPUTS $SYNB0_DIR/OUTPUTS
	cd $PP_DIR
	t1=$(grep $id $T1_LIST | awk '{print $2}')
	dwi=$BIDS_DIR/$id/dwi/${id}_run-01_dwi

	#reorient and crop the T1 image
	fslreorient2std $BIDS_DIR/$id/anat/${t1}.nii.gz T1_ro.nii.gz
	robustfov -i T1_ro.nii.gz -r T1_crop_ro.nii.gz

	#run freesurfer (needed for registering the DWI data to the T1 image)
	recon-all -i T1_crop_ro.nii.gz -subjid $id -all

	#create head mask and brain mask, then bias correction of the T1 image with and without skull
	bet T1_crop_ro.nii.gz bet -A
	mv bet_outskin_mask.nii.gz T1_headmask.nii.gz
	fslmaths T1_crop_ro.nii.gz -mul T1_headmask.nii.gz T1_head.nii.gz
	mri_synthstrip -i T1_crop_ro.nii.gz -m T1_brainmask.nii.gz -o T1_brain.nii.gz
	N4BiasFieldCorrection -d 3 -i T1_brain.nii.gz -x T1_brainmask.nii.gz -o T1_brain_biascorr.nii.gz
	N4BiasFieldCorrection -d 3 -i T1_head.nii.gz -x T1_headmask.nii.gz -o T1_head_biascorr.nii.gz

	#convert diffusion data to mrtrix's mif/non-compressed format and embed diffusion gradient encoding information within the image header
	mrconvert ${dwi}.nii.gz DWI.mif -fslgrad ${dwi}.bvec ${dwi}.bval

	#denoising and removal of Gibbs ringing
	dwidenoise DWI.mif DWI_DN.mif
	mrdegibbs DWI_DN.mif DWI_DN_UR.nii.gz

	#mean b0 image and brain mask (from the distorted images)
	dwiextract DWI.mif - -bzero | mrmath - mean MEANB0_DIST.nii.gz -axis 3
	mri_synthstrip -i MEANB0_DIST.nii.gz -m DWI_MASK_DIST.nii.gz

	#inputs required for Synb0-DISCO: mean b0 image, T1 image, and acquisition parameters
	#acqparams.txt assumes AP (j-) phase encoding direction. the total readout time from the .json file (0.262) is rejected by eddy as not realistic, so 0.1 is used instead (see https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/eddy/Faq)
	cp MEANB0_DIST.nii.gz $SYNB0_DIR/INPUTS/b0.nii.gz
	cp T1_head_biascorr.nii.gz $SYNB0_DIR/INPUTS/T1.nii.gz
	printf "0 -1 0 0.1\n0 -1 0 0\n" > $SYNB0_DIR/INPUTS/acqparams.txt

	#run Synb0-DISCO (synthesises an undistorted b0 image from the T1 image, then runs topup)
	apptainer run -e -B $SYNB0_DIR/INPUTS/:/INPUTS -B $SYNB0_DIR/OUTPUTS/:/OUTPUTS -B $FS_LICENSE:/extra/freesurfer/license.txt $SYNB0_SIF

	#run eddy, using the topup output from Synb0-DISCO
	cd $SYNB0_DIR/OUTPUTS
	mrinfo $PP_DIR/DWI.mif -export_grad_fsl bvecs.txt bvals.txt
	for i in $(cat bvals.txt); do printf "1 "; done > index.txt
	eddy --imain=$PP_DIR/DWI_DN_UR.nii.gz --mask=$PP_DIR/DWI_MASK_DIST.nii.gz --acqp=$SYNB0_DIR/INPUTS/acqparams.txt --index=index.txt --bvecs=bvecs.txt --bvals=bvals.txt --topup=topup --out=eddy_unwarped_images -v
	cd $PP_DIR

	#convert eddy output back to .mif, with the rotated gradient directions
	mrconvert $SYNB0_DIR/OUTPUTS/eddy_unwarped_images.nii.gz -fslgrad $SYNB0_DIR/OUTPUTS/eddy_unwarped_images.eddy_rotated_bvecs $SYNB0_DIR/OUTPUTS/bvals.txt DWI_DN_UR_EC.mif

	#bias field correction using ants
	dwibiascorrect ants DWI_DN_UR_EC.mif DWI_DN_UR_EC_BC.mif

	#estimate subject-specific tissue response functions using 'dhollander' method
	dwi2response dhollander -voxels RF_VOXELS.mif DWI_DN_UR_EC_BC.mif $RF_DIR/${id}_RF_WM.txt $RF_DIR/${id}_RF_GM.txt $RF_DIR/${id}_RF_CSF.txt

	#upsample to 1mm
	mrgrid DWI_DN_UR_EC_BC.mif regrid DWI_1MM_BC.mif -voxel 1

	#register the mean b0 image (1mm) to the T1 image using boundary-based registration, then invert the transform
	dwiextract DWI_1MM_BC.mif - -bzero | mrmath - mean MEANB0_1MM.nii.gz -axis 3
	bbregister --s $id --mov MEANB0_1MM.nii.gz --reg MEANB02MRI.lta --dti --o MEANB02MRI.nii.gz
	lta_convert --inlta MEANB02MRI.lta --invert --outlta MEANB02MRI_inv.lta

	#bring the T1 images (brain, head) and the brain mask into DWI space
	mri_vol2vol --mov T1_brain_biascorr.nii.gz --targ MEANB0_1MM.nii.gz --lta MEANB02MRI_inv.lta --o T1_brain_biascorr2DWI.nii.gz
	mri_vol2vol --mov T1_head_biascorr.nii.gz --targ MEANB0_1MM.nii.gz --lta MEANB02MRI_inv.lta --o T1_head_biascorr2DWI.nii.gz
	mri_vol2vol --mov T1_brainmask.nii.gz --targ MEANB0_1MM.nii.gz --lta MEANB02MRI_inv.lta --o MASK.nii.gz --nearest

done

#across subjects: average the tissue response functions

responsemean $RF_DIR/*_RF_WM.txt $RF_DIR/GROUP_RF_WM.txt
responsemean $RF_DIR/*_RF_GM.txt $RF_DIR/GROUP_RF_GM.txt
responsemean $RF_DIR/*_RF_CSF.txt $RF_DIR/GROUP_RF_CSF.txt

#for each subject: FOD images, registration to template space, warping of FOD images

for id in $SUBJECTS; do

	PP_DIR=$OUT_DIR/$id
	MOV_T1_HEAD=$PP_DIR/T1_head_biascorr2DWI.nii.gz
	MOV_T1_BRAIN=$PP_DIR/T1_brain_nocsf_biascorr2DWI.nii.gz
	cd $PP_DIR

	#generate fod images using single-shell 3-tissue CSD (MRtrix3Tissue) and the group-averaged tissue response functions
	ss3t_csd_beta1 $PP_DIR/DWI_1MM_BC.mif $RF_DIR/GROUP_RF_WM.txt $PP_DIR/WMFOD.mif $RF_DIR/GROUP_RF_GM.txt $PP_DIR/GM.mif $RF_DIR/GROUP_RF_CSF.txt $PP_DIR/CSF.mif -mask $PP_DIR/MASK.nii.gz

	#3-tissue bias field and intensity normalisation
	mtnormalise $PP_DIR/WMFOD.mif $PP_DIR/WMFOD_NORM.mif $PP_DIR/GM.mif $PP_DIR/GM_NORM.mif $PP_DIR/CSF.mif $PP_DIR/CSF_NORM.mif -mask $PP_DIR/MASK.nii.gz

	#skull-strip the T1 image, then bring into DWI space
	mri_synthstrip -i T1_head_biascorr.nii.gz -m T1_brainmask_nocsf.nii.gz --no-csf
	fslmaths T1_head_biascorr.nii.gz -mul T1_brainmask_nocsf.nii.gz T1_brain_nocsf_biascorr.nii.gz
	mri_vol2vol --mov T1_brain_nocsf_biascorr.nii.gz --targ MEANB0_1MM.nii.gz --lta MEANB02MRI_inv.lta --o $MOV_T1_BRAIN

	#nonlinear registration to the MNI ICBM 2009b template, driven by the T1 image (with and without skull)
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
			--metric CC[$FIX_T1_HEAD,$MOV_T1_HEAD,0.3,4] \
			--metric CC[$FIX_T1_BRAIN,$MOV_T1_BRAIN,0.7,4] \
			--convergence [100x70x50x20,1e-6,10] \
			--shrink-factors 8x4x2x1 \
			--smoothing-sigmas 3x2x1x0vox

	#convert the ants transforms to a warp that mrtrix can use
	warpinit $PP_DIR/T1_brain_biascorr2DWI.nii.gz ${id}_identity_warp[].nii.gz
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
mrmath $FOD_DIR/*_WARP2MNI2009.mif mean -keep_unary_axes PAIN100SUBJ_AVGFOD_MNI2009b.mif

#average the warped T1 images
mrmath $T1_DIR/*2MNI2009b.nii.gz mean PAIN100SUBJ_AVGT1_MNI2009b.nii.gz

#run freesurfer on the group-average T1, then generate a "5 tissue type" segmentation using hybrid surface-volume method
recon-all -i PAIN100SUBJ_AVGT1_MNI2009b.nii.gz -subjid PAIN100SUBJ_AVGT1 -all
5ttgen hsvs $SUBJECTS_DIR/PAIN100SUBJ_AVGT1 PAIN100SUBJ_AVGT1_5TT.mif -nocrop

#generate whole-brain tractogram (5mill streamlines) using iFOD2 algorithm, anatomically-constrained tractography and dynamic seeding - minimum length=10mm and maximum length=250mm
tckgen -algorithm iFOD2 -select 5000000 -step 0.5 -angle 45 -cutoff 0.05 -minlength 10 -maxlength 250 -act PAIN100SUBJ_AVGT1_5TT.mif -backtrack -crop_at_gmwmi -seed_dynamic PAIN100SUBJ_AVGFOD_MNI2009b.mif PAIN100SUBJ_AVGFOD_MNI2009b.mif PAIN100SUBJ_tracts_5mill_wholebrain_ds_min10mm_max250mm_backtrack_gmwmi_act.tck
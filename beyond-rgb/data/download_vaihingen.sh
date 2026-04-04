#!/bin/bash
# =============================================================================
# Download instructions for the ISPRS Vaihingen dataset
# =============================================================================
#
# The ISPRS Vaihingen dataset requires registration, so it cannot be 
# downloaded directly via automated tools like wget. You must download 
# the files manually.
#
# STEP 1: IRRG Tiles, DSM, and Ground Truth
# -----------------------------------------
# 1. Go to: https://www.kaggle.com/datasets/bkfateam/potsdamvaihingen?resource=download#
#
# 2. Click on "Download" and select "Download dataset as zip (15 GB)".
#
# 3. Extract the zip file and navigate to the directory "ISPRS_semantic_labeling_Vaihingen". 
#    Inside "ISPRS_semantic_labeling_Vaihingen" you will find three folders viz. "top", 
#    "gts_for_participants" and "dsm".
#
# 4. Extract the files into your project so they match this structure:
#    - Copy the contents of "top" folder to: data/vaihingen/top/
#    - Copy the contents of "gts_for_participants" folder to: data/vaihingen/gts_for_participants/
#    - Copy the contents of "dsm" folder to: data/vaihingen/dsm/
#
# STEP 2: Normalized DSM (nDSM)
# -----------------------------
# The nDSM data is provided courtesy of Markus Gerke.
#
# 1. Download the dataset from this Google Drive link (provided via the official repository):
#    https://drive.google.com/open?id=1R4p4F2-6Ks3CeFo4qBPjcBRDNnoW9zuG
#
# 2. Extract the files into the following directory:
#    data/vaihingen/ndsm/
#
# STEP 3: Verify
# ---------------
# After downloading, run:
#   python scripts/preprocess.py
# 
# This will verify all files are in place and compute preprocessing artifacts.
#
# =============================================================================
# Expected file listing after download:
# =============================================================================
# data/vaihingen/
# ├── top/
# │   ├── top_mosaic_09cm_area1.tif
# │   ├── top_mosaic_09cm_area3.tif
# │   ├── top_mosaic_09cm_area5.tif
# │   ├── top_mosaic_09cm_area7.tif
# │   ├── top_mosaic_09cm_area11.tif
# │   ├── top_mosaic_09cm_area13.tif
# │   ├── top_mosaic_09cm_area15.tif
# │   ├── top_mosaic_09cm_area17.tif
# │   ├── top_mosaic_09cm_area21.tif
# │   ├── top_mosaic_09cm_area23.tif
# │   ├── top_mosaic_09cm_area26.tif
# │   ├── top_mosaic_09cm_area28.tif
# │   ├── top_mosaic_09cm_area30.tif
# │   ├── top_mosaic_09cm_area32.tif
# │   ├── top_mosaic_09cm_area34.tif
# │   └── top_mosaic_09cm_area37.tif
# ├── dsm/
# │   └── dsm_09cm_matching_area{N}.tif  (same IDs)
# ├── ndsm/
# │   └── (nDSM files for each tile)
# └── gts_for_participants/
#     └── top_mosaic_09cm_area{N}.tif  (same IDs, RGB label images)

echo "Please download the dataset manually following the instructions above."
echo "Then run: python scripts/preprocess.py"

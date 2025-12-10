#!/bin/bash -l

#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --mem 32G
#SBATCH --time 32:00:00
#SBATCH --account lpdi

module purge
conda activate fragdesign_new
cd /home/igashov/FragmentScope

ROOT_DIR=/home/igashov/work/FragmentScopePLE
MODEL=ssl_GB750_ES_AFF_4_cosr01_20231030_163838_epoch_34

python -W ignore prepare_fragment_patches.py \
                 --ligands ${ROOT_DIR}/ligands \
                 --surfaces ${ROOT_DIR}/${MODEL}/surfaces \
                 --interactions_filtered ${ROOT_DIR}/interactions_filtered.csv \
                 --patches ${ROOT_DIR}/${MODEL}/patches_plip \
                 --radius 3.0 \
                 --interaction_profiles ${ROOT_DIR}/plip_combined.csv
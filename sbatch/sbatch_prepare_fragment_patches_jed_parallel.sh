#!/bin/bash -l

#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 1
#SBATCH --mem 16G
#SBATCH --account lpdi
#SBATCH --time 00:30:00
#SBATCH --array 0-499
#SBATCH --output ./slurm-%A_%a.out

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
                 --interaction_profiles ${ROOT_DIR}/plip.csv \
                 --job_id ${SLURM_ARRAY_TASK_ID} \
                 --n_jobs ${SLURM_ARRAY_TASK_COUNT}
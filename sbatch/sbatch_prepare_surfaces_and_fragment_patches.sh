#!/bin/bash -l

#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gres gpu:1
#SBATCH --mem 30G
#SBATCH --time 72:00:00
#SBATCH --account lpdi

module purge
conda activate fragdesign_new
cd /home/igashov/FragmentScope

ROOT_DIR=/home/igashov/work/FragmentScopePLE
MODEL=ssl_GB750_ES_AFF_4_cosr01_20231030_163838_epoch_34

python -W ignore prepare_surfaces.py \
                 --root_dir $ROOT_DIR \
                 --in_dir ${ROOT_DIR}/chains_protonated \
                 --checkpoint ${ROOT_DIR}/models/${MODEL} \
                 --device cuda:0

python -W ignore prepare_fragment_patches.py \
                 --ligands ${ROOT_DIR}/ligands \
                 --surfaces ${ROOT_DIR}/${MODEL}/surfaces \
                 --patches ${ROOT_DIR}/${MODEL}/patches \
                 --radius 3.0
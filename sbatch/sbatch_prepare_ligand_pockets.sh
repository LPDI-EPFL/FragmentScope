#!/bin/bash -l

#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --mem 100G
#SBATCH --time 5:00:00
#SBATCH --account lpdi

module purge
module load gcc cmake python/3.7.7 openbabel
source /home/igashov/work/venvs/fragmentscope/bin/activate
cd /home/igashov/FragmentScope

LIGANDS_MOAD=/home/igashov/work/diffusion_linker_data/e3_ddpm_linker_design/bindingmoad/ligands
PROTEINS_MOAD=/home/igashov/work/diffusion_linker_data/e3_ddpm_linker_design/bindingmoad/proteins
ROOT_DIR=/home/igashov/work/FragmentScopeData
REDUCE=/home/igashov/work/tools/reduce

python -W ignore prepare_ligand_pockets.py \
                 --table ${ROOT_DIR}/valid_ligands.csv \
                 --ligands $LIGANDS_MOAD \
                 --surfaces ${ROOT_DIR}/dMaSIF_search_3layer_16dims_9A_0.7res_150sup_epoch33/surfaces \
                 --pockets ${ROOT_DIR}/dMaSIF_search_3layer_16dims_9A_0.7res_150sup_epoch33/pockets \
                 --radius 3.0

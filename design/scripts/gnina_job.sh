#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --mem 64gb
#SBATCH --time 01:00:00

# Load any necessary modules (adjust as needed for your environment)
source ~/.bashrc
conda init --all
conda activate gnina


# Process IDs sequentially within the specified range
for i in $(seq $START_IDX $END_IDX)
do
    gnina -r ${TARGET}\
        -l ${INPUT}${i}_opti.sdf\
        --autobox_ligand ${ORIG_SDF}\
        -o ${OUTPUT}${i}_docked.sdf

done

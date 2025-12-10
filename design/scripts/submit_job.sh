#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:2
#SBATCH --mem 64gb
#SBATCH --time 10:00:00

# Load any necessary modules (adjust as needed for your environment)
source ~/.bashrc
conda init --all
conda activate prosurf

module load gcc
module load openbabel

# Process IDs sequentially within the specified range
for i in $(seq $START_IDX $END_IDX)
do
    python3.1 -W ignore /work/lpdi/users/evgenia/DiffLinker//generate_with_protein.py \
        --fragments ${PAIRS_DIR}/${i}.sdf \
        --protein ${TARGET_PDB}\
        --model  /work/lpdi/users/evgenia/DiffLinker/models/pockets_difflinker_full_no_anchors_fc.ckpt \
        --linker_size 0,18 \
        --n_samples ${N_LINKS} \
        --output ${OUTPUT}/${i} \
        --max_batch_size 8
done

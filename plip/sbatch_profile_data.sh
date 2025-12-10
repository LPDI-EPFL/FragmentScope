#!/bin/bash -l

#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --cpus-per-task 1
#SBATCH --mem 6G
#SBATCH --account lpdi
#SBATCH --time 00:30:00
#SBATCH --array 0-499
#SBATCH --output ./slurm-%A_%a.out


conda activate plip_pymol_rdkit
cd /home/igashov/FragmentScope/plip

python profile_data.py \
       --ligands /home/igashov/work/FragDesignV2/dataset/ligands \
       --chains_protonated /home/igashov/work/FragDesignV2/dataset/chains_protonated \
       --interactions_filtered /home/igashov/work/FragDesignV2/dataset/interactions.csv \
       --output_dir /home/igashov/work/FragDesignV2/dataset/plip \
       --job_id ${SLURM_ARRAY_TASK_ID} \
       --n_jobs ${SLURM_ARRAY_TASK_COUNT}
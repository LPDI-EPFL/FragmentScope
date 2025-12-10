#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --mem 64gb
#SBATCH --time 01:00:00


#dependencies to be included in the GitHub?
PLE_CHECKPOINT=/work/lpdi/users/ilia/FragmentScopePLE/models/ssl_GB750_ES_AFF_4_cosr01_20231030_163838_epoch_34
REDUCE=/work/lpdi/users/ilia/tools/reduce

#default library
LIBRARY=../patches/patches_plip

while getopts ":f:p:r:n:o:q:l:" opt; do
  case $opt in
    f) FRAGSCOPE="$OPTARG"
    ;;
    p) INPUT_PROTEIN="$OPTARG"
    ;;
    r) REFERENCE_FRAGMENT="$OPTARG"
    ;;
    n) N_CANDIDATES="$OPTARG"
    ;;
    o) OUTPUT_DIR="$OPTARG"
    ;;
    q) QUERY_NAME="$OPTARG"
    ;;
    l) LIBRARY="$OPTARG"
    ;;
    \?) echo "Invalid option -$OPTARG" >&2
    exit 1
    ;;
  esac
done

module purge
conda activate prosurf


python -W ignore ${FRAGSCOPE}/fragment_search.py \
                 --input_protein ${INPUT_PROTEIN} \
                 --reference_fragment ${REFERENCE_FRAGMENT} \
                 --n_candidates ${N_CANDIDATES} \
                 --output_dir ${OUTPUT_DIR} \
                 --query_name ${QUERY_NAME} \
                 --patches_dir ${LIBRARY} \
                 --checkpoint ${PLE_CHECKPOINT} \
                 --reduce ${REDUCE} \
                 --patch_radius 3.0 \
                 \
                 --distance_threshold 2.0 \
                 --ransac_n 3 \
                 --max_iter 100000 \
                 --max_validation 10000 \
                 --icp point-to-point \
                 \
                 --device cuda:0 \
                 --seed 42 \
		 --valid_only \
		 --remove_phosphates \
		 --interactions 'all'\
		           
		          

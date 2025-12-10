LIGANDS_MOAD=/work/lpdi/users/ilia/FragmentScopePLE/ligands
PROTEINS_MOAD=/work/lpdi/users/ilia/FragmentScopePLE/chains_protonated
ROOT_DIR=/work/lpdi/users/ilia/FragmentScopePLE
REDUCE=/work/lpdi/users/ilia/tools/reduce
PLE_CHECKPOINT=ssl_GB750_ES_AFF_4_cosr01_20231030_163838_epoch_34
PATH_=/work/lpdi/users/evgenia/PLE_patches

while getopts ":p:r:n:o:q:e:" opt; do
  case $opt in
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
    e) ENVIRONMENT="$OPTARG"
    ;;
    \?) echo "Invalid option -$OPTARG" >&2
    exit 1
    ;;
  esac
done

module purge
conda activate $ENVIRONMENT

#echo $INPUT_PROTEIN
#echo $REFERENCE_FRAGMENT
#echo $N_CANDIDATES
#echo $OUTPUT_DIR
#echo $QUERY_NAME

python -W ignore ../fragment_search_original.py \
                 --input_protein $INPUT_PROTEIN \
                 --reference_fragment $REFERENCE_FRAGMENT \
                 --n_candidates $N_CANDIDATES \
                 --output_dir $OUTPUT_DIR \
                 --query_name $QUERY_NAME \
                 --patches_dir $PATH_ \
                 --checkpoint ${ROOT_DIR}/models/${PLE_CHECKPOINT} \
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
                 --seed 42

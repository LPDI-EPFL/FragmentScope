LIGANDS_MOAD=/work/lpdi/users/ilia/diffusion_linker_data/e3_ddpm_linker_design/bindingmoad/ligands
PROTEINS_MOAD=/work/lpdi/users/ilia/diffusion_linker_data/e3_ddpm_linker_design/bindingmoad/proteins
ROOT_DIR=/work/lpdi/users/ilia/FragmentScopeData
REDUCE=/work/lpdi/users/ilia/tools/reduce

DMASIF_CHECKPOINT=dMaSIF_search_3layer_16dims_9A_0.7res_150sup_epoch33
SCORING_CHECKPOINT=/work/lpdi/users/ilia/decoding_fingerprints_v2/dMaSIF_search_3layer_16dims_9A_0.7res_150sup_epoch33/ligand_scoring/radius_2/checkpoints/26164b7799ef46fda95acb4ec29a986f/26164b7799ef46fda95acb4ec29a986f_epoch=12.ckpt

while getopts ":p:r:n:o:q:e:" opt; do
  case $opt in
    p) INPUT_PROTEIN="$OPTARG"
    ;;
    r) REFERENCE_LIGAND="$OPTARG"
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
#echo $REFERENCE_LIGAND
#echo $N_CANDIDATES
#echo $OUTPUT_DIR
#echo $QUERY_NAME

python -W ignore ligand_search.py \
                 --input_protein $INPUT_PROTEIN \
                 --reference_ligand $REFERENCE_LIGAND \
                 --n_candidates $N_CANDIDATES \
                 --output_dir $OUTPUT_DIR \
                 --query_name $QUERY_NAME \
                 --pockets_dir ${ROOT_DIR}/${DMASIF_CHECKPOINT}/pockets \
                 --checkpoint ${ROOT_DIR}/models/${DMASIF_CHECKPOINT} \
                 --reduce ${REDUCE} \
                 --pocket_radius 3.0 \
                 \
                 --experiment_name None \
                 --embedding_layer dMaSIF \
                 --search True \
                 --radius 9.0 \
                 --n_layers 3 \
                 --emb_dims 16 \
                 --sup_sampling 150 \
                 --resolution 0.7 \
                 --device cuda:0 \
                 \
                 --distance_threshold 2.0 \
                 --ransac_n 3 \
                 --max_iter 100000 \
                 --max_validation 10000 \
                 --icp point-to-point \
                 \
                 --scoring_checkpoint ${SCORING_CHECKPOINT}
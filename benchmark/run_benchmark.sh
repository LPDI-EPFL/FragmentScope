#!/bin/bash
# FragmentScope benchmark for one query protein.
# Run locally:   bash benchmark/run_benchmark.sh
# Run on SLURM:  sbatch benchmark/run_benchmark.sh
#
#SBATCH --job-name=fragmentscope_benchmark
#SBATCH --output=logs/benchmark_%j.out
#SBATCH --error=logs/benchmark_%j.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00

# ── Paths: edit these, or set them as environment variables ─────────────────
DATA=${DATA:-./data_files}                  # folder downloaded from Zenodo
PATCHES_DIR=${PATCHES_DIR:-$DATA/patches}
CHECKPOINT=${CHECKPOINT:-$DATA/models/fragmentscope_ple.ckpt}
REDUCE=${REDUCE:-reduce}                    # binary name if on PATH, or full path
TMALIGN=${TMALIGN:-TMalign}

# ── Query: the example below ships with the repo ───────────────────────────
TARGET=${TARGET:-1iqm}
TARGET_DIR=${TARGET_DIR:-benchmark/examples/$TARGET}
QUERY_CHAIN=${QUERY_CHAIN:-A}
OUTPUT_DIR=${OUTPUT_DIR:-benchmark/results/$TARGET}
# ────────────────────────────────────────────────────────────────────────────

mkdir -p logs "$OUTPUT_DIR"
export KEOPS_CACHE_FOLDER=${KEOPS_CACHE_FOLDER:-$HOME/.cache/keops}

python ./run_benchmark.py \
    --query_pdb          "$TARGET_DIR/$TARGET.pdb" \
    --query_ligand_sdf   "$TARGET_DIR/${TARGET}_lig.sdf" \
    --query_chain        "$QUERY_CHAIN" \
    --homologs_csv       "$TARGET_DIR/homologs.csv" \
    --homologs_dir       "$TARGET_DIR/proteins" \
    --ligands_dir        "$TARGET_DIR/ligands" \
    --patches_dir        "$PATCHES_DIR" \
    --fragmentscope_dir  . \
    --checkpoint         "$CHECKPOINT" \
    --reduce             "$REDUCE" \
    --tmalign_bin        "$TMALIGN" \
    --output_dir         "$OUTPUT_DIR" \
    --pocket_radius      3.0 \
    --patch_radius       3.0 \
    --tm_cutoff          0.5 \
    --distance_threshold 2.0 \
    --ransac_n           3 \
    --max_iter           100000 \
    --max_validation     10000 \
    --icp                point-to-point

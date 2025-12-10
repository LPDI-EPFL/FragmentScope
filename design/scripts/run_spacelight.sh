#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --mem 64gb
#SBATCH --time 08:00:00


INSTALL_DIR=/work/lpdi/users/david/REALspace/spacelight-1.5.0-Linux-x64
export PATH=${INSTALL_DIR}:$PATH
export BIOSOLVE_LICENSE_FILE=@scitas-lic-srv.epfl.ch
INPUT_FILE=$1
OUTPUT_BASE_DIR=$2

spacelight -i ${INPUT_FILE} -s /work/lpdi/users/david/REALspace/REALSpace_70bn_2024-09.space -o ${OUTPUT_BASE_DIR}     
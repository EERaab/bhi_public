#!/usr/bin/env bash
#SBATCH -J bh-dps-imgset
#SBATCH -A <PROJECT>                 # your project account (see `projinfo`)
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 00:20:00
#SBATCH -o slurm_logs/%x-%A_%a.out       # log in code/slurm_logs (create it once: mkdir -p slurm_logs)

# DPS grid search over an image set on Arrhenius: one array task per (training image, grid config), one run:
#   sbatch --array=0-299 dps_imageset_arrhenius.sh medium_unet_attn16_all configs/dps/grid_eht2 configs/image_sets/grid_sgra.txt
#   sbatch --array=0-299 dps_imageset_arrhenius.sh medium_unet_attn16_all configs/dps/grid_eht2 configs/image_sets/grid_m87.txt --setup m87
# Arguments after the third are passed on to dps.py (e.g. --setup m87).
# --array=0-(number of images x number of configs - 1): 10 images x 30 configs = 300 tasks. Task i runs image
# number i / (number of configs) of the set (line order) with config number i % (number of configs) (name order).
# Writes <run>/dps/<config>/truth<image>.pt (already existing files make the task stop with a message).
# Timing: < 1 min per 16 samples, so ~4 min per task for 64 samples.

CODE=<CODE_DIR>   # the folder with dps.py
PYTHON=<PYTHON>        # the mamba environment's python
DATA=<DATA_DIR>       # holds runs/, cache/ and eht/
RUN=$1                                 # the run folder in $DATA/runs, e.g. medium_unet_attn16_all
GRID=$2                                # a folder configs/dps/grid_<name> (make_grid.py)
IMAGES=$3                              # a file configs/image_sets/<name>.txt (select_images.py)
shift 3                                # the rest ("$@") goes to dps.py

cd "$CODE"
CONFIGS=($(ls "$GRID"/*.json | sort))
IMAGE_LIST=($(cat "$IMAGES"))
if [ ${#CONFIGS[@]} -eq 0 ]; then
    echo "no configs in $GRID on this machine: sync the code (configs/) first"; exit 1
fi
N_CONFIGS=${#CONFIGS[@]}
IMAGE=${IMAGE_LIST[$((SLURM_ARRAY_TASK_ID / N_CONFIGS))]}
CONFIG=${CONFIGS[$((SLURM_ARRAY_TASK_ID % N_CONFIGS))]}
echo "task $SLURM_ARRAY_TASK_ID: training image $IMAGE, $CONFIG"
"$PYTHON" dps.py "$DATA/runs/$RUN/latest.pt" "$CONFIG" --train_image "$IMAGE" --cache_dir "$DATA/cache" --eht_dir "$DATA/eht" "$@"

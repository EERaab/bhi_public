#!/usr/bin/env bash
#SBATCH -J bh-dps-grid
#SBATCH -A <PROJECT>                 # your project account (see `projinfo`)
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 00:20:00
#SBATCH -o slurm_logs/%x-%A_%a.out       # log in code/slurm_logs (create it once: mkdir -p slurm_logs)

# DPS grid search on Arrhenius: one array task per config of a grid folder (made by make_grid.py), one run, one dataset:
#   sbatch --array=0-5 dps_grid_arrhenius.sh medium_unet_attn16_all configs/dps/deconv_best --paper_synthetic
# (--array=0-(number of configs - 1); make_grid.py prints the right range.) Task i runs the i-th config in name order.
# Writes <run>/dps/<config>/<m87 | fig8 | truth<i>>.pt. Timing: < 1 min per 16 samples, so ~4 min for 64 samples.

CODE=<CODE_DIR>   # the folder with dps.py
PYTHON=<PYTHON>        # the mamba environment's python
DATA=<DATA_DIR>       # holds runs/, cache/ and eht/
RUN=$1                                 # the run folder in $DATA/runs, e.g. medium_unet_attn16_all
GRID=$2                                # a folder configs/dps/grid_<name>
shift 2

cd "$CODE"
CONFIGS=($(ls "$GRID"/*.json | sort))
if [ ${#CONFIGS[@]} -eq 0 ]; then
    echo "no configs in $GRID on this machine: sync the code (configs/) first"; exit 1
fi
CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}
echo "task $SLURM_ARRAY_TASK_ID of ${#CONFIGS[@]}: $CONFIG"
"$PYTHON" dps.py "$DATA/runs/$RUN/latest.pt" "$CONFIG" --cache_dir "$DATA/cache" --eht_dir "$DATA/eht" "$@"

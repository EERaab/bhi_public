#!/usr/bin/env bash
#SBATCH -J bh-dps
#SBATCH -A <PROJECT>                 # your project account (see `projinfo`)
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 00:10:00
#SBATCH -o slurm_logs/%x-%j.out       # log in code/slurm_logs (create it once: mkdir -p slurm_logs)

# DPS posterior samples from one trained run, one config (configs/dps/*.json), one dataset, on one GPU of Arrhenius:
#   sbatch -t 00:30:00 dps_arrhenius.sh medium_unet_attn16_all configs/dps/grid_eht2/grid_eht2_z0.1_cp1_lca1_fl1_sm1to0.01.json --real
#   sbatch -t 01:00:00 dps_arrhenius.sh medium_unet_attn16_all configs/dps/modes_sgra.json --paper_synthetic
# Writes <run>/dps/<config>/<m87 | fig8 | truth<i>>.pt. Timing: < 1 min for 16 samples; raise -t for a config with larger n.

CODE=<CODE_DIR>   # the folder with dps.py
PYTHON=<PYTHON>        # the mamba environment's python
DATA=<DATA_DIR>       # holds runs/, cache/ and eht/
RUN=$1                                 # the run folder in $DATA/runs, e.g. medium_unet_attn16_all
CONFIG=$2                              # a file in configs/dps/
shift 2

cd "$CODE"
"$PYTHON" dps.py "$DATA/runs/$RUN/latest.pt" "$CONFIG" --cache_dir "$DATA/cache" --eht_dir "$DATA/eht" "$@"

#!/usr/bin/env bash
#SBATCH -J bh-sample
#SBATCH -A <PROJECT>                 # your project account (see `projinfo`)
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 00:30:00
#SBATCH -o slurm_logs/%x-%j.out       # log in code/slurm_logs (create it once: mkdir -p slurm_logs)

# Prior samples from ONE trained run on one GPU of Arrhenius, for one or more sampler configs (configs/prior/*.json):
#   sbatch sample_arrhenius.sh medium_unet_attn16_all configs/prior/plain.json configs/prior/clip.json
# Writes <run>/prior/<config>/samples.pt (existing files are extended or kept, see sample.py).
# Timing: ~2 min per 128 samples; raise -t for several configs at 512 samples.

CODE=<CODE_DIR>   # the folder with sample.py
PYTHON=<PYTHON>        # the mamba environment's python
DATA=<DATA_DIR>       # holds runs/ (checkpoints, logs and samples) and cache/
RUN=$1                                 # the run folder in $DATA/runs, e.g. medium_unet_attn16_all
shift

cd "$CODE"
for CONFIG in "$@"; do
    "$PYTHON" sample.py "$DATA/runs/$RUN/latest.pt" "$CONFIG" --cache_dir "$DATA/cache" || echo "FAILED: $CONFIG"
done

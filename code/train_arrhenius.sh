#!/usr/bin/env bash
#SBATCH -J bh-ddpm
#SBATCH -A <PROJECT>                 # your project account (see `projinfo`)
#SBATCH -p gpu
#SBATCH --gpus=1
#SBATCH -t 06:00:00
#SBATCH -o slurm_logs/%x-%j.out       # log in code/slurm_logs (create it once: mkdir -p slurm_logs)

# Train the DDPM on one GPU of Arrhenius. Options after the script name are passed on to train.py:
#   sbatch train_arrhenius.sh --size small_unet --attn_resolutions 16 --run_name small_unet_attn16
#   sbatch train_arrhenius.sh --size medium_unet --attn_resolutions 16 --run_name medium_unet_attn16_all
# The log goes to slurm_logs/. If the job hits the time limit, submit the same command again:
# training resumes from the last checkpoint.

CODE=<CODE_DIR>   # the folder with train.py
PYTHON=<PYTHON>        # the mamba environment's python
DATA=<DATA_DIR>       # holds cache/ (input) and runs/ (checkpoints and logs)

cd "$CODE"
"$PYTHON" train.py --cache_dir "$DATA/cache" --out_dir "$DATA/runs" "$@"

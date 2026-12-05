#!/bin/bash
# Stage 0: collect CoinRun frames on the cluster.
# Usage: sbatch scripts/launch_collect.sh

#SBATCH -J lucid-collect
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH -t 12:00:00
#SBATCH --open-mode=append
#SBATCH -o logs/collect.log

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"  # sbatch runs a spooled copy, so $0 is not in the repo
mkdir -p logs datasets/coinrun/train datasets/coinrun/heldout

python -m data.collect total_steps=10000000 num_envs=64
# held-out labeled set: Stage 5 reward head and real_game_eval read it
python -m data.collect total_steps=500000 num_envs=64 seed=1 out_dir=datasets/coinrun/heldout

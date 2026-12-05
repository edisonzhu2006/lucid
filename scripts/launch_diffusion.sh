#!/bin/bash
# Stage 6 ablation: train diffusion dynamics on pixels.
# Usage: sbatch scripts/launch_diffusion.sh

#SBATCH -J lucid-diff
#SBATCH -p gpu
#SBATCH -N 2
#SBATCH -n 2
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-gpu=8
#SBATCH -t 6:00:00
#SBATCH --open-mode=append
#SBATCH -o logs/diffusion.log

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"  # sbatch runs a spooled copy, so $0 is not in the repo
mkdir -p logs

# one srun task per node; torchrun rendezvous joins both nodes into one DDP group
head=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
srun torchrun --nnodes="$SLURM_NNODES" --nproc-per-node=8 \
  --rdzv-id="$SLURM_JOB_ID" --rdzv-backend=c10d --rdzv-endpoint="$head:29500" \
  -m train.train_dynamics_diffusion \
  batch_size=64 num_workers=8 steps=300000 wandb.mode=online

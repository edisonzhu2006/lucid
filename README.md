# lucid

![Python](https://img.shields.io/badge/python-3-blue)
![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C)
![Hydra](https://img.shields.io/badge/config-Hydra-89b8cd)
![Slurm](https://img.shields.io/badge/cluster-Slurm-lightgrey)

A world model learned from unlabeled CoinRun video, playable with a keyboard,
and an agent trained only inside it. The world model never sees the game's
actions: it discovers a small set of discrete latent actions on its own, and
those codes are what a player (or the agent) presses. The agent is then run in
the real game to measure how well a policy learned purely in imagination
transfers.

```
  CoinRun frames (no actions)
          |
          v
  FSQ tokenizer ----------> discrete frame tokens
          |
  latent action model ----> K discrete action codes (unsupervised)
          |
  dynamics model ---------> next-frame tokens given past tokens + code
   (MaskGIT transformer;      |                      |
    diffusion as ablation)    v                      v
                     interactive play       actor-critic trained in
                     (keys -> codes)        imagination (reward head)
                                                     |
                                                     v
                                     real CoinRun eval (codes -> real
                                     controls via held-out labeled pairs)
```

## Features

- **Tokenizer.** An FSQ autoencoder turns each frame into discrete tokens.
- **Latent actions without labels.** Given two consecutive frames, a small
  encoder picks one of a few discrete codes that explains what changed. A
  controllability probe checks that each code has one consistent effect.
- **Dynamics.** A transformer over tokens, conditioned on past frames and the
  latent action, decoded MaskGIT-style so rollouts run at interactive speed.
- **Play it.** Map keys to latent codes and drive the model live, or run it
  headless and save a GIF.
- **Agent in imagination.** A reward head plus an actor-critic with
  DreamerV3-style symlog and two-hot heads, trained only on rollouts from the
  learned model.
- **Real-game evaluation.** Latent codes are mapped to real CoinRun controls
  from held-out labeled frame pairs, then the agent plays the real game.
- **Ablation.** DIAMOND-style diffusion dynamics in pixel space, compared on
  FVD and long-horizon rollout drift.
- **Runs anywhere.** Single CPU, an Apple-silicon GPU (MPS), or multi-node
  CUDA with `torchrun` under Slurm.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests/ -q           # 30 CPU-fast unit and integration tests
```

Each stage is a Hydra entry point that reads its config from `configs/`, so it
also runs locally, e.g. `python -m train.train_tokenizer`.

### procgen on an Apple-silicon Mac

Data collection and the real-game eval need `procgen`, which only ships x86_64
wheels for Python <= 3.10. On an Apple-silicon Mac, run those two steps from an
x86_64 Python under Rosetta:

```bash
uv venv -p cpython-3.10-macos-x86_64 procgenenv && uv pip install -p procgenenv/bin/python procgen hydra-core omegaconf
```

Training runs in the normal arm64 env and uses the Mac GPU.

## Usage

### Train on a cluster

Every stage has a Slurm script under `scripts/`:

```bash
mkdir -p logs                                 # Slurm opens #SBATCH -o before the script runs
sbatch scripts/launch_collect.sh              # Stage 0: data, 1 GPU, 12 h limit (needs procgen)
sbatch scripts/launch_tokenizer.sh            # Stage 1: 8 GPUs, 4 h limit
sbatch scripts/launch_latent_action.sh        # Stage 2: 8 GPUs, 2 h limit
sbatch scripts/launch_dynamics.sh             # Stage 3: 16 GPUs (2 nodes), 6 h limit
sbatch scripts/launch_agent.sh                # Stage 5: 1 GPU, 4 h limit
sbatch scripts/launch_diffusion.sh            # Stage 6: 16 GPUs (2 nodes), 6 h limit
```

Edit the `#SBATCH` lines to match your cluster's partitions, GPU counts and
wall times. Logs go to `logs/`. Checkpoints land in `results/<stage>/`.
`launch_collect.sh` also collects the held-out labeled set in
`datasets/coinrun/heldout` used by the real-game eval.

### Play the world model

After Stage 3, play it interactively or headless:

```bash
# Interactive (macOS with pygame, or a cluster with X11 forwarding):
python -m interactive.play \
  --tokenizer results/tokenizer/tokenizer.pt \
  --dynamics results/dynamics/dynamics.pt \
  --data-dir datasets/coinrun/train \
  --key-map "left=3,right=1,up=5"
# Press 1..K to inject latent codes; ESC quits; --record play.gif saves a GIF.

# Headless (record a GIF of the model rolling out):
python -m interactive.play \
  --tokenizer results/tokenizer/tokenizer.pt \
  --dynamics results/dynamics/dynamics.pt \
  --data-dir datasets/coinrun/train \
  --headless --steps 64 --record dream.gif
```

The Stage 2 sweep figure (`results/latent_action/sweep_*.png`, one column per
code) shows which code does what; set `--key-map` to match your codes.
Headless runs also take `--actions "1,1,5,3"` for a fixed code sequence.

### Evaluate in real CoinRun

```bash
# Build the code-to-action mapping from held-out labeled pairs
# (the mapping's purity caps how well any agent can do):
python -m eval.real_game_eval \
  --lam results/latent_action/latent_action.pt \
  --data-dir datasets/coinrun/heldout

# Run the imagination-trained agent in real CoinRun:
python -m eval.real_game_eval \
  --lam results/latent_action/latent_action.pt \
  --tokenizer results/tokenizer/tokenizer.pt \
  --agent results/agent/agent.pt \
  --data-dir datasets/coinrun/heldout \
  --episodes 100
```

Results are written to `results/real_game_eval.json` (`--out` changes it),
with a random policy as the floor.

### Ablation: diffusion vs transformer dynamics

```bash
sbatch scripts/launch_diffusion.sh

# Rollout drift over 32 frames for the transformer dynamics:
python -m eval.rollout_drift \
  --tokenizer results/tokenizer/tokenizer.pt \
  --lam results/latent_action/latent_action.pt \
  --dynamics results/dynamics/dynamics.pt \
  --data-dir datasets/coinrun/train \
  --horizon 32 --out-dir results/drift_transformer
```

`eval.rollout_drift` loads only the token (MaskGIT) dynamics; it cannot read
`results/dynamics_diffusion/dynamics_diffusion.pt` yet.

## Layout

| dir | what |
|---|---|
| [`data/`](data/) | rollout collection in procgen, streaming datamodule |
| [`models/`](models/) | FSQ tokenizer, latent action model, transformer and diffusion dynamics, reward/value/policy heads |
| [`train/`](train/) | one training entry point per stage |
| [`behavior/`](behavior/) | actor-critic trained in imagination |
| [`interactive/`](interactive/) | keyboard and headless play loop |
| [`eval/`](eval/) | real-game eval, FVD, rollout drift, controllability probe |
| [`configs/`](configs/) | one Hydra config per stage |
| [`scripts/`](scripts/) | Slurm launch scripts |
| [`tests/`](tests/) | CPU-fast unit and integration tests |

## Status

All stages (collection, tokenizer, latent actions, dynamics, play loop,
imagination agent, real-game eval, diffusion ablation) are implemented and
covered by tests. Full-scale training runs and their numbers are not in the
repo yet. Planned next: rerun the same pipeline unchanged on a Stable-Retro
game.

## References

Ha & Schmidhuber (2018) *World Models* · Hafner et al. (2023) *DreamerV3* ·
Bruce et al. (2024) *Genie* · Alonso et al. (2024) *DIAMOND* · Mentzer et al.
(2023) *FSQ* · Chang et al. (2022) *MaskGIT* · Micheli et al. (2023) *IRIS*

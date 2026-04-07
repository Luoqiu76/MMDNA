# Environment Snapshot

This directory captures the environment used for the current `Seq2Exp` work.

## Repository

- Repo root: `/data1/ytshi/AIRS`
- Repo branch: `ytshi/seq2exp-dev`
- Repo commit: `706e6ad24b371b56de5b0e9e113a53e537185f3d`

## Runtime

- Conda version: `22.9.0`
- Primary experiment environment: `GeneExp`
- Python in `GeneExp`: `3.9.25`
- PyTorch in `GeneExp`: `2.1.1`
- CUDA runtime reported by PyTorch: `11.8`
- NVIDIA driver / system CUDA: `535.230.02 / 12.2`

## Files

- `GeneExp.conda.explicit.txt`
  - Exact conda package lockfile for Linux-64.
- `GeneExp.environment.full.yml`
  - Full `conda env export` snapshot.
- `GeneExp.environment.history.yml`
  - Minimal `conda env export --from-history` snapshot.
- `GeneExp.pip.freeze.txt`
  - Exact `pip freeze` snapshot inside `GeneExp`.
- `recreate_GeneExp_env.sh`
  - One-shot recreate script for a new server.

## Recommended Rebuild Path

Use the exact lockfile unless the new server has resolver/platform incompatibilities:

```bash
bash OpenBio/Seq2Exp/repro_env/recreate_GeneExp_env.sh
```

If exact recreation fails because of platform differences, fall back to:

1. `conda env create -n GeneExp -f OpenBio/Seq2Exp/repro_env/GeneExp.environment.full.yml`
2. `conda run -n GeneExp python -m pip install -r OpenBio/Seq2Exp/repro_env/GeneExp.pip.freeze.txt`

## Notes

- The lockfiles were generated on Linux.
- GPU runtime was verified in the `GeneExp` env.
- The repository itself may still require external datasets and model checkpoints that are not bundled in this folder.

#!/bin/bash
set -euo pipefail

srun \
  --account=project_465002706 \
  --partition=small \
  --nodes=1 \
  --ntasks=1 \
  --cpus-per-task=1 \
  --mem=8G \
  --time=00:20:00 \
  singularity exec \
    --bind /scratch:/scratch \
    "$SIF" \
    bash -lc '
      cd /scratch/project_465002706/abdelram/code/emote
      python join_datasets.py
    '

#!/bin/sh
# keep run A alive: resume from the last checkpoint if the process dies
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until python v2train.py --run a --steps 100000 --save 500 >> runa.log 2>&1; do
  echo "restart $(date)" >> runa.log
  sleep 20
done

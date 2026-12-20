#!/bin/bash
for c in 60 100; do
  for i in 0 1 2; do
    python v2predict.py runs/a/ema${c}000.pt fx_a$c --ids cv_s$i.txt --threshold 0.4 --dump 0.15 > fx_a${c}_$i.log 2>&1 &
  done
  wait
  echo "fx $c done $(date)" >> fxd.log
done

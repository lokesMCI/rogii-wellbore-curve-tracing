#!/bin/bash
for c in 100; do
  for i in 0 1 2; do
    python v2predict.py runs/a/ema${c}000.pt tx_a$c --test --ids test_s$i.txt --threshold 0.4 --dump 0.15 > tx_a${c}_$i.log 2>&1 &
  done
  wait
  echo "tx $c done $(date)" >> txd.log
done

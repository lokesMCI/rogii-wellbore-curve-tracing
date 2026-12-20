#!/bin/bash
# candidate dumps for CAL+VAL from two checkpoints, then the final checkpoint on test
for c in 60 100; do
  for i in 0 1 2; do python v2predict.py runs/a/ema${c}000.pt cv_a$c --ids cv_s$i.txt --threshold 0.4 --dump 0.15 > cv_a${c}_$i.log 2>&1 & done
  wait
  echo "cv $c done $(date)" >> dumps.log
done
for i in 0 1 2; do python v2predict.py runs/a/ema100000.pt test_a100 --ids test_s$i.txt --threshold 0.45 --dump 0.15 > test_a100_$i.log 2>&1 & done
wait
echo "test 100 done $(date)" >> dumps.log

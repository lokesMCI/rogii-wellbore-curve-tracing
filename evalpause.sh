#!/bin/bash
# The T4 cannot hold training and inference together: stop run A right after a checkpoint save, evaluate, resume.
# usage: evalpause.sh <weights> <outdir> <ids> [extra v2predict args]
weights=$1; out=$2; ids=$3; shift 3
wrapper=$(pgrep -f "[r]una.sh")
before=$(stat -c %Y runs/a/state.pt)
while [ "$(stat -c %Y runs/a/state.pt)" = "$before" ]; do sleep 5; done
sleep 5
kill -STOP $wrapper
pkill -f "[v]2train.py --run a"
sleep 8
python v2predict.py "$weights" "$out" --ids "$ids" "$@" > "$out.log" 2>&1
kill -CONT $wrapper
python evaluate.py --pred "$out" --ids "$ids"

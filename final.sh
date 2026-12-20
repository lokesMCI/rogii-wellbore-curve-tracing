#!/bin/bash
while pgrep -f "[r]una.sh" >/dev/null; do sleep 20; done
ls runs/a | tail -3
python v2predict.py runs/a/ema100000.pt val_a100 --ids valfast.txt --dump 0.15 > val_a100.log 2>&1
python v2select.py sweep val_a100 --ids valfast.txt > sweep100.txt 2>&1
echo FINALDONE

#!/bin/sh
# usage: sweep.sh name RANK MERGE score overlap
IDS=dev30.txt RANK=$2 MERGE=$3 python instpredict.py ${WEIGHTS:-instb_a.pt} sw_$1 --score $4 --overlap $5 > sw_$1.log 2>&1
echo $1 $(python bymode.py sw_$1 | tail -4 | awk '{printf "%s ", $0}')

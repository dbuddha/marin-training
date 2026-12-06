#!/bin/bash
# usage: tools/shots.sh OUTDIR step [step...]   renders steps one at a time
out=$1; shift
for st in "$@"; do python3 "$(dirname "$0")/export_steps.py" --scale ${SCALE:-1} --out "$out" --only "$st" >/dev/null 2>&1; done
ls "$out" | wc -l

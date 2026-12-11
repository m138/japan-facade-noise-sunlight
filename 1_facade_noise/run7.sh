#!/bin/bash
# Façade noise for the five cities other than Tokyo and Osaka (four parallel workers per city). Paths are relative to the root of this repository.
cd "$(dirname "$0")/.."
mkdir -p work
for c in nagoya fukuoka sapporo sendai hiroshima; do
  python3 1_facade_noise/tiles7.py $c prep
  for p in 0 1 2 3; do python3 1_facade_noise/tiles7.py $c $p 4 > work/run_${c}_$p.log 2>&1 & done; wait
  echo "$c done $(date +%H:%M) tiles $(ls work/$c/tiles | wc -l) failed $(grep -c FAILED work/run_${c}_*.log | awk -F: '{s+=$2} END{print s}')"
done
echo ALLDONE

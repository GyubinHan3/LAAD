#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_CACHE=/scratch2/MIR_LAB/cache/huggingface/hub/

for i in {0..7}; do
  s=$(( i*2   ))          # start index
  e=$(( i*2+1 ))          # end   index
  python ../batch_inference_to_csv.py \
         -s "$s" -e "$e" --device "cuda:$i" &
done

wait           # block until all 8 finish
echo "All jobs done!"


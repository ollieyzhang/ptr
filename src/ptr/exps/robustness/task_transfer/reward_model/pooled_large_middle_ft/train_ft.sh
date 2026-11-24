#!/bin/bash
# F/T-only per-hole classifier on the pooled middle + large all-conditions sets (65 episodes), no relative pose.
# Same recipe/seed as the other F/T models; --task is omitted (it only matters for the relative pose, which is off).
PY=/home/yanzhang/anaconda3/envs/car_assembly/bin/python
C=data/pooled_large_middle_ft/episodes/training
O=data/pooled_large_middle_ft/runs
mkdir -p $O/logs
echo "[$(date +%T)] START ft_hole"
$PY src/ptr/rewards/place/insertion_gru.py --data_dir $C/dataset --output_dir $O/ft_hole --train-final --per-hole --device cuda > $O/logs/ft_hole.log 2>&1
echo "END ft_hole exit=$?"

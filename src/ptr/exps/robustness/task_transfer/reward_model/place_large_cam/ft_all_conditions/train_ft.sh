#!/bin/bash
# F/T-only per-hole classifier on large base (training3) + compliant-gain + grasping-pose demos (34 episodes), no relative pose.
# Same recipe/seed as the earlier large F/T models (insertion_gru.py --train-final --per-hole). Run from the repo root.
PY=/home/yanzhang/anaconda3/envs/car_assembly/bin/python
C=data/place_large_cam/episodes/training_all_conditions
O=data/place_large_cam/runs_ft_all_conditions
mkdir -p $O/logs
echo "[$(date +%T)] START ft_hole"
$PY src/ptr/rewards/place/insertion_gru.py --data_dir $C/dataset --output_dir $O/ft_hole --train-final --task place_large_cam --per-hole --device cuda > $O/logs/ft_hole.log 2>&1
echo "END ft_hole exit=$?"

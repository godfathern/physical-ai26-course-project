#!/bin/bash
# 12/22 rescue round (review round 22). Runs ON ARTEMIS. Short fine-tune of a finished v5 model on a subset of toy_mw_v5
# in which the official layout is ~45% of the demos (in all of v5 it is ~9%). Weights AND normalization come from the
# given checkpoint; the optimizer starts fresh. Usage: _ft_official_1222.sh <name> <src checkpoint dir> <gpu> <lr> <steps> <save_freq> <seed>
set -eu
R=/mnt/train-data-5-hdd/ethan/poseidon_mirror/workspace/physical-ai26-course-project; cd $R
N=$1; SRC=$2; G=$3; LR=$4; ST=$5; SV=$6; S=$7
EP=$(cat logs/ft_official_episodes_1222.json)   # fixed list, chosen by start layout only (never by evaluation results)
TFS='{"brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.8, 1.2]}}, "contrast": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast": [0.8, 1.2]}}}'
[ -e outputs/train/$N ] && { echo "outputs/train/$N exists, not starting"; exit 1; }
systemctl --user reset-failed "$N" 2>/dev/null || true
systemd-run --user --unit="$N" --working-directory=$R -p MemoryMax=16G -p Nice=5 \
  --setenv=CUDA_VISIBLE_DEVICES=$G --setenv=HF_USER=ethan_local --setenv=HOME=$HOME --setenv=NUMPY_MADVISE_HUGEPAGE=0 \
  --setenv=TMPDIR=/mnt/train-data-5-hdd/ethan/tt --setenv=HF_DATASETS_CACHE=/mnt/train-data-7-hdd/ethan/hfds \
  --quiet /bin/bash -lc "exec > $R/logs/$N.log 2>&1; .venv/bin/lerobot-train --dataset.repo_id=ethan_local/toy_mw_v5 --dataset.root=/mnt/train-data-7-hdd/ethan/ds/toy_mw_v5 \
    '--dataset.episodes=$EP' --policy.path=$SRC \
    --policy.device=cuda --policy.push_to_hub=false --output_dir=outputs/train/$N --job_name=$N \
    --batch_size=32 --policy.optimizer_lr=$LR --policy.optimizer_lr_backbone=$LR \
    --save_freq=$SV --log_freq=100 --num_workers=8 --wandb.enable=false \
    --policy.chunk_size=50 --policy.n_action_steps=50 --seed=$S --steps=$ST \
    --dataset.image_transforms.enable=true --dataset.image_transforms.max_num_transforms=2 '--dataset.image_transforms.tfs=$TFS'"
echo "$(date '+%m/%d %H:%M') started $N on GPU $G"

#!/bin/bash
# Launch a long job as a detached systemd --user service, so it survives the
# Claude Code session that started it. Logs go to logs/<unit>.log.
#
#   tools/run_bg.sh <unit> <mem-max> <command...>
#
# Check on it with:  systemctl --user status <unit>   /  tail logs/<unit>.log
# Stop it with:      systemctl --user stop <unit>
set -euo pipefail
UNIT="$1"; MEM="$2"; shift 2
REPO="/train-data2/ethan/workspace/physical-ai26-course-project"
LOG="$REPO/logs/$UNIT.log"
mkdir -p "$REPO/logs"
systemctl --user reset-failed "$UNIT" 2>/dev/null || true
systemd-run --user --unit="$UNIT" --working-directory="$REPO" \
  -p MemoryMax="$MEM" -p CPUQuota=600% -p Nice=5 \
  --setenv=HF_USER=ethan_local --setenv=CUDA_VISIBLE_DEVICES=0 \
  --setenv=HOME="$HOME" --quiet \
  /bin/bash -lc "exec > '$LOG' 2>&1; $*"
echo "started $UNIT -> $LOG"

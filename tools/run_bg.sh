#!/bin/bash
# Launch a long job as a detached systemd --user service, so it survives the
# Claude Code session that started it. Logs go to logs/<unit>.log.
#
#   tools/run_bg.sh <unit> <mem-max> <command...>
#
# Check on it with:  systemctl --user status <unit>   /  tail logs/<unit>.log
# Stop it with:      systemctl --user stop <unit>
#
# Machine-specific (G10 ran everything on the lab machine "Poseidon"):
#   * REPO below is our checkout path; change it on another machine.
#   * CUDA_VISIBLE_DEVICES=0 pins the job to GPU 0, the GPU set aside for this course
#     project there. Edit it if your free GPU is a different one.
#   * CPUQuota=600% has NO effect on Poseidon: its user systemd has no cpu controller.
#     To cap CPU there, prefix the command with `taskset -c <cores>` instead.
#   * MemoryMax is enforced; a job that exceeds it is killed (logged in the journal).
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

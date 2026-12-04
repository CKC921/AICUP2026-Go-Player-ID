#!/bin/bash
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_LOCAL=1 TRUNK_PROCS=4
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/rl_extract.log; }
for m in holdout_rest ranktest_moves; do
  [ -f logs/done_rl_loc_$m ] && continue
  log "START $m"; if $PY -u kg_trunk.py $m >> logs/pipe_rl_loc_$m.log 2>&1; then touch logs/done_rl_loc_$m; log "DONE $m"; else log "FAIL $m"; fi
done
log "RL_EXTRACT_DONE"

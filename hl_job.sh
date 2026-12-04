#!/bin/bash
# 11/22 GPU：HL64 多 seed（HLs1、HLs2）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_MAXSETS=4 TRUNK_LOCAL=1
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/hl_job.log; }
for s in 1 2; do
  if [ ! -f logs/done_hl_HLs$s ]; then
    log "START HLs$s"
    if $PY -u trunk_head.py attn --device cuda --memmap --cap 64 --moves 64 --d 256 --tag HLs$s --seed $s >> logs/pipe_hl_HLs$s.log 2>&1; then touch logs/done_hl_HLs$s; log "DONE HLs$s"; else log "FAIL HLs$s"; fi
    rm -f logs/trunk_moves_cache_HLs$s.npy
  fi
done
log "HL_JOB_DONE"

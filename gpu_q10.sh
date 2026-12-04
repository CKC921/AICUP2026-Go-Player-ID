#!/bin/bash
# 11/23 08:25 GPU 佇列 10（修正版）：等 C11 抽取結束（done_q9_prv_trainpl5 或 gpu_q9 結束）→ C12 HL96s1/s2（四批、每盤 96 手）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q10.log; }
step() { local n=$1; shift; [ -f logs/done_q10_$n ] && return 0; log "START $n"
  if "$@" >> logs/pipe_q10_$n.log 2>&1; then touch logs/done_q10_$n; log "DONE $n"; return 0; else log "FAIL $n"; return 1; fi; }
L="flock logs/ram.lock"
Q9=$(cat logs/gpu_q9.pid); while [ ! -f logs/done_q9_prv_trainpl5 ] && kill -0 $Q9 2>/dev/null; do sleep 60; done
for s in 1 2; do
  step HL96s$s $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py attn --device cuda --memmap --cap 96 --moves 96 --d 256 --tag HL96s$s --seed $s
  rm -f logs/trunk_moves_cache_HL96s$s*.npy logs/fast_disk_HL96s$s.npy
done
log "Q10_DONE"

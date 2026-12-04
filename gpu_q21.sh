#!/bin/bash
# 11/24 11:00 C26：6k 等級設定抽取（混合 holdout、test2、第 1–2 批；和訓練同時跑）→ HLK2 seed 0/1
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q21.log; }
for g in holdout_mixed test2pools trainpl trainpl2; do
  for t in 1 2 3; do
    log "START k6_$g（第 $t 次）"
    env TRUNK_PROFILE=6k TRUNK_PROCS=4 $PY -u kg_trunk_prof.py $g >> logs/pipe_q21_k6_$g.log 2>&1 && { log "DONE k6_$g"; break; }
    log "FAIL k6_$g"; sleep 120
  done
done
[ -f logs/done_trunk_trainpl2_p6k ] || { log "抽取沒完成 → 停"; log "Q21_DONE"; exit 1; }
for s in 0 1; do
  log "START HLK2s$s"
  flock logs/ram.lock env FAST_RAM_GB=3 TRUNK_LOCAL=1 TRUNK_PSUF=_p6k TRUNK_MAXSETS=2 $PY -u trunk_head_fast.py attn --device cuda --memmap --cap 64 --moves 64 --d 256 --seed $s --tag HLK2s$s >> logs/pipe_q21_HLK2s$s.log 2>&1 && log "DONE HLK2s$s" || log "FAIL HLK2s$s"
  rm -f logs/trunk_moves_cache_HLK2s$s*.npy logs/fast_disk_HLK2s$s.npy
done
log "Q21_DONE"

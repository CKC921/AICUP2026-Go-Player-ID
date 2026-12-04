#!/bin/bash
# 11/23 16:25 GPU 佇列 12（競賽二 B15）：訓練第 1–7 批的對手方抽取（失敗重試、可續跑）；第 3 批完成寫 logs/b15_lookA_ready
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q12.log; }
for n in 1 2 3 4 5 6 7; do
  for t in 1 2 3; do
    [ -f logs/done_trainopp$n ] && break
    log "START trainopp$n（第 $t 次）"
    env TRUNK_PROCS=5 $PY -u kg_trunk_both.py trainopp $n >> logs/pipe_q12_trainopp$n.log 2>&1 && { log "DONE trainopp$n"; break; }
    log "FAIL trainopp$n（第 $t 次），等 2 分鐘"; sleep 120
  done
  [ -f logs/done_trainopp$n ] || { log "trainopp$n 失敗 3 次 → 停"; break; }
  [ $n = 3 ] && touch logs/b15_lookA_ready
  df_c=$(df -BG /mnt/c | awk 'NR==2{gsub("G","",$4); print $4}'); [ "$df_c" -lt 40 ] && { log "C 槽剩 ${df_c}G → 停"; break; }
done
log "Q12_DONE"

#!/bin/bash
# 競賽二：對手是不是訓練玩家（Kai 11/19）：等 kata1（k_job）結束 → 補抽 holdout / 測試題「對手那一方」主幹特徵（約 1.6 萬盤，約 40 分）→ rank_oppoverlap.py
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_PROCS=6
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/o_job.log; }
KJ=$(cat logs/k_job.pid)
while kill -0 $KJ 2>/dev/null; do sleep 60; done
for m in holdout_opp_moves ranktest_opp_moves; do
  log "START $m"; $PY kg_trunk.py $m >> logs/pipe_ojob_$m.log 2>&1 && log "DONE $m" || { log "FAIL $m"; exit 1; }
done
log "START oppoverlap"; nice -n 19 $PY rank_oppoverlap.py > logs/pipe_rank_oppoverlap.log 2>&1 && log "DONE oppoverlap" || log "FAIL oppoverlap"
log "O_JOB_DONE"

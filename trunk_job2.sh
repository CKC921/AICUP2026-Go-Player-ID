#!/bin/bash
# 主幹特徵第二輪（GPU，和 D 共用）：(a) test2 兩池 → (b) 訓練玩家每人 6 盤 → (c) holdout 每手向量
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_PROCS=6
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/trunk_job2.log; }
step() {   # step 名稱 模式；完成標記 logs/done_trunk2_<名稱>；失敗重試一次
  [ -f logs/done_trunk2_$1 ] && { log "SKIP $1"; return 0; }
  for t in 1 2; do
    log "START $1（第 $t 次）"
    if $PY kg_trunk.py $2 >> logs/pipe_trunk2_$1.log 2>&1; then touch logs/done_trunk2_$1; log "DONE $1"; return 0; fi
    log "FAIL $1（第 $t 次）"
  done
  log "GIVEUP $1"; return 1
}
step test2pools test2pools
step trainpl trainpl
step holdout_moves holdout_moves
log "TRUNK_JOB2_DONE"

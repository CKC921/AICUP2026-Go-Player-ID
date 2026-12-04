#!/bin/bash
# 黑白混合 holdout（GPU）：等 trunk_job2（977607）結束 → 主幹特徵 → [logs/kg_mixed_go 才跑] KataGo 新棋局 → 補完 D（備用）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_PROCS=6
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/trunk_job3.log; }
while kill -0 977607 2>/dev/null; do sleep 30; done
step() {   # step 名稱 指令…；完成標記 logs/done_job3_<名稱>；失敗重試一次
  local n=$1; shift
  [ -f logs/done_job3_$n ] && { log "SKIP $n"; return 0; }
  for t in 1 2; do
    log "START $n（第 $t 次）"
    if "$@" >> logs/pipe_job3_$n.log 2>&1; then touch logs/done_job3_$n; log "DONE $n"; return 0; fi
    log "FAIL $n（第 $t 次）"
  done
  log "GIVEUP $n"; return 1
}
step trunk_mixed $PY kg_trunk.py holdout_mixed
if [ -f logs/kg_mixed_go ]; then step kg_mixed $PY -u kg_rank.py holdout_mixed; else log "SKIP kg_mixed（沒有 logs/kg_mixed_go）"; fi
step d_resume $PY -u kg_rank.py test2pools
log "TRUNK_JOB3_DONE"

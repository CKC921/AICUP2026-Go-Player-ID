#!/bin/bash
# GPU 接力（第二段，11/16 14:40 起）：等第一段（PID）結束 → KataGo 訓練玩家 8,000 盤 → ArcFace A1
# 用 PID（kill -0）和完成標記檔判斷，不用 pgrep -f。
cd ~/aicup2026/AICup-2026-Tutorial && source .venv/bin/activate
log() { echo "[$(date +%H:%M)] $*"; }
step() {
  local name=$1; shift
  if [ -f logs/done_$name ]; then log "SKIP $name（已完成）"; return; fi
  log "START $name"
  if "$@" > logs/pipe_$name.log 2>&1; then touch logs/done_$name; log "DONE $name"
  else log "FAILED $name（見 logs/pipe_$name.log）"; exit 1; fi
}
WAIT_PID=$1
log "等待第一段接力（PID $WAIT_PID）結束"
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 15; done
log "第一段已結束：$(tail -1 logs/pipeline.log)"
[ -f logs/done_kg_ranktest ] || { log "FAILED 第一段沒有完成 kg_ranktest，停止"; exit 1; }
step kg_train8k python -u kg_rank.py train8k
step emb_A1 python -u emb_train.py --tag A1 --device cuda --epochs 30
log "PIPELINE2_ALL_DONE"

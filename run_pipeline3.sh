#!/bin/bash
# GPU 接力（第三段，11/16 15:15 起；第一、二段因 OOM 中止）：
# KataGo 競賽二測試題（從已存的 4,500 盤續跑）→ KataGo 訓練玩家 8,000 盤 → ArcFace A1
cd ~/aicup2026/AICup-2026-Tutorial && source .venv/bin/activate
log() { echo "[$(date +%H:%M)] $*"; }
step() {
  local name=$1; shift
  if [ -f logs/done_$name ]; then log "SKIP $name（已完成）"; return; fi
  log "START $name"
  if "$@" > logs/pipe_$name.log 2>&1; then touch logs/done_$name; log "DONE $name"
  else log "FAILED $name（見 logs/pipe_$name.log）"; exit 1; fi
}
step kg_ranktest python -u kg_rank.py ranktest
step kg_train8k python -u kg_rank.py train8k
step emb_A1 python -u emb_train.py --tag A1 --device cuda --epochs 30
log "PIPELINE3_ALL_DONE"

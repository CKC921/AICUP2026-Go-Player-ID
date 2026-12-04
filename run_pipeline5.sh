#!/bin/bash
# GPU 接力（第五段，11/16 18:00 起，取代第四段）：等第三段（PID）跑完 8,000 盤
# → holdout 對手落子 1,000 盤 → holdout 補 2,000 盤（湊 20 盤題）→ ArcFace A1
# 第三段的 emb_A1 已用標記 logs/done_emb_A1 讓它跳過，這裡先刪標記再跑。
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
log "等待第三段（PID $WAIT_PID）結束"
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 15; done
log "第三段已結束：$(tail -1 logs/pipeline3.log)"
[ -f logs/done_kg_train8k ] || { log "FAILED 第三段沒有完成 kg_train8k，停止"; exit 1; }
rm -f logs/done_emb_A1
step kg_holdout_opp python -u kg_rank.py holdout_opp
step kg_holdout_ext python -u kg_rank.py holdout_ext
step emb_A1 python -u emb_train.py --tag A1 --device cuda --epochs 30
log "PIPELINE5_ALL_DONE"

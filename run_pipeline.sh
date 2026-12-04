#!/bin/bash
# GPU 接力：一件做完才開始下一件。用 PID（kill -0）和完成標記檔判斷，不用 pgrep -f。
cd ~/aicup2026/AICup-2026-Tutorial && source .venv/bin/activate
log() { echo "[$(date +%H:%M)] $*"; }
step() {  # step 名稱 指令...；成功寫 logs/done_名稱，失敗就停
  local name=$1; shift
  if [ -f logs/done_$name ]; then log "SKIP $name（已完成）"; return; fi
  log "START $name"
  if "$@" > logs/pipe_$name.log 2>&1; then touch logs/done_$name; log "DONE $name"
  else log "FAILED $name（見 logs/pipe_$name.log）"; exit 1; fi
}
WAIT_PID=${1:-}
if [ -n "$WAIT_PID" ]; then
  log "等待 PID $WAIT_PID 結束"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 15; done
  log "PID $WAIT_PID 已結束"
fi
step kg_holdout python -u kg_rank.py holdout
step kg_ranktest python -u kg_rank.py ranktest
# 全資料 CNN 的參數在開跑時才讀（E5 結果出來後決定要不要執色）
FLAGS=$(cat logs/full_cnn_flags.txt)
log "全資料 CNN 參數：$FLAGS"
step cnn_full python -u rank_v2.py --tag F1_full --full --epochs 8 --sched cosine --ls 0.2 --hd --decision es_t4 $FLAGS
log "PIPELINE_ALL_DONE"

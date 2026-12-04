#!/bin/bash
# 等 m_job（M1 訓練 + emb_after）全部結束 → 混合 holdout KataGo 特徵（GPU，10 程序約 7 GB RAM，所以不和 M1 同時跑）
# → d_check_mixed（CPU）→ KataGo − CNN ≥ +0.005 才補完 D（GPU）→ d_final_mixed（CPU，不上傳）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/n_job.log; }
step() {
  local n=$1; shift
  [ -f logs/done_njob_$n ] && { log "SKIP $n"; return 0; }
  for t in 1 2; do
    log "START $n（第 $t 次）"
    if "$@" >> logs/pipe_njob_$n.log 2>&1; then touch logs/done_njob_$n; log "DONE $n"; return 0; fi
    log "FAIL $n（第 $t 次）"
  done
  log "GIVEUP $n"; return 1
}
MJ=$(cat logs/m_job.pid)
while kill -0 $MJ 2>/dev/null; do sleep 30; done
step kg_mixed $PY -u kg_rank.py holdout_mixed || { log "NOTIFY KataGo 混合特徵失敗"; exit 1; }
step d_check_mixed nice -n 19 $PY -u d_check_mixed.py || { log "NOTIFY d_check_mixed 失敗"; exit 1; }
if [ -f logs/d_go_mixed ]; then
  log "D 重新驗證通過（$(cat logs/d_go_mixed)）→ 補完 D"
  step d_resume $PY -u kg_rank.py test2pools && step d_final_mixed nice -n 19 $PY -u d_final_mixed.py
else
  log "NOTIFY D 重新驗證沒過 +0.005 → 不補完 D，等 Kai 決定 GPU 用途"
fi
log "N_JOB_DONE"

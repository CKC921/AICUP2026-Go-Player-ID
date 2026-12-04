#!/bin/bash
# 等 trunk_job3（1015662）結束 → d_check_mixed（CPU）→ ≥ +0.005：補完 D（GPU）→ d_final_mixed（CPU，不上傳）
#                                                     < +0.005：記 NOTIFY，GPU 先跑備用 ArcFace A16（Kai 決定後可用 PID 停）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/d_job.log; }
step() {
  local n=$1; shift
  [ -f logs/done_djob_$n ] && { log "SKIP $n"; return 0; }
  for t in 1 2; do
    log "START $n（第 $t 次）"
    if "$@" >> logs/pipe_djob_$n.log 2>&1; then touch logs/done_djob_$n; log "DONE $n"; return 0; fi
    log "FAIL $n（第 $t 次）"
  done
  log "GIVEUP $n"; return 1
}
backup() {
  log "備用：ArcFace A16（seed 14）"
  step emb_A16 $PY -u emb_train.py --tag A16 --device cuda --epochs 30 --seed 14 --clip 1.0 --lr 7e-4 --margin-warmup 3 \
    && step emb_eval_A16 $PY -u emb_eval.py A16 && step emb_after_A16 $PY -u emb_after.py A16
}
while kill -0 1015662 2>/dev/null; do sleep 30; done
if [ ! -f logs/done_job3_kg_mixed ]; then log "FAIL 沒有 KataGo 混合 holdout 特徵 → NOTIFY"; backup; log "D_JOB_DONE"; exit 0; fi
step d_check_mixed nice -n 19 $PY -u d_check_mixed.py
if [ -f logs/d_go_mixed ]; then
  log "D 重新驗證通過（$(cat logs/d_go_mixed)）→ 補完 D"
  step d_resume $PY -u kg_rank.py test2pools && step d_final_mixed nice -n 19 $PY -u d_final_mixed.py
else
  log "NOTIFY D 重新驗證沒過 +0.005 → 不補完 D，等 Kai 決定 GPU 用途"
  backup
fi
log "D_JOB_DONE"

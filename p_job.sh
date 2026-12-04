#!/bin/bash
# 取代 m_job + n_job（11/18 14:55）：M1c（中後盤 ArcFace，第 3 epoch 門檻改 0.005）→ emb_after（CPU）
# → 混合 holdout KataGo（GPU）→ d_check_mixed（CPU）→ ≥ +0.005 才補完 D → d_final_mixed（不上傳）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/p_job.log; }
step() {
  local n=$1; shift
  [ -f logs/done_pjob_$n ] && { log "SKIP $n"; return 0; }
  log "START $n"
  if "$@" >> logs/pipe_pjob_$n.log 2>&1; then touch logs/done_pjob_$n; log "DONE $n"; return 0; fi
  log "FAIL $n"; return 1
}
M="--device cuda --epochs 30 --clip 1.0 --lr 7e-4 --margin-warmup 3 --seq seq-data/train_seq_full.npz --window 128 --start 128 --max-pos 256 --collapse-check 0.005"
step emb_M1c $PY -u emb_train.py --tag M1c --seed 20 $M && step emb_after_M1c nice -n 19 $PY -u emb_after.py M1c
step kg_mixed $PY -u kg_rank.py holdout_mixed || { step kg_mixed $PY -u kg_rank.py holdout_mixed || { log "NOTIFY KataGo 混合特徵失敗"; exit 1; }; }
step d_check_mixed nice -n 19 $PY -u d_check_mixed.py || { log "NOTIFY d_check_mixed 失敗"; exit 1; }
if [ -f logs/d_go_mixed ]; then
  log "D 重新驗證通過（$(cat logs/d_go_mixed)）→ 補完 D"
  step d_resume $PY -u kg_rank.py test2pools && step d_final_mixed nice -n 19 $PY -u d_final_mixed.py
else
  log "NOTIFY D 重新驗證沒過 +0.005 → 不補完 D，等 Kai 決定 GPU 用途"
fi
log "P_JOB_DONE"

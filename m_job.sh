#!/bin/bash
# 等 d_job（D 重新驗證，見 logs/d_job.pid）結束 → 中後盤 ArcFace M1（GPU）→ emb_after M1（CPU，黑白混合模擬交叉驗證）
# → 有 logs/d_go_mixed 才補完 D（GPU）→ d_final_mixed（CPU，不上傳）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/m_job.log; }
step() {
  local n=$1; shift
  [ -f logs/done_mjob_$n ] && { log "SKIP $n"; return 0; }
  log "START $n"
  if "$@" >> logs/pipe_mjob_$n.log 2>&1; then touch logs/done_mjob_$n; log "DONE $n"; return 0; fi
  log "FAIL $n"; return 1
}
DJ=$(cat logs/d_job.pid)
while kill -0 $DJ 2>/dev/null; do sleep 30; done
M="--device cuda --epochs 30 --clip 1.0 --lr 7e-4 --margin-warmup 3 --seq seq-data/train_seq_full.npz --window 128 --start 128 --max-pos 256"
# 塌縮或失敗 → 換 seed 重試一次（M1 seed 20 → M1b seed 21）
if step emb_M1 $PY -u emb_train.py --tag M1 --seed 20 $M; then T=M1
elif step emb_M1b $PY -u emb_train.py --tag M1b --seed 21 $M; then T=M1b
else T=; log "GIVEUP 中後盤 ArcFace（兩個 seed 都失敗）"; fi
[ -n "$T" ] && step emb_after_$T nice -n 19 $PY -u emb_after.py $T
if [ -f logs/d_go_mixed ]; then
  step d_resume $PY -u kg_rank.py test2pools && step d_final_mixed nice -n 19 $PY -u d_final_mixed.py
else
  log "NOTIFY D 沒有通過重新驗證（或還沒有結果）→ 不補完 D"
fi
log "M_JOB_DONE"

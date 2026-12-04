#!/bin/bash
# 11/18 夜間（Kai 19:50）：等 q_job（補 D → d_final_mixed）結束 → 第三批 → H2c → 第四批 → H2d → M2
# head 大小 256 / 384 用驗證玩家挑；評估 = 混合模擬 + KataGo 過濾；比目前目標版本 ≥ +0.003 才更新目標版本提交檔（不上傳）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_PROCS=6
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/r_job.log; }
step() {
  local n=$1; shift
  [ -f logs/done_rjob_$n ] && { log "SKIP $n"; return 0; }
  log "START $n"
  if "$@" >> logs/pipe_rjob_$n.log 2>&1; then touch logs/done_rjob_$n; log "DONE $n"; return 0; fi
  log "FAIL $n"; return 1
}
REF=$($PY -c "import json; print(json.load(open('logs/trunk_eval_H2b_H1b_kg.json'))['H2b+L7607c-32']['cv'])")
head_round() {   # head_round 標籤：兩種大小 → 驗證挑 → 評估 → 有進步就更新目標版本
  local t=$1
  step ${t}_256 $PY -u trunk_head.py attn --tag ${t}_256 --device cuda --memmap --d 256 && rm -f logs/trunk_moves_cache_${t}_256.npy
  step ${t}_384 $PY -u trunk_head.py attn --tag ${t}_384 --device cuda --memmap --d 384 && rm -f logs/trunk_moves_cache_${t}_384.npy
  local W=$($PY -c "
import json,os
c=[(json.load(open('runs-trunk/%s_args.json'%t))['best_val_nn'],t) for t in ('${t}_256','${t}_384') if os.path.exists('runs-trunk/%s_args.json'%t)]
print(max(c)[1] if c else '')")
  [ -z "$W" ] && { log "FAIL $t 兩種大小都沒有結果"; return 1; }
  log "$t 驗證挑到 $W"
  for suf in hm t2; do cp logs/trunk_head_${W}_$suf.npz logs/trunk_head_${t}_$suf.npz; done
  TRUNK_EVAL_KG=1 step eval_$t nice -n 19 $PY trunk_eval.py $t=logs/trunk_head_${t}_hm.npz || return 1
  local CV=$($PY -c "import json; print(json.load(open('logs/trunk_eval_${t}_kg.json'))['$t+L7607c-32']['cv'])")
  log "$t + L7607c-32 + KataGo：$CV（目前目標版本 $REF）"
  if $PY -c "import sys; sys.exit(0 if $CV >= $REF + 0.003 else 1)"; then
    step sub_$t nice -n 19 $PY trunk_submit4.py $t logs/trunk_eval_${t}_kg.json submission_player_TD_$t.csv \
      && { log "TARGET_UPDATE submission_player_TD_$t.csv（validate 見 logs/submission_player_TD_${t}_validate.txt）"; REF=$CV; }
  else
    log "$t 沒有比目前目標版本多 +0.003，不更新"
  fi
}
QJ=$(cat logs/q_job.pid)
while kill -0 $QJ 2>/dev/null; do sleep 30; done
step trainpl3 $PY kg_trunk.py trainpl3 && head_round H2c
step trainpl4 $PY kg_trunk.py trainpl4 && head_round H2d
step M2 $PY -u emb_train.py --tag M2 --seed 22 --device cuda --epochs 30 --clip 1.0 --lr 3e-4 --margin 0.2 --margin-warmup 6 \
  --seq seq-data/train_seq_full.npz --window 128 --start 128 --max-pos 256 --collapse-check 0.005 --best-on-collapse \
  && step emb_after_M2 nice -n 19 $PY -u emb_after.py M2
log "R_JOB_DONE"

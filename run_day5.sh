#!/bin/bash
# 11/17 23:40 起的夜間接力（取代 day4 後半）：
#  等落子品質（PID）跑完 → 判斷（CPU）→ 符合就補算測試題（GPU）+ kg6 → A7 → D（logs/d_go 存在才跑）→ ArcFace A8–A15
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export OMP_NUM_THREADS=6 FP_PROCS=6 PY
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
run() {
  local name=$1; shift
  if [ -f logs/done_$name ]; then log "SKIP $name（已完成）"; return 0; fi
  for try in 1 2; do
    log "START $name（第 $try 次）"
    if "$@" >> logs/pipe_$name.log 2>&1; then touch logs/done_$name; log "DONE $name"; return 0; fi
    log "FAIL $name（第 $try 次：$(tail -2 logs/pipe_$name.log | tr '\n' ' ' | cut -c1-200)）"
    sleep 30
  done
  log "GIVEUP $name，跳到下一項"; return 1
}
bg() { ( nice -n 19 bash -c "export PY=$PY; $(declare -f log run); $*" >> logs/day5.log 2>&1 ) & }
arcface() {
  local tag=$1 sd=$2
  run emb_$tag $PY -u emb_train.py --tag $tag --device cuda --epochs 30 --seed $sd --clip 1.0 --lr 7e-4 --margin-warmup 3
  if [ -f runs-emb/$tag/model.pth ] && [ -f logs/done_emb_$tag ]; then
    bg "run emb_eval_$tag \$PY -u emb_eval.py $tag; run emb_after_$tag \$PY -u emb_after.py $tag"
  else
    log "略過 $tag 的評估（模型沒有完成）"
  fi
}

QP=$1
log "等待落子品質（PID $QP）結束"
while kill -0 "$QP" 2>/dev/null; do sleep 15; done
N=$($PY -c "import numpy as np;print(len(np.load('logs/kg_quality.npz',allow_pickle=True)['ids']))" 2>/dev/null || echo 0)
log "落子品質已結束：$N 盤"
if [ "$N" -lt 14000 ]; then
  run kg_quality $PY -u kg_quality.py run        # 沒跑完就從存檔續跑
  N=$($PY -c "import numpy as np;print(len(np.load('logs/kg_quality.npz',allow_pickle=True)['ids']))" 2>/dev/null || echo 0)
else
  touch logs/done_kg_quality
fi
if [ "$N" -ge 14000 ]; then
  # 判斷（不採用時 decide 以錯誤碼結束 → 不重試，直接記錄）
  log "START kg_quality_decide"
  if nice -n 19 $PY -u kg_quality.py decide >> logs/pipe_kg_quality_decide.log 2>&1; then
    log "落子品質：採用（$(grep 判斷 logs/pipe_kg_quality_decide.log | tail -1)）"
    run kg_quality_test $PY -u kg_quality.py test && \
      run kg6 bash -c "nice -n 19 \$PY -u kg_quality.py kg6 && \$PY validate_submission.py rank submission_rank_kg6.csv | tee logs/kg6_validate.txt | grep -q PASS"
  else
    log "落子品質：不採用（$(grep 判斷 logs/pipe_kg_quality_decide.log | tail -1)）→ 跳過補算測試題"
  fi
else
  log "落子品質只有 $N 盤，略過判斷"
fi
arcface A7 5
if [ -f logs/d_go ]; then
  run kg_test2pools $PY -u kg_rank.py test2pools
else
  log "略過 D（d_check：KataGo − CNN = $($PY -c "import json;print('%+.4f'%json.load(open('logs/d_check.json'))['kg_minus_cnn'])" 2>/dev/null)，未達 0.02）"
fi
for sd in 6 7 8 9 10 11 12 13; do arcface A$((sd + 2)) $sd; done
wait
log "DAY5_ALL_DONE"

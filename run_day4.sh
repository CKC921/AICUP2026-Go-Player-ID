#!/bin/bash
# 11/17 21:20 起：A6 → 落子品質實驗（logs/quality_go 存在才跑）→ A7 → D（競賽一 test2 兩池 Human SL，目標落子）→ ArcFace A8 起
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
bg() { ( nice -n 19 bash -c "export PY=$PY; $(declare -f log run); $*" >> logs/day4.log 2>&1 ) & }
arcface() {  # 訓練一個 ArcFace；模型檔存在才評估（不用 && 接在 run 後面）
  local tag=$1 sd=$2
  run emb_$tag $PY -u emb_train.py --tag $tag --device cuda --epochs 30 --seed $sd --clip 1.0 --lr 7e-4 --margin-warmup 3
  if [ -f runs-emb/$tag/model.pth ] && [ -f logs/done_emb_$tag ]; then
    bg "run emb_eval_$tag \$PY -u emb_eval.py $tag; run emb_after_$tag \$PY -u emb_after.py $tag"
  else
    log "略過 $tag 的評估（模型沒有完成）"
  fi
}

arcface A6 4
if [ -f logs/quality_go ]; then
  run kg_quality $PY -u kg_quality.py run
  [ -f logs/done_kg_quality ] && bg "run kg_quality_eval \$PY -u kg_quality.py eval"
else
  log "略過落子品質實驗（logs/quality_go 不存在）"
fi
arcface A7 5
run kg_test2pools $PY -u kg_rank.py test2pools
for sd in 6 7 8 9 10 11 12 13; do arcface A$((sd + 2)) $sd; done
wait
log "DAY4_ALL_DONE"

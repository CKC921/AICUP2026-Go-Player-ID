#!/bin/bash
# 11/18 09:50 起：D（競賽一 test2 兩池 Human SL，目標落子）→ d_final（CPU）→ 主幹特徵實驗（logs/trunk_go 存在才跑）→ 備用 ArcFace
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
bg() { ( nice -n 19 bash -c "export PY=$PY; $(declare -f log run); $*" >> logs/day6.log 2>&1 ) & }

run kg_test2pools $PY -u kg_rank.py test2pools
if [ -f logs/done_kg_test2pools ]; then bg "run d_final \$PY -u d_final.py"; fi
log "等待主幹特徵實驗的核准（logs/trunk_go），最多 30 分鐘"
for i in $(seq 1 60); do [ -f logs/trunk_go ] && break; sleep 30; done
if [ -f logs/trunk_go ]; then
  run kg_trunk $PY -u kg_trunk.py run
  [ -f logs/done_kg_trunk ] && bg "run kg_trunk_decide \$PY -u kg_trunk.py decide"
else
  log "略過主幹特徵實驗（沒有 logs/trunk_go）"
fi
for sd in 14 15 16 17; do
  tag=A$((sd + 2))
  run emb_$tag $PY -u emb_train.py --tag $tag --device cuda --epochs 30 --seed $sd --clip 1.0 --lr 7e-4 --margin-warmup 3
  if [ -f runs-emb/$tag/model.pth ] && [ -f logs/done_emb_$tag ]; then
    bg "run emb_eval_$tag \$PY -u emb_eval.py $tag; run emb_after_$tag \$PY -u emb_after.py $tag"
  fi
done
wait
log "DAY6_ALL_DONE"

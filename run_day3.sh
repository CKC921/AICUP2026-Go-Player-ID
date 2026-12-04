#!/bin/bash
# 11/17 晚上起的 GPU 接力（取代 day2 後半）：等 day2（PID）跑完 C 第一部分 →
#  kg5（kg3 做法，CPU）→ A5 重跑（崩潰門檻 0.02、40 epoch）→ C 第二部分（第二批對手落子）→ kg5m + 分盤數檢查
#  → 備用：A6、A7…（seed 4 起，margin 暖身），每個跑完用交叉驗證決定是否加入組合
# day2 後面的步驟已用完成標記跳過（kg_train8k_b_opp 的標記在這裡先刪掉再跑）。
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export OMP_NUM_THREADS=6 FP_PROCS=6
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
bg() { ( nice -n 19 bash -c "export PY=$PY; $(declare -f log run); $*" >> logs/day3.log 2>&1 ) & }

WAIT_PID=$1
log "等待 day2（PID $WAIT_PID）結束"
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 15; done
log "day2 已結束：$(tail -1 logs/day2.log)"
rm -f logs/done_kg_train8k_b_opp

if [ -f logs/done_kg_train8k_b ]; then
  bg "run kg5 bash -c '\$PY -u kg_predict5.py target && \$PY validate_submission.py rank submission_rank_kg5.csv | tee logs/kg5_validate.txt | grep -q PASS && \$PY -u kg_check_n.py size'"
fi
run emb_A5 $PY -u emb_train.py --tag A5 --device cuda --epochs 40 --seed 3 --clip 1.0 --lr 7e-4 --margin-warmup 3 \
    --collapse-check 0.02 --seq seq-data/train_seq_full.npz --window 128 --max-pos 384 && \
  bg "run emb_eval_A5 \$PY -u emb_eval.py A5; run emb_after_A5 \$PY -u emb_after.py A5"
run kg_train8k_b_opp $PY -u kg_rank.py train8k_b_opp && \
  bg "run kg5m bash -c '\$PY -u kg_predict5.py merged && \$PY validate_submission.py rank submission_rank_kg5m.csv | tee logs/kg5m_validate.txt | grep -q PASS && \$PY -u kg_check_n.py'"
for sd in 4 5 6 7 8 9 10 11; do
  tag=A$((sd + 2))
  run emb_$tag $PY -u emb_train.py --tag $tag --device cuda --epochs 30 --seed $sd --clip 1.0 --lr 7e-4 --margin-warmup 3 && \
    bg "run emb_eval_$tag \$PY -u emb_eval.py $tag; run emb_after_$tag \$PY -u emb_after.py $tag"
done
wait
log "DAY3_ALL_DONE"

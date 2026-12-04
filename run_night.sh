#!/bin/bash
# 夜間接力（11/16 晚上）：等第五段（ArcFace A1）結束後全自動執行。
#  GPU：(1) 競賽二測試題對手落子 → (2) ArcFace 增益 ≥ 0.05：A2 改良版；否則：競賽一 test2 兩池 KataGo → (3) 8,000 盤對手落子
#  CPU：A1 評估與 P7（和 GPU 同時跑）、kg3 提交檔
# 規則：每步失敗就從存檔處重試一次；再失敗記錄原因、跳下一項（GPU 不閒著）。
cd ~/aicup2026/AICup-2026-Tutorial && source .venv/bin/activate
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
run() {  # run 名稱 指令...（失敗重試一次，再失敗就跳過，回傳非 0）
  local name=$1; shift
  if [ -f logs/done_$name ]; then log "SKIP $name（已完成）"; return 0; fi
  for try in 1 2; do
    log "START $name（第 $try 次）"
    if "$@" >> logs/pipe_$name.log 2>&1; then touch logs/done_$name; log "DONE $name"; return 0; fi
    log "FAIL $name（第 $try 次，見 logs/pipe_$name.log 最後幾行：$(tail -2 logs/pipe_$name.log | tr '\n' ' ' | cut -c1-200)）"
    sleep 30
  done
  log "GIVEUP $name，跳到下一項"; return 1
}
WAIT_PID=$1
log "等待第五段（PID $WAIT_PID，ArcFace A1）結束"
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 15; done
log "第五段已結束：$(tail -1 logs/pipeline5.log)"

# CPU：A1 評估 + P7（背景，和 GPU 同時）
if [ -f logs/done_emb_A1 ]; then
  ( OMP_NUM_THREADS=6 FP_PROCS=6 nice -n 19 bash -c "$(declare -f log run); run emb_eval_A1 python -u emb_eval.py A1" >> logs/night.log 2>&1 ) &
  EVAL_PID=$!
  log "CPU：A1 評估在背景執行（PID $EVAL_PID）"
else
  log "A1 沒有完成，略過 A1 評估"
fi

# GPU (1)：競賽二測試題對手落子 → kg3（CPU）
if run kg_ranktest_opp python -u kg_rank.py ranktest_opp; then
  run kg3 bash -c "OMP_NUM_THREADS=6 nice -n 19 python -u kg_predict.py submission_rank_kg3.csv es_t4 no yes && python validate_submission.py rank submission_rank_kg3.csv | tee logs/kg3_validate.txt | grep -q PASS"
fi

# GPU (2)：看 A1 的增益決定
[ -n "$EVAL_PID" ] && { log "等待 A1 評估（PID $EVAL_PID）"; while kill -0 "$EVAL_PID" 2>/dev/null; do sleep 15; done; }
GAIN=$(head -1 logs/arcface_gain_A1.txt 2>/dev/null || echo 0)
log "A1 增益 = $GAIN"
if python -c "import sys; sys.exit(0 if float('$GAIN') >= 0.05 else 1)"; then
  log "增益 ≥ 0.05 → 跑 ArcFace A2（d384、6 層、30 epoch）"
  if run emb_A2 python -u emb_train.py --tag A2 --device cuda --epochs 30 --d 384 --layers 6; then
    ( OMP_NUM_THREADS=6 FP_PROCS=6 nice -n 19 bash -c "$(declare -f log run); run emb_eval_A2 python -u emb_eval.py A2" >> logs/night.log 2>&1 ) &
  fi
else
  log "增益 < 0.05 → 跑競賽一 test2 兩池 KataGo"
  run kg_test2pools python -u kg_rank.py test2pools
fi

# GPU (3)：8,000 盤對手落子
run kg_train8k_opp python -u kg_rank.py train8k_opp
wait
log "NIGHT_ALL_DONE"

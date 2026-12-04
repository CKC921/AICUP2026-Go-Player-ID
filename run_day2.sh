#!/bin/bash
# 11/17 白天起的 GPU 接力（不閒置）：ArcFace A3/A4/A5 → KataGo preaz 小測試 → B（holdout 對手 5,000 盤 → kg4）
# → C（再 8,000 盤目標 + 對手）→ D（競賽一 test2 兩池）→ 備用：一直訓練 ArcFace（seed 4, 5, …）
# 每步失敗從存檔處重試一次；再失敗記錄 GIVEUP、跳下一項。CPU 評估在背景和 GPU 同時跑（nice 19、6 執行緒）。
cd ~/aicup2026/AICup-2026-Tutorial && source .venv/bin/activate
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
bg() {  # 背景 CPU 工作（低優先權）
  ( nice -n 19 bash -c "$(declare -f log run); $*" >> logs/day2.log 2>&1 ) &
}

run emb_A3 python -u emb_train.py --tag A3 --device cuda --epochs 30 --seed 1 --clip 1.0 --lr 7e-4 --margin-warmup 3 && \
  bg "run emb_eval_A3 python -u emb_eval.py A3; run emb_ens_A123 python -u emb_ens.py A1 A2 A3"
run emb_A4 python -u emb_train.py --tag A4 --device cuda --epochs 30 --seed 2 --clip 1.0 --lr 7e-4 --margin-warmup 3 && \
  bg "run emb_eval_A4 python -u emb_eval.py A4; run emb_ens_A1234 python -u emb_ens.py A1 A2 A3 A4"
log "等待整盤序列資料（logs/done_seq_full）"
for i in $(seq 1 240); do [ -f logs/done_seq_full ] && break; sleep 30; done
if [ -f logs/done_seq_full ]; then
  run emb_A5 python -u emb_train.py --tag A5 --device cuda --epochs 30 --seed 3 --clip 1.0 --lr 7e-4 --margin-warmup 3 --seq seq-data/train_seq_full.npz --window 128 --max-pos 384 && \
    bg "run emb_eval_A5 python -u emb_eval.py A5; run emb_ens_A12345 python -u emb_ens.py A1 A2 A3 A4 A5"
else
  log "GIVEUP emb_A5：整盤序列資料 2 小時內沒準備好"
fi
run kg_preaz python -u kg_rank.py preaz_probe
run kg_holdout_opp_rest python -u kg_rank.py holdout_opp_rest && \
  run kg4 bash -c "nice -n 19 python -u kg_predict4.py && python validate_submission.py rank submission_rank_kg4.csv | tee logs/kg4_validate.txt | grep -q PASS"
run kg_train8k_b python -u kg_rank.py train8k_b
run kg_train8k_b_opp python -u kg_rank.py train8k_b_opp
run kg_test2pools python -u kg_rank.py test2pools
# 備用：一直訓練 ArcFace（不同 seed），直到被停止
for sd in 4 5 6 7 8 9; do
  run emb_A1s$sd python -u emb_train.py --tag A1s$sd --device cuda --epochs 30 --seed $sd --clip 1.0 --lr 7e-4 --margin-warmup 3 && \
    bg "run emb_eval_A1s$sd python -u emb_eval.py A1s$sd"
done
wait
log "DAY2_ALL_DONE"

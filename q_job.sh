#!/bin/bash
# 今晚 GPU（Kai 11/18 15:30）：等 p_job（KataGo 混合 → D 重新驗證）結束 →
# 1. H2（attn head，GPU）→ 評估 → 比 T2 ≥ +0.005 做提交檔
# 2. 第二批訓練玩家主幹特徵（GPU 約 2 小時）→ H1b（mlp，CPU）、L2x（LDA，CPU）、H2b（attn，GPU）→ 各自評估 / 提交檔
# 3. D 通過（logs/d_go_mixed）→ 補完 D → d_final_mixed
# 4. 中後盤 ArcFace M2（lr 3e-4、margin 0.2、暖身 6、塌縮時用最佳 epoch）→ emb_after M2
# 都不上傳。log：logs/q_job.log
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_PROCS=6
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/q_job.log; }
step() {
  local n=$1; shift
  [ -f logs/done_qjob_$n ] && { log "SKIP $n"; return 0; }
  log "START $n"
  if "$@" >> logs/pipe_qjob_$n.log 2>&1; then touch logs/done_qjob_$n; log "DONE $n"; return 0; fi
  log "FAIL $n"; return 1
}
evalsub() {   # evalsub 標籤：評估 → 比 T2 ≥ +0.005 才做提交檔 submission_player_T_<標籤>.csv
  local t=$1
  step eval_$t nice -n 19 $PY trunk_eval.py $t=logs/trunk_head_${t}_hm.npz || return 1
  if $PY -c "
import json,sys
r=json.load(open('logs/trunk_eval_$t.json'))
k=max([k for k in r if isinstance(r[k],dict) and 'gain_vs_T2' in r[k]], key=lambda k:r[k]['cv'])
print('最佳 %s 比 T2 %+.4f' % (k, r[k]['gain_vs_T2'])); sys.exit(0 if r[k]['gain_vs_T2']>=0.005 else 1)" >> logs/q_job.log; then
    step sub_$t nice -n 19 $PY trunk_submit3.py $t submission_player_T_$t.csv && log "SUBMISSION submission_player_T_$t.csv（validate 見 logs/submission_player_T_${t}_validate.txt）"
  else
    log "$t 比 T2 不到 +0.005，不做提交檔"
  fi
}
PJ=$(cat logs/p_job.pid)
while kill -0 $PJ 2>/dev/null; do sleep 30; done
# 1. attn head
step H2 $PY -u trunk_head.py attn --tag H2 --device cuda && evalsub H2
# 2. 第二批訓練玩家
if step trainpl2 $PY kg_trunk.py trainpl2; then
  step H1b nice -n 19 $PY -u trunk_head.py mlp --tag H1b --device cpu --threads 6 && evalsub H1b
  step L2x nice -n 19 $PY trunk_lda2.py && evalsub L2x
  step H2b $PY -u trunk_head.py attn --tag H2b --device cuda --cap 64 --moves 64 && evalsub H2b
fi
# 3. D
if [ -f logs/d_go_mixed ]; then
  step d_resume $PY -u kg_rank.py test2pools && step d_final_mixed nice -n 19 $PY -u d_final_mixed.py
else
  log "D 沒有通過重新驗證 → 不補完 D"
fi
# 4. 中後盤 ArcFace（溫和設定）
step M2 $PY -u emb_train.py --tag M2 --seed 22 --device cuda --epochs 30 --clip 1.0 --lr 3e-4 --margin 0.2 --margin-warmup 6 \
  --seq seq-data/train_seq_full.npz --window 128 --start 128 --max-pos 256 --collapse-check 0.005 --best-on-collapse \
  && step emb_after_M2 nice -n 19 $PY -u emb_after.py M2
log "Q_JOB_DONE"

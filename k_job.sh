#!/bin/bash
# 11/19（Kai 同意）：kata1 最強網路的主幹特徵（約 5 小時）→ attention head K1（64 手）→ 和 H2d64 組合 → 混合模擬 + KataGo
# ≥ TD_H2d64 +0.003 才做 submission_player_TD_HK.csv（不上傳）。log：logs/k_job.log
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_PROCS=6
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/k_job.log; }
step() { local n=$1; shift; [ -f logs/done_kjob_$n ] && { log "SKIP $n"; return 0; }; log "START $n"
  if "$@" >> logs/pipe_kjob_$n.log 2>&1; then touch logs/done_kjob_$n; log "DONE $n"; return 0; fi; log "FAIL $n"; return 1; }
while kill -0 1239721 2>/dev/null; do sleep 30; done
REF=$($PY -c "import json; print(json.load(open('logs/trunk_eval_H2d64_kg.json'))['H2d64+L7607c-32']['cv'])")
for m in trainpl trainpl2 holdout_mixed test2pools; do
  TRUNK_NET=kata1 step k1_$m $PY kg_trunk.py $m || { log "NOTIFY kata1 抽 $m 失敗"; exit 1; }
done
TRUNK_NET=kata1 step K1 $PY -u trunk_head.py attn --tag K1 --device cuda --memmap --cap 64 --moves 64 --d 256 && rm -f logs/trunk_moves_cache_K1.npy || exit 1
TRUNK_EVAL_KG=1 step eval_K1 nice -n 19 $PY trunk_eval.py K1=logs/trunk_head_K1_hm.npz
BEST=""; BCV=0
for w in 0.25 0.5 1; do
  t=HK${w/./}
  step ens_$t $PY head_ens.py $t H2d64 K1:$w && TRUNK_EVAL_KG=1 step eval_$t nice -n 19 $PY trunk_eval.py $t=logs/trunk_head_${t}_hm.npz
  CV=$($PY -c "import json; print(json.load(open('logs/trunk_eval_${t}_kg.json'))['$t+L7607c-32']['cv'])" 2>/dev/null)
  log "$t（H2d64 + K1×$w）+ L + KataGo：$CV（TD_H2d64 $REF）"
  [ -n "$CV" ] && $PY -c "import sys; sys.exit(0 if $CV > $BCV else 1)" && { BEST=$t; BCV=$CV; }
done
if [ -n "$BEST" ] && $PY -c "import sys; sys.exit(0 if $BCV >= $REF + 0.003 else 1)"; then
  step sub_HK nice -n 19 $PY trunk_submit4.py $BEST logs/trunk_eval_${BEST}_kg.json submission_player_TD_HK.csv && log "TARGET_UPDATE submission_player_TD_HK.csv（$BEST）"
else
  log "kata1 組合（最好 $BEST $BCV）沒有比 TD_H2d64 多 +0.003，不更新"
fi
log "K_JOB_DONE"

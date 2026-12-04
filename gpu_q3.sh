#!/bin/bash
# 11/22 GPU 佇列 3：等 gpu_q2 結束 → B9 對手方落子點抽取 → CF-L 模擬 4 個 head → 評估 → [通過才] test2 兩池
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q3.log; }
step() { local n=$1; shift; [ -f logs/done_q3_$n ] && return 0; log "START $n"
  if "$@" >> logs/pipe_q3_$n.log 2>&1; then touch logs/done_q3_$n; log "DONE $n"; else log "FAIL $n"; fi; }
Q2=$(cat logs/gpu_q2.pid); while kill -0 $Q2 2>/dev/null; do sleep 60; done
step loc_holdout_opp env TRUNK_LOCAL=1 TRUNK_PROCS=6 $PY -u kg_trunk.py holdout_opp_moves
step loc_ranktest_opp env TRUNK_LOCAL=1 TRUNK_PROCS=6 $PY -u kg_trunk.py ranktest_opp_moves
HEAD="attn --device cuda --memmap --cap 64 --moves 64 --d 256"
for s in 0 1 2 3; do
  step CFL$s env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head.py $HEAD --tag CFL$s --cand-sim $s; rm -f logs/trunk_moves_cache_CFL$s.npy
done
step evalCFL env TRUNK_EVAL_KG=1 TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1 TRUNK_EVAL_OUT=logs/trunk_eval_CFL_wide.json \
  $PY -u trunk_eval.py HL64=logs/trunk_head_HL64_hm.npz 'CFL=logs/trunk_head_CFL{s}_hm.npz'
BEST=$(cat logs/current_best_cv.txt 2>/dev/null || echo 0.7997)
if $PY -c "import json,sys; sys.exit(0 if json.load(open('logs/trunk_eval_CFL_wide.json'))['CFL']['cv']>=$BEST+0.003 else 1)"; then
  log "CFL 通過（門檻 $BEST + 0.003）"
  step CFLpub env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head.py $HEAD --tag CFLpub --cand-pool public; rm -f logs/trunk_moves_cache_CFLpub.npy
  step CFLpriv env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head.py $HEAD --tag CFLpriv --cand-pool private; rm -f logs/trunk_moves_cache_CFLpriv.npy
else log "CFL 沒通過（門檻 $BEST + 0.003）"; fi
log "Q3_DONE"

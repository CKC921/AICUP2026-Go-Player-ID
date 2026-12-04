#!/bin/bash
# 11/22 18:50 GPU 佇列 5（取代 gpu_q4）：快速路徑 HLs2 → CFL0–3 → B9 對手方落子點 → [CFL 通過才] CFLpub / CFLpriv；重 RAM 步驟用 flock 排隊
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q5.log; }
step() { local n=$1; shift; [ -f logs/done_q5_$n ] && return 0; log "START $n"
  if "$@" >> logs/pipe_q5_$n.log 2>&1; then touch logs/done_q5_$n; log "DONE $n"; else log "FAIL $n"; fi; }
L="flock logs/ram.lock"
HEAD="attn --device cuda --memmap --cap 64 --moves 64 --d 256"
step HLs2 $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py $HEAD --tag HLs2 --seed 2; rm -f logs/trunk_moves_cache_HLs2*.npy
for s in 0 1 2 3; do
  step CFL$s $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py $HEAD --tag CFL$s --cand-sim $s; rm -f logs/trunk_moves_cache_CFL$s*.npy
done
step loc_holdout_opp env TRUNK_LOCAL=1 TRUNK_PROCS=6 $PY -u kg_trunk.py holdout_opp_moves
step loc_ranktest_opp env TRUNK_LOCAL=1 TRUNK_PROCS=6 $PY -u kg_trunk.py ranktest_opp_moves
while [ ! -f logs/done_r4_evalCFL ]; do sleep 60; done
if [ -f logs/pass_CFL ]; then
  step CFLpub $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py $HEAD --tag CFLpub --cand-pool public; rm -f logs/trunk_moves_cache_CFLpub*.npy
  step CFLpriv $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py $HEAD --tag CFLpriv --cand-pool private; rm -f logs/trunk_moves_cache_CFLpriv*.npy
fi
log "Q5_DONE"

#!/bin/bash
# 11/22 12:40 GPU 佇列 4（取代 gpu_q3 和 gpu_q2 的 HLs2）：等 gpu_q2（HL5）結束 → HL64f 一致性重訓 → HLs2 → CFL0–3 → B9 對手方落子點 → [CFL 通過才] CFLpub / CFLpriv
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q4.log; }
step() { local n=$1; shift; [ -f logs/done_q4_$n ] && return 0; log "START $n"
  if "$@" >> logs/pipe_q4_$n.log 2>&1; then touch logs/done_q4_$n; log "DONE $n"; else log "FAIL $n"; fi; }
while kill -0 287456 2>/dev/null; do sleep 30; done
rm -f logs/trunk_moves_cache_HL5*.npy
HEAD="attn --device cuda --memmap --cap 64 --moves 64 --d 256"
step HL64f env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py $HEAD --tag HL64f; rm -f logs/trunk_moves_cache_HL64f*.npy
[ -f logs/done_q4_HL64f ] && log "$($PY fast_check.py 2>&1 | tail -1)"
if [ -f logs/fast_ok ]; then TH=trunk_head_fast.py; else TH=trunk_head.py; fi
log "之後的訓練用 $TH"
step HLs2 env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u $TH $HEAD --tag HLs2 --seed 2; rm -f logs/trunk_moves_cache_HLs2*.npy
for s in 0 1 2 3; do
  step CFL$s env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u $TH $HEAD --tag CFL$s --cand-sim $s; rm -f logs/trunk_moves_cache_CFL$s*.npy
done
step loc_holdout_opp env TRUNK_LOCAL=1 TRUNK_PROCS=6 $PY -u kg_trunk.py holdout_opp_moves
step loc_ranktest_opp env TRUNK_LOCAL=1 TRUNK_PROCS=6 $PY -u kg_trunk.py ranktest_opp_moves
while [ ! -f logs/done_r3_evalCFL ]; do sleep 60; done
if [ -f logs/pass_CFL ]; then
  step CFLpub env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u $TH $HEAD --tag CFLpub --cand-pool public; rm -f logs/trunk_moves_cache_CFLpub*.npy
  step CFLpriv env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u $TH $HEAD --tag CFLpriv --cand-pool private; rm -f logs/trunk_moves_cache_CFLpriv*.npy
fi
log "Q4_DONE"

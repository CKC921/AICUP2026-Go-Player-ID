#!/bin/bash
# 11/22 01:20 GPU 佇列（取代 gpu_q1）：等 HLs1（python 281587）→ RL → 原測試集落子點 → 第五批落子點 → HL5 → HLs2
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q2.log; }
step() { local n=$1; shift; [ -f logs/done_q2_$n ] && return 0; log "START $n"
  if "$@" >> logs/pipe_q2_$n.log 2>&1; then touch logs/done_q2_$n; log "DONE $n"; else log "FAIL $n"; fi; }
while kill -0 281587 2>/dev/null; do sleep 30; done
[ -f logs/trunk_head_HLs1_hm.npz ] && touch logs/done_hl_HLs1 && log "HLs1 輸出存在"
rm -f logs/trunk_moves_cache_HLs1.npy
while ! grep -q RL_EXTRACT_DONE logs/rl_extract.log 2>/dev/null; do sleep 30; done
step RL env TRUNK_LOCAL=1 $PY -u trunk_rank_head.py --tag RL --device cuda --sets 4 --memmap
step loc_origsim env TRUNK_LOCAL=1 TRUNK_PROCS=6 $PY -u kg_trunk.py origsim_moves
step loc_origtest env TRUNK_LOCAL=1 TRUNK_PROCS=6 $PY -u kg_trunk.py origtest_moves
step loc_trainpl5 env TRUNK_LOCAL=1 TRUNK_PROCS=6 $PY -u kg_trunk.py trainpl5
step HL5 env TRUNK_LOCAL=1 $PY -u trunk_head.py attn --device cuda --memmap --cap 64 --moves 64 --d 256 --tag HL5
rm -f logs/trunk_moves_cache_HL5.npy
step HLs2 env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head.py attn --device cuda --memmap --cap 64 --moves 64 --d 256 --tag HLs2 --seed 2
rm -f logs/trunk_moves_cache_HLs2.npy
log "Q2_DONE"

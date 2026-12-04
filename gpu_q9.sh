#!/bin/bash
# 11/23 02:10 GPU 佇列 9（接手 gpu_q8）：等 gpu_q8 結束 → C9a HL7s1、HL7s2 → C11 verify + 抽取（第 1–5 批、混合 holdout、test2）→ HLP5 → [評估通過才] HLP5s1、HLP5s2
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q9.log; }
step() { local n=$1; shift; [ -f logs/done_q9_$n ] && return 0; log "START $n"
  if "$@" >> logs/pipe_q9_$n.log 2>&1; then touch logs/done_q9_$n; log "DONE $n"; return 0; else log "FAIL $n"; return 1; fi; }
retry() { local n=$1; shift; for t in 1 2 3; do step $n "$@" && return 0; log "重試 $n（第 $t 次失敗，等 2 分鐘）"; sleep 120; done; return 1; }
L="flock logs/ram.lock"
HEAD="attn --device cuda --memmap --cap 64 --moves 64 --d 256"
Q8=$(cat logs/gpu_q8.pid); while kill -0 $Q8 2>/dev/null; do sleep 30; done
if [ -f logs/done_q8_HL7 ]; then
  for s in 1 2; do retry HL7s$s $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=7 $PY -u trunk_head_fast.py $HEAD --tag HL7s$s --seed $s; rm -f logs/trunk_moves_cache_HL7s$s*.npy logs/fast_disk_HL7s$s.npy; done
fi
retry prv_verify env TRUNK_PROCS=6 $PY -u kg_trunk_prev.py verify || { log "C11 verify 不通過 → 不抽"; log "Q9_DONE"; exit 0; }
for g in holdout_mixed test2pools trainpl trainpl2 trainpl3 trainpl4 trainpl5; do
  retry prv_$g env TRUNK_PROCS=6 $PY -u kg_trunk_prev.py $g || { log "抽取 $g 失敗 → 停"; log "Q9_DONE"; exit 1; }
done
retry HLP5 $L env TRUNK_LOCAL=1 TRUNK_PREV=1 TRUNK_MAXSETS=5 $PY -u trunk_head_fast.py $HEAD --tag HLP5; rm -f logs/trunk_moves_cache_HLP5*.npy logs/fast_disk_HLP5.npy
while [ ! -f logs/done_r9_HLP5 ]; do sleep 60; done
if [ -f logs/pass_HLP5single ]; then
  for s in 1 2; do retry HLP5s$s $L env TRUNK_LOCAL=1 TRUNK_PREV=1 TRUNK_MAXSETS=5 $PY -u trunk_head_fast.py $HEAD --tag HLP5s$s --seed $s; rm -f logs/trunk_moves_cache_HLP5s$s*.npy logs/fast_disk_HLP5s$s.npy; done
fi
log "Q9_DONE"

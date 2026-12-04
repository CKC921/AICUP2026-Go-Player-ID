#!/bin/bash
# 11/23 08:50 GPU 佇列 11：等 C11 抽取結束 → C13 6k 版抽取（verify → 混合 holdout、test2、第 1–5 批）→ HLK5 →（cpu_relay11 判斷）HLK5s1、HLK5s2
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q11.log; }
step() { local n=$1; shift; [ -f logs/done_q11_$n ] && return 0; log "START $n"
  if "$@" >> logs/pipe_q11_$n.log 2>&1; then touch logs/done_q11_$n; log "DONE $n"; return 0; else log "FAIL $n"; return 1; fi; }
retry() { local n=$1; shift; for t in 1 2 3; do step $n "$@" && return 0; log "重試 $n（第 $t 次失敗，等 2 分鐘）"; sleep 120; done; return 1; }
L="flock logs/ram.lock"
HEAD="attn --device cuda --memmap --cap 64 --moves 64 --d 256"
Q9=$(cat logs/gpu_q9.pid); while [ ! -f logs/done_q9_prv_trainpl5 ] && kill -0 $Q9 2>/dev/null; do sleep 60; done
retry k6_verify env TRUNK_PROFILE=6k TRUNK_PROCS=6 $PY -u kg_trunk_prof.py verify || { log "C13 verify 不通過 → 停"; log "Q11_DONE"; exit 0; }
for g in holdout_mixed test2pools trainpl trainpl2 trainpl3 trainpl4 trainpl5; do
  df_c=$(df -BG /mnt/c | awk 'NR==2{gsub("G","",$4); print $4}'); [ "$df_c" -lt 40 ] && { log "C 槽剩 ${df_c}G → 停"; log "Q11_DONE"; exit 1; }
  retry k6_$g env TRUNK_PROFILE=6k TRUNK_PROCS=6 $PY -u kg_trunk_prof.py $g || { log "抽取 $g 失敗 → 停"; log "Q11_DONE"; exit 1; }
done
retry HLK5 $L env TRUNK_LOCAL=1 TRUNK_PSUF=_p6k TRUNK_MAXSETS=5 $PY -u trunk_head_fast.py $HEAD --tag HLK5; rm -f logs/trunk_moves_cache_HLK5*.npy logs/fast_disk_HLK5.npy
while [ ! -f logs/done_r11_HLK5 ]; do sleep 60; done
if [ -f logs/pass_HLK5single ]; then
  for s in 1 2; do retry HLK5s$s $L env TRUNK_LOCAL=1 TRUNK_PSUF=_p6k TRUNK_MAXSETS=5 $PY -u trunk_head_fast.py $HEAD --tag HLK5s$s --seed $s; rm -f logs/trunk_moves_cache_HLK5s$s*.npy logs/fast_disk_HLK5s$s.npy; done
fi
log "Q11_DONE"

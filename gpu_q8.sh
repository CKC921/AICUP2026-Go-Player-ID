#!/bin/bash
# 11/22 21:20 GPU 佇列 8（接手 gpu_q6/q7）：第 6–10 批抽取（失敗重試、可續跑）+ HL6–HL10（C8 / C8 延伸）→ 最大批次 seed 1、2（C9a）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q8.log; }
step() { local n=$1; shift; [ -f logs/done_q8_$n ] && return 0; log "START $n"
  if "$@" >> logs/pipe_q8_$n.log 2>&1; then touch logs/done_q8_$n; log "DONE $n"; return 0; else log "FAIL $n"; return 1; fi; }
retry() { local n=$1; shift; for t in 1 2 3; do step $n "$@" && return 0; log "重試 $n（第 $t 次失敗，等 2 分鐘）"; sleep 120; done; return 1; }
L="flock logs/ram.lock"
HEAD="attn --device cuda --memmap --cap 64 --moves 64 --d 256"
MAXN=5
for n in 6 7 8 9 10; do
  df_c=$(df -BG /mnt/c | awk 'NR==2{gsub("G","",$4); print $4}'); [ "$df_c" -lt 45 ] && { log "C 槽剩 ${df_c}G → 不再抽"; break; }
  retry ext$n env TRUNK_PROCS=6 $PY -u kg_trunk_both.py trainpl$n || break
  retry HL$n $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=$n $PY -u trunk_head_fast.py $HEAD --tag HL$n; rm -f logs/trunk_moves_cache_HL$n*.npy logs/fast_disk_HL$n.npy
  [ -f logs/done_q8_HL$n ] && MAXN=$n
done
echo $MAXN > logs/c9_maxn.txt; log "C9a 用 HL$MAXN"
if [ "$MAXN" -ge 6 ]; then
  for s in 1 2; do
    retry HL${MAXN}s$s $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=$MAXN $PY -u trunk_head_fast.py $HEAD --tag HL${MAXN}s$s --seed $s; rm -f logs/trunk_moves_cache_HL${MAXN}s$s*.npy logs/fast_disk_HL${MAXN}s$s.npy
  done
fi
log "Q8_DONE"

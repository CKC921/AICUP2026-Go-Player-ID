#!/bin/bash
# 11/22 20:30 GPU 佇列 7：等 gpu_q6 → 第 9、10 批抽取 + HL9 / HL10（C8 延伸）→ 最大批次再訓 seed 1、2（C9a）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q7.log; }
step() { local n=$1; shift; [ -f logs/done_q7_$n ] && return 0; log "START $n"
  if "$@" >> logs/pipe_q7_$n.log 2>&1; then touch logs/done_q7_$n; log "DONE $n"; else log "FAIL $n"; fi; }
L="flock logs/ram.lock"
HEAD="attn --device cuda --memmap --cap 64 --moves 64 --d 256"
Q6=$(cat logs/gpu_q6.pid); while kill -0 $Q6 2>/dev/null; do sleep 60; done
MAXN=0; for n in 6 7 8; do [ -f logs/done_q6_HL$n ] && MAXN=$n; done
if [ "$MAXN" = 8 ]; then
  for n in 9 10; do
    df_c=$(df -BG /mnt/c | awk 'NR==2{gsub("G","",$4); print $4}'); [ "$df_c" -lt 45 ] && { log "C 槽剩 ${df_c}G → 不再抽"; break; }
    step ext$n env TRUNK_PROCS=6 $PY -u kg_trunk_both.py trainpl$n || true
    [ -f logs/done_q7_ext$n ] || break
    step HL$n $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=$n $PY -u trunk_head_fast.py $HEAD --tag HL$n; rm -f logs/trunk_moves_cache_HL$n*.npy
    [ -f logs/done_q7_HL$n ] && MAXN=$n
  done
fi
echo $MAXN > logs/c9_maxn.txt; log "C9a 用 HL$MAXN"
if [ "$MAXN" -ge 6 ]; then
  for s in 1 2; do
    step HL${MAXN}s$s $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=$MAXN $PY -u trunk_head_fast.py $HEAD --tag HL${MAXN}s$s --seed $s; rm -f logs/trunk_moves_cache_HL${MAXN}s$s*.npy
  done
fi
log "Q7_DONE"

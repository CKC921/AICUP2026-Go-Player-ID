#!/bin/bash
# 11/22 19:00 GPU 佇列 6：等 gpu_q5 的 B9 抽取完成 → HL5s1、HL5s2（C7）→ 第 6/7/8 批抽取（C8，先驗證 kg_trunk_both）→ HL6 / HL7 / HL8
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q6.log; }
step() { local n=$1; shift; [ -f logs/done_q6_$n ] && return 0; log "START $n"
  if "$@" >> logs/pipe_q6_$n.log 2>&1; then touch logs/done_q6_$n; log "DONE $n"; else log "FAIL $n"; fi; }
L="flock logs/ram.lock"
HEAD="attn --device cuda --memmap --cap 64 --moves 64 --d 256"
while [ ! -f logs/done_q5_loc_ranktest_opp ] && ! grep -q "FAIL loc_" logs/gpu_q5.log 2>/dev/null; do sleep 60; done
for s in 1 2; do
  step HL5s$s $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=5 $PY -u trunk_head_fast.py $HEAD --tag HL5s$s --seed $s; rm -f logs/trunk_moves_cache_HL5s$s*.npy
done
step verify_both $PY -u kg_trunk_both.py verify5 300
for n in 6 7 8; do
  if [ -f logs/done_q6_verify_both ]; then
    step ext$n env TRUNK_PROCS=6 $PY -u kg_trunk_both.py trainpl$n
  else
    step ext${n}g env TRUNK_PROCS=6 $PY -u -c "import kg_trunk as K; K.main_trainplN($n)"
    step ext${n}l env TRUNK_LOCAL=1 TRUNK_PROCS=6 $PY -u -c "import kg_trunk as K; K.main_trainplN($n)"
    [ -f logs/done_q6_ext${n}l ] && touch logs/done_q6_ext$n
  fi
  [ -f logs/done_q6_ext$n ] || break
  df_c=$(df -BG /mnt/c | awk 'NR==2{gsub("G","",$4); print $4}'); [ "$df_c" -lt 45 ] && { log "C 槽剩 ${df_c}G → 停止"; break; }
  step HL$n $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=$n $PY -u trunk_head_fast.py $HEAD --tag HL$n; rm -f logs/trunk_moves_cache_HL$n*.npy
done
log "Q6_DONE"

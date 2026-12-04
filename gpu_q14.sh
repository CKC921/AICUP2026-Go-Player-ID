#!/bin/bash
# 11/23 21:55 競賽一佇列 14：等 HL96s1（python 765899）結束 → 等 B15 抽取全部結束（gpu_q12 Q12_DONE）→ HL96s2 → 評估 HL96ENS、HLALL96
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q14.log; }
L="flock logs/ram.lock"; export TRUNK_EVAL_KG=1
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
cvof() { $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_$1_wide.json'))['$1']['cv'])"; }
ev() { local name=$1; log "START $name 評估"; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${name}_wide.json $PY -u trunk_eval.py $name=logs/trunk_head_${name}_hm.npz > logs/trunk_eval_${name}_wide.log 2>&1; log "DONE $name：$(cvof $name)"; }
while kill -0 765899 2>/dev/null; do sleep 30; done
rm -f logs/trunk_moves_cache_HL96s1*.npy logs/fast_disk_HL96s1.npy
[ -f logs/trunk_head_HL96s1_t2.npz ] && touch logs/done_q13_HL96s1 && log "HL96s1 完成：$(grep 最佳模型 logs/pipe_q13_HL96s1.log)"
while ! grep -q Q12_DONE logs/gpu_q12.log 2>/dev/null; do sleep 60; done
log "START HL96s2"
$L env FAST_RAM_GB=3 TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py attn --device cuda --memmap --cap 96 --moves 96 --d 256 --seed 2 --tag HL96s2 >> logs/pipe_q13_HL96s2.log 2>&1 && touch logs/done_q13_HL96s2 && log "DONE HL96s2"
rm -f logs/trunk_moves_cache_HL96s2*.npy logs/fast_disk_HL96s2.npy
if [ -f logs/done_q13_HL96s1 ] && [ -f logs/done_q13_HL96s2 ]; then
  $PY ens_concat.py HL96ENS C10e HL96s1 HL96s2 && ev HL96ENS
  $PY ens_concat.py HLALL96 HL5 HL5s1 HL5s2 HL6 HL7 HL7s1 HL7s2 C10e HL96s1 HL96s2 && ev HLALL96
  B=$(cat logs/current_best_cv.txt)
  for n in HL96ENS HLALL96; do c=$(cvof $n); if awk "BEGIN{exit !($c >= $B + 0.003)}"; then touch logs/pass_$n; log "$n $c 通過（門檻 $B + 0.003）"; else log "$n $c 沒通過（門檻 $B + 0.003）"; fi; done
fi
log "Q14_DONE"

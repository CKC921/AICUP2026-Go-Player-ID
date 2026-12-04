#!/bin/bash
# 11/24 07:55 競賽一 C22：HL128（四批、128 手）→ 單一評估 → 通過才組合
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q18.log; }
L="flock logs/ram.lock"; export TRUNK_EVAL_KG=1 FAST_RAM_GB=4
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
cvof() { $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_$1_wide.json'))['$1']['cv'])"; }
ev() { local name=$1; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${name}_wide.json $PY -u trunk_eval.py $name=logs/trunk_head_${name}_hm.npz > logs/trunk_eval_${name}_wide.log 2>&1; log "DONE $name：$(cvof $name)"; }
log "START HL128"
$L env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py attn --device cuda --memmap --cap 128 --moves 128 --d 256 --seed 0 --tag HL128 >> logs/pipe_q18_HL128.log 2>&1 && log "DONE HL128" || { log "FAIL HL128"; rm -f logs/trunk_moves_cache_HL128*.npy logs/fast_disk_HL128.npy; exit 1; }
rm -f logs/trunk_moves_cache_HL128*.npy logs/fast_disk_HL128.npy
ev HL128; c=$(cvof HL128)
if awk "BEGIN{exit !($c >= 0.8109 + 0.005)}"; then log "HL128 $c ≥ 0.8159 → 設定較好"
  $PY ens_concat.py HL96E9P128 C10e HL96s1 HL96s2 HL96s3 HL96s4 HL96s5 HL96s6 HL96s7 HL96s8 HL128
  env C20_BASE=HL96E9P128 $PY -u c21_build.py > logs/c22_build.log 2>&1
  n=C20HL96E9P128b0.1; ev $n; c2=$(cvof $n); B=$(cat logs/current_best_cv.txt)
  if awk "BEGIN{exit !($c2 >= $B + 0.003)}"; then touch logs/pass_C22; log "C22 $n $c2 通過（門檻 $B + 0.003）"; else log "C22 $n $c2 沒通過（門檻 $B + 0.003）"; fi
else log "HL128 $c 沒過 0.8159"; fi
log "Q18_DONE"

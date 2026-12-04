#!/bin/bash
# 11/23 07:30 C12 評估：HL96ENS、HLALL96（和當時最佳 + 0.003 比，都通過取較高）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/cpu_relay10.log; }
L="flock logs/ram.lock"; export TRUNK_EVAL_KG=1
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
cvof() { $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_$1_wide.json'))['$1']['cv'])"; }
ev() { local name=$1; log "START $name 評估"; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${name}_wide.json $PY -u trunk_eval.py $name=logs/trunk_head_${name}_hm.npz > logs/trunk_eval_${name}_wide.log 2>&1
  log "DONE $name：$(grep "+ $name " logs/trunk_eval_${name}_wide.log)"; }
while ! grep -q Q10_DONE logs/gpu_q10.log 2>/dev/null; do sleep 60; done
if [ -f logs/done_q10_HL96s2 ]; then
  $PY ens_concat.py HL96ENS C10e HL96s1 HL96s2 && ev HL96ENS
  $PY ens_concat.py HLALL96 HL5 HL5s1 HL5s2 HL6 HL7 HL7s1 HL7s2 C10e HL96s1 HL96s2 && ev HLALL96
  B=$(cat logs/current_best_cv.txt)
  for n in HL96ENS HLALL96; do c=$(cvof $n); if awk "BEGIN{exit !($c >= $B + 0.003)}"; then touch logs/pass_$n; log "$n $c 通過（門檻 $B + 0.003）"; else log "$n $c 沒通過（門檻 $B + 0.003）"; fi; done
fi
log "RELAY10_DONE"

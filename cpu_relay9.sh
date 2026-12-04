#!/bin/bash
# 11/23 02:10 CPU 評估接力 9（接手 cpu_relay8 的 C9）：HL7 → C9a HL7ENS、C9b HLALL → C11 HLP5（單一，門檻 HL5 0.8130 + 0.003）→ HLP5ENS、HLALLP
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/cpu_relay9.log; }
L="flock logs/ram.lock"
export TRUNK_EVAL_KG=1
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
wait_for() { while [ ! -f "$1" ]; do grep -q "Q9_DONE" logs/gpu_q9.log 2>/dev/null && [ ! -f "$1" ] && { log "等 $1：佇列已結束 → 跳過"; return 1; }; sleep 60; done; }
cvof() { $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_$1_wide.json'))['$1']['cv'])"; }
ev() { local name=$1; [ -f logs/trunk_eval_${name}_wide.json ] && return 0; log "START $name 評估"; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${name}_wide.json $PY -u trunk_eval.py $name=logs/trunk_head_${name}_hm.npz > logs/trunk_eval_${name}_wide.log 2>&1
  log "DONE $name：$(grep "+ $name " logs/trunk_eval_${name}_wide.log)"; }
vs_best() { local name=$1; local B=$(cat logs/current_best_cv.txt); local c=$(cvof $name)
  if awk "BEGIN{exit !($c >= $B + 0.003)}"; then touch logs/pass_$name; log "$name $c 通過（門檻 $B + 0.003）"; else log "$name $c 沒通過（門檻 $B + 0.003）"; fi; }
R8=$(cat logs/cpu_relay8.pid); while kill -0 $R8 2>/dev/null; do sleep 60; done
if wait_for logs/done_q9_HL7s2; then
  $PY ens_concat.py HL7ENS HL7 HL7s1 HL7s2 && ev HL7ENS
  $PY ens_concat.py HLALL HL5 HL5s1 HL5s2 HL6 HL7 HL7s1 HL7s2 && ev HLALL
  vs_best HL7ENS; vs_best HLALL
fi
if wait_for logs/done_q9_HLP5; then
  ev HLP5; c=$(cvof HLP5)
  if awk "BEGIN{exit !($c >= 0.8130 + 0.003)}"; then touch logs/pass_HLP5single; log "HLP5 單一 $c ≥ HL5 0.8130 + 0.003 → 再訓 seed"; else log "HLP5 單一 $c 沒過 HL5 0.8130 + 0.003"; fi
  touch logs/done_r9_HLP5
  if [ -f logs/pass_HLP5single ] && wait_for logs/done_q9_HLP5s2; then
    $PY ens_concat.py HLP5ENS HLP5 HLP5s1 HLP5s2 && ev HLP5ENS
    $PY ens_concat.py HLALLP HLP5 HLP5s1 HLP5s2 HL5 HL5s1 HL5s2 HL6 HL7 HL7s1 HL7s2 && ev HLALLP
    vs_best HLP5ENS; vs_best HLALLP
  fi
fi
touch logs/done_r9_HLP5
log "RELAY9_DONE"

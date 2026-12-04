#!/bin/bash
# 11/22 20:30 CPU 評估接力 7：等 cpu_relay6 → HL9 / HL10（C8 延伸）→ C9a（HLnENS）、C9b（HLALL）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/cpu_relay7.log; }
wait_for() { while [ ! -f "$1" ]; do grep -q "FAIL $2\|Q7_DONE" logs/gpu_q7.log 2>/dev/null && [ ! -f "$1" ] && { log "等 $1：$2 FAIL 或佇列結束 → 跳過"; return 1; }; sleep 60; done; }
L="flock logs/ram.lock"
export TRUNK_EVAL_KG=1
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
passcheck() { local name=$1 js=$2; local B=$(cat logs/current_best_cv.txt)
  if $PY -c "import json,sys; sys.exit(0 if json.load(open('$js'))['$name']['cv']>=$B+0.003 else 1)"; then
    touch logs/pass_$name; log "$name 通過（門檻 $B + 0.003）"
  else log "$name 沒通過（門檻 $B + 0.003）"; fi; }
ev() { local name=$1; log "START $name 評估"; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${name}_wide.json $PY -u trunk_eval.py $name=logs/trunk_head_${name}_hm.npz > logs/trunk_eval_${name}_wide.log 2>&1
  log "DONE $name：$(grep "+ $name " logs/trunk_eval_${name}_wide.log)"; }
R6=$(cat logs/cpu_relay6.pid); while kill -0 $R6 2>/dev/null; do sleep 60; done
for n in 9 10; do if wait_for logs/done_q7_HL$n HL$n; then ev HL$n; passcheck HL$n logs/trunk_eval_HL${n}_wide.json
  [ -f logs/pass_HL$n ] && $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_HL${n}_wide.json'))['HL$n']['cv'])" > logs/current_best_cv.txt; fi; done
while ! grep -q Q7_DONE logs/gpu_q7.log 2>/dev/null; do sleep 60; done
N=$(cat logs/c9_maxn.txt)
if [ -f logs/done_q7_HL${N}s2 ]; then
  $PY ens_concat.py HLnENS HL$N HL${N}s1 HL${N}s2 && ev HLnENS
  ALL="HL5 HL5s1 HL5s2"; for n in 6 7 8 9 10; do [ -f logs/trunk_head_HL${n}_hm.npz ] && [ "$n" -le "$N" ] && ALL="$ALL HL$n"; done; ALL="$ALL HL${N}s1 HL${N}s2"
  log "HLALL = $ALL"; $PY ens_concat.py HLALL $ALL && ev HLALL
  B=$(cat logs/current_best_cv.txt); passcheck HLnENS logs/trunk_eval_HLnENS_wide.json; passcheck HLALL logs/trunk_eval_HLALL_wide.json
fi
log "RELAY7_DONE"

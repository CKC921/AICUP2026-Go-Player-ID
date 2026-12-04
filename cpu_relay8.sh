#!/bin/bash
# 11/22 21:20 CPU 評估接力 8：HL6–HL10（通過更新 current_best_cv）→ C9a HLnENS、C9b HLALL（只寫 pass_*）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/cpu_relay8.log; }
wait_for() { while [ ! -f "$1" ]; do grep -q "Q8_DONE" logs/gpu_q8.log 2>/dev/null && [ ! -f "$1" ] && { log "等 $1：佇列已結束 → 跳過"; return 1; }; sleep 60; done; }
L="flock logs/ram.lock"
export TRUNK_EVAL_KG=1
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
passcheck() { local name=$1 js=$2; local B=$(cat logs/current_best_cv.txt)
  if $PY -c "import json,sys; sys.exit(0 if json.load(open('$js'))['$name']['cv']>=$B+0.003 else 1)"; then
    touch logs/pass_$name; log "$name 通過（門檻 $B + 0.003）"; return 0
  else log "$name 沒通過（門檻 $B + 0.003）"; return 1; fi; }
ev() { local name=$1; log "START $name 評估"; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${name}_wide.json $PY -u trunk_eval.py $name=logs/trunk_head_${name}_hm.npz > logs/trunk_eval_${name}_wide.log 2>&1
  log "DONE $name：$(grep "+ $name " logs/trunk_eval_${name}_wide.log)"; }
for n in 6 7 8 9 10; do
  if wait_for logs/done_q8_HL$n; then ev HL$n
    passcheck HL$n logs/trunk_eval_HL${n}_wide.json && $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_HL${n}_wide.json'))['HL$n']['cv'])" > logs/current_best_cv.txt
  fi
done
while ! grep -q Q8_DONE logs/gpu_q8.log 2>/dev/null; do sleep 60; done
N=$(cat logs/c9_maxn.txt)
if [ -f logs/done_q8_HL${N}s2 ]; then
  $PY ens_concat.py HLnENS HL$N HL${N}s1 HL${N}s2 && ev HLnENS
  ALL="HL5 HL5s1 HL5s2"; for n in 6 7 8 9 10; do [ -f logs/done_q8_HL$n ] && [ "$n" -le "$N" ] && ALL="$ALL HL$n"; done; ALL="$ALL HL${N}s1 HL${N}s2"
  log "HLALL = $ALL"; $PY ens_concat.py HLALL $ALL && ev HLALL
  passcheck HLnENS logs/trunk_eval_HLnENS_wide.json; passcheck HLALL logs/trunk_eval_HLALL_wide.json
fi
log "RELAY8_DONE"

#!/bin/bash
# 11/23 08:50 C13 評估：HLK5 單一（≥ HL5 0.8130 − 0.01）→ HLALLK（當時最好的串接組合 + HLK5 三個；門檻 current_best + 0.003）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/cpu_relay11.log; }
L="flock logs/ram.lock"; export TRUNK_EVAL_KG=1
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
cvof() { $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_$1_wide.json'))['$1']['cv'])"; }
ev() { local name=$1; log "START $name 評估"; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${name}_wide.json $PY -u trunk_eval.py $name=logs/trunk_head_${name}_hm.npz > logs/trunk_eval_${name}_wide.log 2>&1
  log "DONE $name：$(grep "+ $name " logs/trunk_eval_${name}_wide.log)"; }
while [ ! -f logs/done_q11_HLK5 ]; do grep -q "Q11_DONE" logs/gpu_q11.log 2>/dev/null && [ ! -f logs/done_q11_HLK5 ] && { log "HLK5 沒有 → 結束"; touch logs/done_r11_HLK5; exit 0; }; sleep 60; done
ev HLK5; c=$(cvof HLK5)
if awk "BEGIN{exit !($c >= 0.8130 - 0.01)}"; then touch logs/pass_HLK5single; log "HLK5 單一 $c ≥ 0.8030 → 再訓 seed"; else log "HLK5 單一 $c 沒過 0.8030"; fi
touch logs/done_r11_HLK5
if [ -f logs/pass_HLK5single ]; then
  while ! grep -q Q11_DONE logs/gpu_q11.log 2>/dev/null; do sleep 60; done
  # 其他 relay 還沒結束就等（才知道「當時最好的組合」）
  for r in cpu_relay9 cpu_relay10; do P=$(cat logs/$r.pid); while kill -0 $P 2>/dev/null; do sleep 60; done; done
  BASE="HL5 HL5s1 HL5s2 HL6 HL7 HL7s1 HL7s2"
  { [ -f logs/pass_HLALL96 ] || [ -f logs/pass_HL96ENS ]; } && BASE="$BASE C10e HL96s1 HL96s2"
  { [ -f logs/pass_HLALLP ] || [ -f logs/pass_HLP5ENS ]; } && BASE="$BASE HLP5 HLP5s1 HLP5s2"
  log "HLALLK = $BASE + HLK5 HLK5s1 HLK5s2"
  if [ -f logs/done_q11_HLK5s2 ]; then
    $PY ens_concat.py HLALLK $BASE HLK5 HLK5s1 HLK5s2 && ev HLALLK
    B=$(cat logs/current_best_cv.txt); c=$(cvof HLALLK)
    if awk "BEGIN{exit !($c >= $B + 0.003)}"; then touch logs/pass_HLALLK; log "HLALLK $c 通過（門檻 $B + 0.003）"; else log "HLALLK $c 沒通過（門檻 $B + 0.003）"; fi
  fi
fi
log "RELAY11_DONE"

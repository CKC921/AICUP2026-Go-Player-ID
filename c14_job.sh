#!/bin/bash
# 11/23 C14：等對手方抽取 → 嵌入 hm_o、t2_o → c14_build → 三個 β 放寬格點評估 → 最好的 ≥ current_best + 0.004 寫 pass_C14
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/c14_job.log; }
L="flock logs/ram.lock"; export TRUNK_EVAL_KG=1
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
P=$(cat logs/c14_opp.pid); while kill -0 $P 2>/dev/null; do sleep 30; done
[ -f logs/done_c14_opp ] || { log "FAIL 抽取"; exit 1; }
log "START 嵌入"; $L env TRUNK_LOCAL=1 HL_EMBED_CPU=1 $PY -u b10_embed.py hm_o t2_o > logs/c14_embed.log 2>&1 || { log "FAIL 嵌入"; exit 1; }
log "START build"; $L $PY -u c14_build.py > logs/c14_build.log 2>&1 || { log "FAIL build"; exit 1; }; log "$(head -1 logs/c14_build.log)"
best=0; bn=""
for b in 0.05 0.1 0.2; do n=C14b$b
  $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${n}_wide.json $PY -u trunk_eval.py $n=logs/trunk_head_${n}_hm.npz > logs/trunk_eval_${n}_wide.log 2>&1
  c=$($PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_${n}_wide.json'))['$n']['cv'])"); log "DONE $n：$c"
  awk "BEGIN{exit !($c > $best)}" && { best=$c; bn=$n; }
done
B=$(cat logs/current_best_cv.txt)
if awk "BEGIN{exit !($best >= $B + 0.004)}"; then echo $bn > logs/pass_C14; log "C14 最好 $bn $best 通過（門檻 $B + 0.004）"; else log "C14 最好 $bn $best 沒通過（門檻 $B + 0.004）"; fi
log "C14JOB_DONE"

#!/bin/bash
# 11/24 C20：等 gpu_q16 結束 → 不含等級的 HL 集成中放寬格點最高者（HL96ENS5、HL96X8、HLALLS、HLALLS96、HL96ENS）→ + √β·B23 等級（β 0.1/0.15/0.2）→ 最好的 ≥ 當時最佳 + 0.004
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/c20_job.log; }
L="flock logs/ram.lock"; export TRUNK_EVAL_KG=1
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
cvof() { $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_$1_wide.json'))['$1']['cv'])"; }
Q=$(cat logs/gpu_q16.pid); while kill -0 $Q 2>/dev/null; do sleep 60; done
base=""; bc=0
for n in HL96ENS HL96ENS5 HL96X8 HLALLS HLALLS96; do [ -f logs/trunk_eval_${n}_wide.json ] || continue; c=$(cvof $n); log "候選 $n $c"; awk "BEGIN{exit !($c > $bc)}" && { base=$n; bc=$c; }; done
log "C20 底 = $base（$bc）"
env C20_BASE=$base $PY -u c20_build.py > logs/c20_build.log 2>&1 || { log "FAIL build"; exit 1; }
best=0; bn=""
for b in 0.1 0.15 0.2; do n=C20${base}b$b
  $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${n}_wide.json $PY -u trunk_eval.py $n=logs/trunk_head_${n}_hm.npz > logs/trunk_eval_${n}_wide.log 2>&1
  c=$(cvof $n); log "$n $c"; awk "BEGIN{exit !($c > $best)}" && { best=$c; bn=$n; }
done
B=$(cat logs/current_best_cv.txt)
if awk "BEGIN{exit !($best >= $B + 0.004)}"; then echo $bn > logs/pass_C20; log "C20 $bn $best 通過（門檻 $B + 0.004）"; else log "C20 最好 $bn $best 沒通過（門檻 $B + 0.004）"; fi
log "C20JOB_DONE"

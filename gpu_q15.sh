#!/bin/bash
# 11/24 01:25 競賽一 GPU 佇列 15：HL96s2 → HL96ENS / HLALL96 評估 → C17 seed（HL5s3、HL5s4、HL7s3）；16:00 後不開新訓練
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q15.log; }
L="flock logs/ram.lock"; export TRUNK_EVAL_KG=1 FAST_RAM_GB=3
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
late() { [ $(date +%Y%m%d%H) -ge 2026112416 ]; }
train() { local tag=$1; shift; [ -f logs/done_q15_$tag ] && return 0; late && { log "16:00 後不開 $tag"; return 1; }; log "START $tag"
  if $L env TRUNK_LOCAL=1 "$@" --tag $tag >> logs/pipe_q15_$tag.log 2>&1; then touch logs/done_q15_$tag; log "DONE $tag"; else log "FAIL $tag"; fi
  rm -f logs/trunk_moves_cache_$tag*.npy logs/fast_disk_$tag.npy; }
cvof() { $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_$1_wide.json'))['$1']['cv'])"; }
ev() { local name=$1; log "START $name 評估"; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${name}_wide.json $PY -u trunk_eval.py $name=logs/trunk_head_${name}_hm.npz > logs/trunk_eval_${name}_wide.log 2>&1; log "DONE $name：$(cvof $name)"; }
H="attn --device cuda --memmap --d 256"
train HL96s2 env TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py $H --cap 96 --moves 96 --seed 2
if [ -f logs/done_q15_HL96s2 ]; then
  cp logs/done_q15_HL96s2 logs/done_q13_HL96s2
  $PY ens_concat.py HL96ENS C10e HL96s1 HL96s2 && ev HL96ENS
  $PY ens_concat.py HLALL96 HL5 HL5s1 HL5s2 HL6 HL7 HL7s1 HL7s2 C10e HL96s1 HL96s2 && ev HLALL96
  B=$(cat logs/current_best_cv.txt)
  for n in HL96ENS HLALL96; do c=$(cvof $n); if awk "BEGIN{exit !($c >= $B + 0.003)}"; then touch logs/pass_$n; log "$n $c 通過（門檻 $B + 0.003）"; else log "$n $c 沒通過（門檻 $B + 0.003）"; fi; done
fi
train HL5s3 env TRUNK_MAXSETS=5 $PY -u trunk_head_fast.py $H --cap 64 --moves 64 --seed 3
train HL5s4 env TRUNK_MAXSETS=5 $PY -u trunk_head_fast.py $H --cap 64 --moves 64 --seed 4
train HL7s3 env TRUNK_MAXSETS=7 $PY -u trunk_head_fast.py $H --cap 64 --moves 64 --seed 3
log "Q15_DONE"

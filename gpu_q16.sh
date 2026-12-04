#!/bin/bash
# 11/24 02:20 競賽一佇列 16：等 HL5s3（python 882460）→ HL96s3、HL96s4 → C18 評估 → HL5s4、HL7s3 → C17 評估；16:00 後不開新訓練
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q16.log; }
L="flock logs/ram.lock"; export TRUNK_EVAL_KG=1 FAST_RAM_GB=3
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
late() { [ $(date +%Y%m%d%H) -ge 2026112416 ]; }
train() { local tag=$1; shift; [ -f logs/done_q15_$tag ] && return 0; late && { log "16:00 後不開 $tag"; return 1; }; log "START $tag"
  if $L env TRUNK_LOCAL=1 "$@" --tag $tag >> logs/pipe_q15_$tag.log 2>&1; then touch logs/done_q15_$tag; log "DONE $tag"; else log "FAIL $tag"; fi
  rm -f logs/trunk_moves_cache_$tag*.npy logs/fast_disk_$tag.npy; }
cvof() { $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_$1_wide.json'))['$1']['cv'])"; }
ev() { local name=$1; log "START $name 評估"; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${name}_wide.json $PY -u trunk_eval.py $name=logs/trunk_head_${name}_hm.npz > logs/trunk_eval_${name}_wide.log 2>&1; log "DONE $name：$(cvof $name)"; }
pick() { local B=$(cat logs/current_best_cv.txt); local bn=""; local bc=0
  for n in "$@"; do c=$(cvof $n); log "$n $c（門檻 $B + 0.003）"; awk "BEGIN{exit !($c >= $B + 0.003 && $c > $bc)}" && { bn=$n; bc=$c; }; done
  [ -n "$bn" ] && { touch logs/pass_$bn; echo $bc > logs/current_best_cv.txt; log "$bn 通過 → current_best_cv = $bc"; }; }
while kill -0 882460 2>/dev/null; do sleep 30; done
[ -f logs/trunk_head_HL5s3_t2.npz ] && touch logs/done_q15_HL5s3 && log "HL5s3 完成"; rm -f logs/trunk_moves_cache_HL5s3*.npy logs/fast_disk_HL5s3.npy
H="attn --device cuda --memmap --d 256"
train HL96s3 env TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py $H --cap 96 --moves 96 --seed 3
train HL96s4 env TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py $H --cap 96 --moves 96 --seed 4
if [ -f logs/done_q15_HL96s3 ] && [ -f logs/done_q15_HL96s4 ]; then
  $PY ens_concat.py HL96ENS5 C10e HL96s1 HL96s2 HL96s3 HL96s4 && ev HL96ENS5
  $PY ens_concat.py HL96X8 C10e HL96s1 HL96s2 HL96s3 HL96s4 HL5 HL5s1 HL5s2 && ev HL96X8
  pick HL96ENS5 HL96X8
fi
train HL5s4 env TRUNK_MAXSETS=5 $PY -u trunk_head_fast.py $H --cap 64 --moves 64 --seed 4
train HL7s3 env TRUNK_MAXSETS=7 $PY -u trunk_head_fast.py $H --cap 64 --moves 64 --seed 3
if [ -f logs/done_q15_HL5s3 ] && [ -f logs/done_q15_HL5s4 ] && [ -f logs/done_q15_HL7s3 ]; then
  $PY ens_concat.py HLALLS HL5 HL5s1 HL5s2 HL5s3 HL5s4 HL6 HL7 HL7s1 HL7s2 HL7s3 && ev HLALLS
  $PY ens_concat.py HLALLS96 HL5 HL5s1 HL5s2 HL5s3 HL5s4 HL6 HL7 HL7s1 HL7s2 HL7s3 C10e HL96s1 HL96s2 && ev HLALLS96
  pick HLALLS HLALLS96
fi
log "Q16_DONE"

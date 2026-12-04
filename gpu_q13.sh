#!/bin/bash
# 11/23 16:55 競賽一佇列 13（和 B15 抽取同時，RAM 吃緊 → FAST_RAM_GB=1）：C15 → HL96s1、HL96s2 → 評估（C15 設定、HL96ENS、HLALL96）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q13.log; }
L="flock logs/ram.lock"; export FAST_RAM_GB=1 TRUNK_EVAL_KG=1
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
train() { local tag=$1; shift; [ -f logs/done_q13_$tag ] && return 0; log "START $tag"
  if $L env TRUNK_LOCAL=1 "$@" --tag $tag >> logs/pipe_q13_$tag.log 2>&1; then touch logs/done_q13_$tag; log "DONE $tag：$(grep 最佳模型 logs/pipe_q13_$tag.log)"; else log "FAIL $tag"; fi
  rm -f logs/trunk_moves_cache_$tag*.npy logs/fast_disk_$tag.npy; }
cvof() { $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_$1_wide.json'))['$1']['cv'])"; }
ev() { local name=$1; log "START $name 評估"; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${name}_wide.json $PY -u trunk_eval.py $name=logs/trunk_head_${name}_hm.npz > logs/trunk_eval_${name}_wide.log 2>&1; log "DONE $name：$(cvof $name)"; }
train C15 env TRUNK_TX=2 TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py attn --device cuda --memmap --cap 64 --moves 64 --d 256
if [ -f logs/done_q13_C15 ]; then ev C15; c=$(cvof C15); if awk "BEGIN{exit !($c >= 0.7997 + 0.005)}"; then touch logs/pass_C15cfg; log "C15 $c ≥ 0.8047 → 設定較好"; else log "C15 $c 沒過 0.8047"; fi; fi
for s in 1 2; do train HL96s$s env TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py attn --device cuda --memmap --cap 96 --moves 96 --d 256 --seed $s; done
if [ -f logs/done_q13_HL96s2 ] && [ -f logs/done_q13_HL96s1 ]; then
  $PY ens_concat.py HL96ENS C10e HL96s1 HL96s2 && ev HL96ENS
  $PY ens_concat.py HLALL96 HL5 HL5s1 HL5s2 HL6 HL7 HL7s1 HL7s2 C10e HL96s1 HL96s2 && ev HLALL96
  B=$(cat logs/current_best_cv.txt)
  for n in HL96ENS HLALL96; do c=$(cvof $n); if awk "BEGIN{exit !($c >= $B + 0.003)}"; then touch logs/pass_$n; log "$n $c 通過（門檻 $B + 0.003）"; else log "$n $c 沒通過（門檻 $B + 0.003）"; fi; done
fi
log "Q13_DONE"

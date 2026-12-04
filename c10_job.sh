#!/bin/bash
# 11/23 C10：HL head 超參數小掃描（四批）；訓練用 flock ram.lock 和 gpu_q8 排隊；評估依序做
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/c10_job.log; }
L="flock logs/ram.lock"
export FAST_RAM_GB=2
B=$(cat logs/b10_job.pid); while kill -0 $B 2>/dev/null; do sleep 60; done
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
run() { local tag=$1; shift; [ -f logs/done_c10_$tag ] && return 0; log "START $tag"
  if $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py attn --device cuda --memmap "$@" --tag $tag >> logs/pipe_c10_$tag.log 2>&1; then
    rm -f logs/trunk_moves_cache_$tag*.npy logs/fast_disk_$tag.npy
    $L env TRUNK_EVAL_KG=1 $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${tag}_wide.json $PY -u trunk_eval.py $tag=logs/trunk_head_${tag}_hm.npz > logs/trunk_eval_${tag}_wide.log 2>&1
    touch logs/done_c10_$tag; log "DONE $tag：$(grep "+ $tag " logs/trunk_eval_${tag}_wide.log)"
  else rm -f logs/trunk_moves_cache_$tag*.npy logs/fast_disk_$tag.npy; log "FAIL $tag"; fi; }
run C10a --cap 64 --moves 64 --d 384
run C10b --cap 64 --moves 64 --d 512
run C10c --cap 64 --moves 64 --d 256 --epochs 100
run C10d --cap 64 --moves 64 --d 256 --margin 0.3
run C10e --cap 96 --moves 96 --d 256
log "C10_DONE"

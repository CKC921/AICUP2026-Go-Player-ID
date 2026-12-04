#!/bin/bash
# 11/24 10:50 等 HL128s1（1036460）→ C22b 評估 → C23 HL128x5（五批 128 手 30 epoch）→ 組合評估
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q20.log; }
L="flock logs/ram.lock"; export TRUNK_EVAL_KG=1 FAST_RAM_GB=4
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
cvof() { $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_$1_wide.json'))['$1']['cv'])"; }
ev() { local name=$1; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${name}_wide.json $PY -u trunk_eval.py $name=logs/trunk_head_${name}_hm.npz > logs/trunk_eval_${name}_wide.log 2>&1; log "DONE $name：$(cvof $name)"; }
B96="C10e HL96s1 HL96s2 HL96s3 HL96s4 HL96s5 HL96s6 HL96s7 HL96s8"
combo() { local nm=$1; shift; $PY ens_concat.py $nm "$@" && env C20_BASE=$nm $PY -u c21_build.py > logs/${nm}_build.log 2>&1 && ev C20${nm}b0.1; }
pass() { local n=$1; local c=$(cvof $n); local B=$(cat logs/current_best_cv.txt); if awk "BEGIN{exit !($c >= $B + 0.003)}"; then echo $n > logs/pass_$n; echo $c > logs/current_best_cv.txt; log "$n $c 通過（門檻 $B + 0.003）"; else log "$n $c 沒通過（門檻 $B + 0.003）"; fi; }
while kill -0 1036460 2>/dev/null; do sleep 30; done; rm -f logs/trunk_moves_cache_HL128s1*.npy logs/fast_disk_HL128s1.npy
[ -f logs/trunk_head_HL128s1_t2.npz ] && { combo C22b $B96 HL128 HL128s1; pass C20C22bb0.1; }
log "START HL128x5"
$L env TRUNK_LOCAL=1 TRUNK_MAXSETS=5 $PY -u trunk_head_fast.py attn --device cuda --memmap --cap 128 --moves 128 --d 256 --seed 0 --epochs 30 --tag HL128x5 >> logs/pipe_q20_HL128x5.log 2>&1 && log "DONE HL128x5" || log "FAIL HL128x5"
rm -f logs/trunk_moves_cache_HL128x5*.npy logs/fast_disk_HL128x5.npy
if [ -f logs/trunk_head_HL128x5_t2.npz ]; then ev HL128x5; log "HL128x5 單一 $(cvof HL128x5)（門檻 0.8242）"
  X=""; [ -f logs/trunk_head_HL128s1_t2.npz ] && X=HL128s1
  combo C23 $B96 HL128 $X HL128x5; pass C20C23b0.1
fi
log "Q20_DONE"

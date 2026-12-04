#!/bin/bash
# 11/24 10:10 C22 續：HL128s1 → C22b →（13:30 前）HL128s2 → C22c
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q19.log; }
L="flock logs/ram.lock"; export TRUNK_EVAL_KG=1 FAST_RAM_GB=4
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
cvof() { $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_$1_wide.json'))['$1']['cv'])"; }
ev() { local name=$1; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${name}_wide.json $PY -u trunk_eval.py $name=logs/trunk_head_${name}_hm.npz > logs/trunk_eval_${name}_wide.log 2>&1; log "DONE $name：$(cvof $name)"; }
B96="C10e HL96s1 HL96s2 HL96s3 HL96s4 HL96s5 HL96s6 HL96s7 HL96s8"
tr128() { log "START HL128s$1"; $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py attn --device cuda --memmap --cap 128 --moves 128 --d 256 --seed $1 --tag HL128s$1 >> logs/pipe_q19_HL128s$1.log 2>&1 && log "DONE HL128s$1" || log "FAIL HL128s$1"; rm -f logs/trunk_moves_cache_HL128s$1*.npy logs/fast_disk_HL128s$1.npy; }
combo() { local nm=$1; shift; $PY ens_concat.py $nm $B96 "$@" && env C20_BASE=$nm $PY -u c21_build.py > logs/${nm}_build.log 2>&1 && ev C20${nm}b0.1; }
tr128 1
best=""; bc=0
if [ -f logs/trunk_head_HL128s1_t2.npz ]; then combo C22b HL128 HL128s1; c=$(cvof C20C22bb0.1); best=C20C22bb0.1; bc=$c; fi
if [ $(date +%Y%m%d%H%M) -lt 202611241330 ] && [ -f logs/trunk_head_HL128s1_t2.npz ]; then
  tr128 2
  if [ -f logs/trunk_head_HL128s2_t2.npz ]; then combo C22c HL128 HL128s1 HL128s2; c=$(cvof C20C22cb0.1); awk "BEGIN{exit !($c > $bc)}" && { best=C20C22cb0.1; bc=$c; }; fi
else log "13:30 後不訓 HL128s2"; fi
B=$(cat logs/current_best_cv.txt)
if [ -n "$best" ] && awk "BEGIN{exit !($bc >= $B + 0.003)}"; then echo $best > logs/pass_C22b; echo $bc > logs/current_best_cv.txt; log "$best $bc 通過（門檻 $B + 0.003）"; else log "最好 $best $bc 沒通過（門檻 $B + 0.003）"; fi
log "Q19_DONE"

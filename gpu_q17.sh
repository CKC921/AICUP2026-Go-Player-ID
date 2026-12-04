#!/bin/bash
# 11/24 05:10 競賽一 C21：HL96s5–s8 → HL96ENS9 + √0.1·B23 等級 → 門檻 current_best + 0.003
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q17.log; }
L="flock logs/ram.lock"; export TRUNK_EVAL_KG=1 FAST_RAM_GB=4
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
cvof() { $PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_$1_wide.json'))['$1']['cv'])"; }
for s in 5 6 7 8; do
  [ $(date +%Y%m%d%H) -ge 2026112414 ] && { log "14:00 後不再開新 seed"; break; }
  log "START HL96s$s"
  $L env TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py attn --device cuda --memmap --cap 96 --moves 96 --d 256 --seed $s --tag HL96s$s >> logs/pipe_q17_HL96s$s.log 2>&1 && log "DONE HL96s$s" || log "FAIL HL96s$s"
  rm -f logs/trunk_moves_cache_HL96s$s*.npy logs/fast_disk_HL96s$s.npy
done
T="C10e HL96s1 HL96s2 HL96s3 HL96s4"; for s in 5 6 7 8; do [ -f logs/trunk_head_HL96s${s}_t2.npz ] && T="$T HL96s$s"; done
log "HL96ENS9 = $T"; $PY ens_concat.py HL96ENS9 $T
sed -e "s/BETAS = (0.1, 0.15, 0.2)/BETAS = (0.1,)/" c20_build.py > c21_build.py
env C20_BASE=HL96ENS9 $PY -u c21_build.py > logs/c21_build.log 2>&1
n=C20HL96ENS9b0.1; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${n}_wide.json $PY -u trunk_eval.py $n=logs/trunk_head_${n}_hm.npz > logs/trunk_eval_${n}_wide.log 2>&1
c=$(cvof $n); B=$(cat logs/current_best_cv.txt)
if awk "BEGIN{exit !($c >= $B + 0.003)}"; then touch logs/pass_C21; log "C21 $n $c 通過（門檻 $B + 0.003）"; else log "C21 $n $c 沒通過（門檻 $B + 0.003）"; fi
log "Q17_DONE"

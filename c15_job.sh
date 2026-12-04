#!/bin/bash
# 11/23 C15：Transformer head（四批、64 手、seed 0）→ 放寬格點評估（門檻 HL64 0.7997 + 0.005）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/c15_job.log; }
L="flock logs/ram.lock"; export TRUNK_EVAL_KG=1
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
log "START C15"
if $L env TRUNK_TX=2 TRUNK_LOCAL=1 TRUNK_MAXSETS=4 $PY -u trunk_head_fast.py attn --device cuda --memmap --cap 64 --moves 64 --d 256 --tag C15 >> logs/pipe_c15.log 2>&1; then
  rm -f logs/trunk_moves_cache_C15*.npy logs/fast_disk_C15.npy; log "DONE C15 訓練：$(grep 最佳模型 logs/pipe_c15.log)"
  $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_C15_wide.json $PY -u trunk_eval.py C15=logs/trunk_head_C15_hm.npz > logs/trunk_eval_C15_wide.log 2>&1
  c=$($PY -c "import json; print('%.4f' % json.load(open('logs/trunk_eval_C15_wide.json'))['C15']['cv'])")
  if awk "BEGIN{exit !($c >= 0.7997 + 0.005)}"; then touch logs/pass_C15cfg; log "C15 $c ≥ 0.8047 → 設定較好"; else log "C15 $c 沒過 0.8047"; fi
else rm -f logs/trunk_moves_cache_C15*.npy logs/fast_disk_C15.npy; log "FAIL C15"; fi
log "C15JOB_DONE"

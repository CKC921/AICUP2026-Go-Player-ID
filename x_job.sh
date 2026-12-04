#!/bin/bash
# 起床前備用（11/19 06:20，GPU 空檔）：第五批訓練玩家 → H2e64（五批、每盤 64 手、d=256）→ 混合模擬 + KataGo → ≥ TD_H2d64 +0.003 才做提交檔（不上傳）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_PROCS=6
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/x_job.log; }
step() { local n=$1; shift; [ -f logs/done_xjob_$n ] && { log "SKIP $n"; return 0; }; log "START $n"
  if "$@" >> logs/pipe_xjob_$n.log 2>&1; then touch logs/done_xjob_$n; log "DONE $n"; return 0; fi; log "FAIL $n"; return 1; }
REF=$($PY -c "import json; print(json.load(open('logs/trunk_eval_H2d64_kg.json'))['H2d64+L7607c-32']['cv'])")
step trainpl5 $PY kg_trunk.py trainpl5 || exit 1
step H2e64 $PY -u trunk_head.py attn --tag H2e64 --device cuda --memmap --cap 64 --moves 64 --d 256 && rm -f logs/trunk_moves_cache_H2e64.npy
TRUNK_EVAL_KG=1 step eval_H2e64 nice -n 19 $PY trunk_eval.py H2e64=logs/trunk_head_H2e64_hm.npz
CV=$($PY -c "import json; print(json.load(open('logs/trunk_eval_H2e64_kg.json'))['H2e64+L7607c-32']['cv'])" 2>/dev/null)
log "H2e64 + L7607c-32 + KataGo：$CV（TD_H2d64 $REF）"
if [ -n "$CV" ] && $PY -c "import sys; sys.exit(0 if $CV >= $REF + 0.003 else 1)"; then
  step sub_H2e64 nice -n 19 $PY trunk_submit4.py H2e64 logs/trunk_eval_H2e64_kg.json submission_player_TD_H2e64.csv && log "TARGET_UPDATE submission_player_TD_H2e64.csv"
else
  log "H2e64 沒有比 TD_H2d64 多 +0.003，不更新"
fi
log "X_JOB_DONE"

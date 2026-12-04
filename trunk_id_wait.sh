#!/bin/bash
# 等 trunk_job（PID）整個結束（避免和補算測試題同時吃記憶體），再跑主幹特徵認人檢查（CPU）
cd /home/kai/aicup2026/AICup-2026-Tutorial
while kill -0 "$1" 2>/dev/null; do sleep 30; done
if [ -f logs/done_kg_trunk ]; then
  echo "[$(date '+%m/%d %H:%M')] START trunk_id_check"
  OMP_NUM_THREADS=6 FP_PROCS=6 nice -n 19 /home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python -u trunk_id_check.py > logs/pipe_trunk_id_check.log 2>&1 \
    && echo "[$(date '+%m/%d %H:%M')] DONE trunk_id_check" || echo "[$(date '+%m/%d %H:%M')] FAIL trunk_id_check"
else
  echo "[$(date '+%m/%d %H:%M')] 略過 trunk_id_check（主幹特徵沒有抽完）"
fi

#!/bin/bash
# 11/19 12:00（Kai）：競賽二 R1c（五批資料）訓練 + late fusion 評估，結果只記錄（評估方式修好前不用來決定）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/y_job.log; }
log "START R1c"
$PY -u trunk_rank_head.py --tag R1c --sets 5 --device cuda --memmap --threads 4 > logs/pipe_yjob_R1c.log 2>&1 && log "DONE R1c" || { log "FAIL R1c"; exit 1; }
nice -n 19 $PY kg_rank_head_late.py R1c > logs/pipe_yjob_late_R1c.log 2>&1 && log "DONE late_R1c" || log "FAIL late_R1c"
log "Y_JOB_DONE"

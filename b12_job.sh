#!/bin/bash
# 11/23 B12：等 HL7s2（gpu_q9）→ HLALL 嵌入（CPU）→ b12_eval → b12_cv
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/b12_job.log; }
while [ ! -f logs/done_q9_HL7s2 ]; do grep -q "FAIL HL7s2\|Q9_DONE" logs/gpu_q9.log 2>/dev/null && [ ! -f logs/done_q9_HL7s2 ] && { log "HL7s2 沒有 → 結束"; exit 1; }; sleep 60; done
log "START 嵌入"; flock logs/ram.lock env TRUNK_LOCAL=1 HL_EMBED_CPU=1 $PY -u b12_embed.py holdout_t holdout_o test_t test_o train8k_o trainref > logs/b12_embed.log 2>&1 || { log "FAIL 嵌入"; exit 1; }
log "START b12_eval"; flock logs/ram.lock $PY -u b12_eval.py > logs/b12_eval.log 2>&1 || { log "FAIL b12_eval"; exit 1; }
log "START b12_cv"; flock logs/ram.lock $PY -u b12_cv.py > logs/b12_cv.log 2>&1 || { log "FAIL b12_cv"; exit 1; }
log "DONE：$(head -2 logs/b12_cv.log | tr '\n' ' ')"; log "B12JOB_DONE"

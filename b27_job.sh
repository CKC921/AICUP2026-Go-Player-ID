#!/bin/bash
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/b27_job.log; }
log "START 嵌入"; env TRUNK_LOCAL=1 HL_EMBED_CPU=1 $PY -u b12_embed.py trainopp1 trainopp2 trainopp3 > logs/b27_embed.log 2>&1 || { log "FAIL 嵌入"; exit 1; }
log "START eval"; $PY -u b27_eval.py > logs/b27_eval.log 2>&1 && $PY -u b17_cv.py B27 > logs/b27_cv.log 2>&1 || { log "FAIL eval"; exit 1; }
log "DONE：$(head -2 logs/b27_cv.log | tr '\n' ' ')"; log "B27JOB_DONE"

#!/bin/bash
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/b26_job.log; }
log "START 嵌入"
env B13_TAGS=HL5,HL5s1,HL5s2,HL6,HL7,HL7s1,HL7s2,C10e,HL96s1,HL96s2 B13_PREFIX=b26 TRUNK_LOCAL=1 HL_EMBED_CPU=1 $PY -u b13_embed.py holdout_o test_o train8k_o trainref > logs/b26_embed.log 2>&1 || { log "FAIL 嵌入"; exit 1; }
sed -e "s#'logs/b12_emb_#'logs/b26_emb_#g; s#rank_head_B23_#rank_head_B26_#g; s#logs/b23_eval.json#logs/b26_eval.json#; s#GAMMAS = (0.0, 0.5, 1.0)#GAMMAS = (1.0,)#" b23_eval.py > b26_eval.py
log "START eval"; $PY -u b26_eval.py > logs/b26_eval.log 2>&1 && $PY -u b17_cv.py B26 > logs/b26_cv.log 2>&1 || { log "FAIL eval"; exit 1; }
log "DONE：$(head -2 logs/b26_cv.log | tr '\n' ' ')"; log "B26JOB_DONE"

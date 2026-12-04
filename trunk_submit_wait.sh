#!/bin/bash
# 等 (a) test2 兩池主幹特徵抽完 → trunk_submit.py cnn；再等 D 的 d_final 完成 → trunk_submit.py d（都不上傳）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/trunk_submit_wait.log; }
while [ ! -f logs/done_trunk2_test2pools ]; do sleep 30; done
log "START trunk_submit cnn"
nice -n 19 $PY trunk_submit.py cnn >> logs/pipe_trunk_submit_cnn.log 2>&1 && log "DONE trunk_submit cnn" || log "FAIL trunk_submit cnn"
while [ ! -f logs/d_final.json ]; do sleep 60; done
log "START trunk_submit d"
nice -n 19 $PY trunk_submit.py d >> logs/pipe_trunk_submit_d.log 2>&1 && log "DONE trunk_submit d" || log "FAIL trunk_submit d"

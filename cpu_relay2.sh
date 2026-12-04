#!/bin/bash
# 11/22 CPU 評估接力 2：B9（等 gpu_q3 抽完對手方落子點）；CF-L 結果由 gpu_q3 自己判斷；結束時讓 Claude 醒來
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/cpu_relay2.log; }
while [ ! -f logs/done_q3_loc_ranktest_opp ]; do grep -q FAIL logs/gpu_q3.log 2>/dev/null && { log "GPU FAIL"; exit 1; }; sleep 60; done
log "START B9"; $PY -u kg_rlm.py > logs/kg_rlm.log 2>&1; log "DONE B9：$(grep -E '→|一致' logs/kg_rlm.log | tr '\n' ' ')"
log "RELAY2_DONE"

#!/bin/bash
cd /home/kai/aicup2026/AICup-2026-Tutorial
while [ ! -f logs/done_trunk2_trainpl ] || [ ! -f logs/done_job3_trunk_mixed ]; do sleep 30; done
echo "[$(date '+%m/%d %H:%M')] START trunk_mixed_check" >> logs/trunk_mixed_wait.log
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 19 /home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python trunk_mixed_check.py > logs/pipe_trunk_mixed_check.log 2>&1 \
  && echo "[$(date '+%m/%d %H:%M')] DONE trunk_mixed_check" >> logs/trunk_mixed_wait.log \
  || echo "[$(date '+%m/%d %H:%M')] FAIL trunk_mixed_check" >> logs/trunk_mixed_wait.log

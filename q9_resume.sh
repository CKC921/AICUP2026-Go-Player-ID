#!/bin/bash
cd /home/kai/aicup2026/AICup-2026-Tutorial
while [ ! -f logs/done_b13_HLID6 ] && ! grep -q "FAIL HLID6" logs/b13_job.log 2>/dev/null; do sleep 30; done
kill -CONT $(cat logs/gpu_q9.pid); echo "[$(date '+%m/%d %H:%M')] HLID6 訓練結束 → 恢復 gpu_q9（kill -CONT）" >> logs/gpu_q9.log

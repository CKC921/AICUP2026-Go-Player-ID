#!/bin/bash
cd /home/kai/aicup2026/AICup-2026-Tutorial
while ! { [ -f logs/done_q9_HLP5 ] || grep -q "FAIL HLP5\|Q9_DONE" logs/gpu_q9.log; } || ! grep -q "Q10_DONE" logs/gpu_q10.log 2>/dev/null; do sleep 30; done
kill -CONT $(cat logs/gpu_q11.pid); echo "[$(date '+%m/%d %H:%M')] HLP5、HL96 訓練結束 → 恢復 gpu_q11（kill -CONT）" >> logs/gpu_q11.log

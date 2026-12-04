#!/bin/bash
# 11/20 夜間 1：第一批訓練資料「對手那一方」主幹特徵（8,000 盤，約 20 分）
cd /home/kai/aicup2026/AICup-2026-Tutorial
echo "[$(date '+%m/%d %H:%M')] START train8k_opp_moves" >> logs/night20.log
TRUNK_PROCS=6 /home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python kg_trunk.py train8k_opp_moves > logs/pipe_n1_train8k_opp.log 2>&1 \
  && { touch logs/done_n1_train8k_opp; echo "[$(date '+%m/%d %H:%M')] DONE train8k_opp_moves" >> logs/night20.log; } \
  || echo "[$(date '+%m/%d %H:%M')] FAIL train8k_opp_moves" >> logs/night20.log

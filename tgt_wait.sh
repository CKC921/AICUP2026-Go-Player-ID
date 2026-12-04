#!/bin/bash
# D 補完 + d_final_mixed（產生 logs/kg_test2pools_logp.npz）→ 目標版本 H2b + L7607c-32 + KataGo 過濾（不上傳）
cd /home/kai/aicup2026/AICup-2026-Tutorial
while [ ! -f logs/done_qjob_d_final_mixed ]; do sleep 30; done
echo "[$(date '+%m/%d %H:%M')] START 目標版本 TD_H2b" >> logs/tgt_wait.log
if nice -n 19 /home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python trunk_submit4.py H2b logs/trunk_eval_H2b_H1b_kg.json submission_player_TD_H2b.csv > logs/pipe_trunk_submit4_H2b.log 2>&1; then
  echo "[$(date '+%m/%d %H:%M')] TARGET_READY submission_player_TD_H2b.csv" >> logs/tgt_wait.log
else
  echo "[$(date '+%m/%d %H:%M')] FAIL 目標版本" >> logs/tgt_wait.log
fi

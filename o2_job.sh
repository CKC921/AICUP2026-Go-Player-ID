#!/bin/bash
# 對手 kNN 等級評估（Kai 11/19：holdout、測試題對手是訓練玩家的比例都 ≥ 20% 且相差 ≤ 10 個百分點才做；不做提交檔）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_PROCS=6
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/o2_job.log; }
OJ=$(cat logs/o_job.pid)
while kill -0 $OJ 2>/dev/null; do sleep 60; done
[ -f logs/rank_oppoverlap.json ] || { log "FAIL 沒有 rank_oppoverlap.json"; exit 1; }
if $PY -c "
import json,sys
r=json.load(open('logs/rank_oppoverlap.json')); a=r['holdout 的對手']['frac']; b=r['測試題的對手（全部）']['frac']
print('holdout 對手 %.2f、測試題對手 %.2f' % (a,b)); sys.exit(0 if a>=0.2 and b>=0.2 and abs(a-b)<=0.1 else 1)" >> logs/o2_job.log; then
  log "條件符合 → 補抽第一批訓練的對手一方（8,000 盤，約 20 分）→ kNN 評估"
  log "START train8k_opp_moves"; $PY kg_trunk.py train8k_opp_moves >> logs/pipe_o2job_train8k_opp.log 2>&1 && log "DONE train8k_opp_moves" || { log "FAIL train8k_opp_moves"; exit 1; }
  log "START oppknn"; nice -n 19 $PY kg_oppknn.py > logs/pipe_kg_oppknn.log 2>&1 && log "DONE oppknn" || log "FAIL oppknn"
else
  log "條件不符（比例不到 20% 或兩邊差太多）→ 只回報比例，不做評估"
fi
log "O2_JOB_DONE"

#!/bin/bash
# 競賽二依玩家抽樣模擬題（Kai 11/20 同意，約 6.3 小時）：KataGo 目標 → 對手 → 主幹特徵 → R1x（排除模擬玩家）→ 評估
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_PROCS=6
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/act_job.log; }
step() { local n=$1; shift; [ -f logs/done_act_$n ] && { log "SKIP $n"; return 0; }; log "START $n"
  if "$@" >> logs/pipe_act_$n.log 2>&1; then touch logs/done_act_$n; log "DONE $n"; return 0; fi; log "FAIL $n"; return 1; }
step kg_target $PY -u kg_rank.py actsim || exit 1
step kg_opp $PY -u kg_rank.py actsim_opp || exit 1
step trunk $PY kg_trunk.py actsim_moves || exit 1
RANK_EXCLUDE=rank-packed/kg_actsim_games.csv step R1x $PY -u trunk_rank_head.py --tag R1x --sets 4 --device cuda --memmap --threads 4 || exit 1
step eval nice -n 19 $PY kg_actsim_eval.py
log "ACT_JOB_DONE"

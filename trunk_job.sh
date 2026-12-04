#!/bin/bash
# 11/18 10:15：主幹特徵實驗（和 D 共用 GPU）：抽特徵 → 判斷 → 通過才補算測試題 → kg6 + 格式檢查
# 完成標記和 day6 共用（day6 看到 done_kg_trunk / done_kg_trunk_decide 會跳過）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export OMP_NUM_THREADS=6 TRUNK_PROCS=6
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
run() {
  local name=$1; shift
  if [ -f logs/done_$name ]; then log "SKIP $name（已完成）"; return 0; fi
  for try in 1 2; do
    log "START $name（第 $try 次）"
    if "$@" >> logs/pipe_$name.log 2>&1; then touch logs/done_$name; log "DONE $name"; return 0; fi
    log "FAIL $name（第 $try 次：$(tail -2 logs/pipe_$name.log | tr '\n' ' ' | cut -c1-200)）"
    sleep 30
  done
  log "GIVEUP $name"; return 1
}
run kg_trunk $PY -u kg_trunk.py run || exit 1
log "START kg_trunk_decide"
if nice -n 19 $PY -u kg_trunk.py decide >> logs/pipe_kg_trunk_decide.log 2>&1; then
  touch logs/done_kg_trunk_decide
  log "主幹特徵：採用（$(grep 判斷 logs/pipe_kg_trunk_decide.log | tail -1)）"
  run kg_trunk_test $PY -u kg_trunk.py test && \
    run kg6t bash -c "nice -n 19 $PY -u kg_trunk.py kg6 && $PY validate_submission.py rank submission_rank_kg6.csv | tee logs/kg6_validate.txt | grep -q PASS"
else
  touch logs/done_kg_trunk_decide
  log "主幹特徵：不採用（$(grep 判斷 logs/pipe_kg_trunk_decide.log | tail -1)）"
fi
log "TRUNK_JOB_DONE"

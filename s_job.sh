#!/bin/bash
# 競賽二等級 head（Kai 11/18 20:10）：等第三批抽完（logs/done_rjob_trainpl3）→ holdout 補每手向量 → R1 訓練 → late fusion 評估
# → 通過才抽競賽二測試題每手向量 → R1 推論 → kg6（不上傳）。和 H2c 同時跑：抽取 4 程序、訓練 2 執行緒
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/s_job.log; }
step() {
  local n=$1; shift
  [ -f logs/done_sjob_$n ] && { log "SKIP $n"; return 0; }
  log "START $n"
  if "$@" >> logs/pipe_sjob_$n.log 2>&1; then touch logs/done_sjob_$n; log "DONE $n"; return 0; fi
  log "FAIL $n"; return 1
}
RJ=$(cat logs/r_job.pid)
while [ ! -f logs/done_rjob_trainpl3 ]; do kill -0 $RJ 2>/dev/null || { log "r_job 結束但沒有第三批 → 照樣開始"; break; }; sleep 60; done
TRUNK_PROCS=4 step holdout_rest $PY kg_trunk.py holdout_rest || exit 1
step R1 $PY -u trunk_rank_head.py --tag R1 --device cuda --memmap --threads 2 || exit 1
step late_R1 nice -n 19 $PY kg_rank_head_late.py R1 || exit 1
if $PY -c "import json,sys; sys.exit(0 if json.load(open('logs/rank_head_late_R1.json'))['pass'] else 1)"; then
  log "R1 late fusion 通過 → 抽競賽二測試題"
  TRUNK_PROCS=4 step ranktest $PY kg_trunk.py ranktest_moves && step R1_infer $PY -u trunk_rank_head.py --tag R1 --device cuda --infer --threads 2 \
    && step kg6 nice -n 19 $PY kg6_head.py R1 && log "KG6_READY submission_rank_kg6.csv（validate 見 logs/submission_rank_kg6_validate.txt）"
else
  log "R1 late fusion 沒通過 → 競賽二等級 head 到此為止"
fi
log "S_JOB_DONE"

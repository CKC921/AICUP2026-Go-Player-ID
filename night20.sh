#!/bin/bash
# 11/20 夜間（Kai 01:45）：1 競賽二對手 kNN → 2 競賽一對手重複現象（存在才抽特徵 + 評估）→ 3 原測試集主幹特徵。都不上傳。log：logs/night20.log
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_PROCS=6
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/night20.log; }
guard() {   # guard 名稱 指令…：可用 RAM < 3 GB 就停掉這一步
  local n=$1; shift
  log "START $n"
  "$@" > logs/pipe_night20_$n.log 2>&1 &
  local P=$!
  while kill -0 $P 2>/dev/null; do a=$(free -m | awk '/Mem:/{print $7}'); [ "$a" -lt 3000 ] && { log "RAM ${a}MB < 3GB，停掉 $n"; kill $P; }; sleep 5; done
  if wait $P; then log "DONE $n"; return 0; else log "FAIL $n"; return 1; fi
}
while kill -0 7855 2>/dev/null; do sleep 30; done
# 1. 競賽二：對手 kNN
if [ -f logs/done_n1_train8k_opp ]; then guard oppknn nice -n 19 $PY kg_oppknn.py; else log "FAIL 沒有第一批對手特徵，跳過 oppknn"; fi
# 2. 競賽一：對手重複現象
guard opp_repeat nice -n 19 $PY opp_repeat_check.py
if [ -f logs/opp_repeat_check.json ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('logs/opp_repeat_check.json'))['exists'] else 1)"; then
  log "對手重複現象存在 → 抽混合 holdout 新棋局 / test2 兩池的對手一方"
  guard mixed_new_opp $PY kg_trunk.py mixed_new_opp_moves && guard test2pools_opp $PY kg_trunk.py test2pools_opp_moves \
    && guard opp_emb $PY opp_emb_build.py && guard eval_opp nice -n 19 $PY trunk_eval_opp.py
else
  log "對手重複現象不存在（或檢查失敗）→ 跳過第 2 項"
fi
# 3. 原測試集
guard origsim $PY kg_trunk.py origsim_moves && guard origtest $PY kg_trunk.py origtest_moves && guard orig_eval nice -n 19 $PY orig_eval.py
log "NIGHT20_DONE（GPU 之後不開新方向）"

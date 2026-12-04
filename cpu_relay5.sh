#!/bin/bash
# 11/22 19:00 CPU 評估接力 5：HL5ENS（C7）→ HL6 / HL7 / HL8（C8）；通過寫 logs/pass_<名稱> 並更新 current_best_cv（之後的比較用新最佳）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/cpu_relay5.log; }
wait_for() { while [ ! -f "$1" ]; do grep -q "FAIL $2\|Q6_DONE" logs/gpu_q6.log 2>/dev/null && [ ! -f "$1" ] && { log "等 $1：$2 FAIL 或佇列結束 → 跳過"; return 1; }; sleep 60; done; }
L="flock logs/ram.lock"
export TRUNK_EVAL_KG=1
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
passcheck() { local name=$1 js=$2; local B=$(cat logs/current_best_cv.txt)
  if $PY -c "import json,sys; sys.exit(0 if json.load(open('$js'))['$name']['cv']>=$B+0.003 else 1)"; then
    touch logs/pass_$name; $PY -c "import json; print('%.4f' % json.load(open('$js'))['$name']['cv'])" > logs/current_best_cv.txt
    log "$name 通過（門檻 $B + 0.003）→ current_best_cv = $(cat logs/current_best_cv.txt)"
  else log "$name 沒通過（門檻 $B + 0.003）"; fi; }
ev() { local name=$1; log "START $name 評估"; $L env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_${name}_wide.json $PY -u trunk_eval.py $name=logs/trunk_head_${name}_hm.npz > logs/trunk_eval_${name}_wide.log 2>&1
  log "DONE $name：$(grep "+ $name " logs/trunk_eval_${name}_wide.log)"; passcheck $name logs/trunk_eval_${name}_wide.json; }
if wait_for logs/done_q6_HL5s2 HL5s; then
  $PY - <<'PY'
import numpy as np
for suf in ('hm', 't2'):
    zs = [np.load('logs/trunk_head_%s_%s.npz' % (t, suf), allow_pickle=True) for t in ('HL5', 'HL5s1', 'HL5s2')]
    ids = list(zs[0]['ids']); E = 0
    for z in zs:
        d = dict(zip(z['ids'], z['emb'])); V = np.stack([d[k] for k in ids]); E = E + V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    np.savez('logs/trunk_head_HL5ENS_%s.npz' % suf, ids=np.array(ids, dtype=object), emb=E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9))
PY
  ev HL5ENS
fi
for n in 6 7 8; do wait_for logs/done_q6_HL$n HL$n && ev HL$n; done
log "RELAY5_DONE"

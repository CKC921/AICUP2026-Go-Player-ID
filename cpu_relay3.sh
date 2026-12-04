#!/bin/bash
# 11/22 12:40 CPU 評估接力 3（取代 cpu_relay、cpu_relay2）：HL5 → HL64f（一致性條件 4）→ HLENS → CFL → B9；通過寫 logs/pass_<名稱>
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/cpu_relay3.log; }
wait_for() { while [ ! -f "$1" ]; do grep -q "FAIL $2" logs/gpu_q4.log logs/gpu_q2.log 2>/dev/null && { log "等 $1：GPU 步驟 $2 FAIL → 跳過"; return 1; }; sleep 60; done; }
export TRUNK_EVAL_KG=1
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
passcheck() { local name=$1 js=$2; local B=$(cat logs/current_best_cv.txt)
  if $PY -c "import json,sys; sys.exit(0 if json.load(open('$js'))['$name']['cv']>=$B+0.003 else 1)"; then touch logs/pass_$name; log "$name 通過（門檻 $B + 0.003）"; else log "$name 沒通過（門檻 $B + 0.003）"; fi; }
if wait_for logs/done_q2_HL5 HL5; then
  log "START HL5 評估"; env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_HL5_wide.json $PY -u trunk_eval.py HL5=logs/trunk_head_HL5_hm.npz > logs/trunk_eval_HL5_wide.log 2>&1
  log "DONE HL5：$(grep '+ HL5 ' logs/trunk_eval_HL5_wide.log)"; passcheck HL5 logs/trunk_eval_HL5_wide.json
fi
if wait_for logs/done_q4_HL64f HL64f; then
  log "START HL64f 評估（一致性條件 4：和 HL64 0.7997 差 ≤ 0.003）"; env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_HL64f_wide.json $PY -u trunk_eval.py HL64f=logs/trunk_head_HL64f_hm.npz > logs/trunk_eval_HL64f_wide.log 2>&1
  log "DONE HL64f：$(grep '+ HL64f ' logs/trunk_eval_HL64f_wide.log)"
fi
if wait_for logs/done_q4_HLs2 HLs2; then
  $PY - <<'PY'
import numpy as np
for suf in ('hm', 't2'):
    zs = [np.load('logs/trunk_head_%s_%s.npz' % (t, suf), allow_pickle=True) for t in ('HL64', 'HLs1', 'HLs2')]
    ids = list(zs[0]['ids']); E = 0
    for z in zs:
        d = dict(zip(z['ids'], z['emb'])); V = np.stack([d[k] for k in ids]); E = E + V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    np.savez('logs/trunk_head_HLENS_%s.npz' % suf, ids=np.array(ids, dtype=object), emb=E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9))
PY
  log "START HLENS 評估"; env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_HLENS_wide.json $PY -u trunk_eval.py HLENS=logs/trunk_head_HLENS_hm.npz > logs/trunk_eval_HLENS_wide.log 2>&1
  log "DONE HLENS：$(grep '+ HLENS ' logs/trunk_eval_HLENS_wide.log)"; passcheck HLENS logs/trunk_eval_HLENS_wide.json
fi
if wait_for logs/done_q4_CFL3 CFL; then
  log "START CFL 評估"; env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_CFL_wide.json $PY -u trunk_eval.py HL64=logs/trunk_head_HL64_hm.npz 'CFL=logs/trunk_head_CFL{s}_hm.npz' > logs/trunk_eval_CFL_wide.log 2>&1
  log "DONE CFL：$(grep '+ CFL ' logs/trunk_eval_CFL_wide.log)"; passcheck CFL logs/trunk_eval_CFL_wide.json
fi
touch logs/done_r3_evalCFL
if wait_for logs/done_q4_loc_ranktest_opp loc_; then
  log "START B9"; $PY -u kg_rlm.py > logs/kg_rlm.log 2>&1; log "DONE B9：$(grep -E '→|一致' logs/kg_rlm.log | tr '\n' ' ')"
fi
log "RELAY3_DONE"

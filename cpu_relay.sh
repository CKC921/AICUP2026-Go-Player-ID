#!/bin/bash
# 11/22 CPU 評估接力：依 gpu_q2 的完成標記自動評估；有「通過」或全部完成就結束（讓 Claude 醒來處理）
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/cpu_relay.log; }
wait_for() { while [ ! -f "$1" ]; do grep -q "FAIL" logs/gpu_q2.log 2>/dev/null && { log "GPU 有 FAIL，結束"; exit 1; }; sleep 60; done; }
export TRUNK_EVAL_KG=1
WIDE="TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 TRUNK_EVAL_W0=1"
if [ ! -f logs/done_relay_RL ]; then
  wait_for logs/done_q2_RL
  log "START RL 評估"; $PY -u kg_rl_eval.py RL > logs/kg_rl_eval_RL.log 2>&1; touch logs/done_relay_RL
  log "DONE RL 評估：$(grep -E '^RL：|→' logs/kg_rl_eval_RL.log | head -2 | tr '\n' ' ')"
  grep -q '"pass": true' logs/kg_rl_eval_RL.json && { log "RL 通過 → 結束"; exit 0; }
fi
if [ ! -f logs/done_relay_orig3 ]; then
  wait_for logs/done_q2_loc_origtest   # 等原測試集抽完（抽取時 RAM 吃緊）
  log "START hl_embed 檢查"; $PY -u hl_embed.py > logs/hl_embed_check.log 2>&1; log "$(tail -1 logs/hl_embed_check.log)"
  med=$(grep -o '中位數 [0-9.]*' logs/hl_embed_check.log | awk '{print $2}')
  if awk "BEGIN{exit !($med >= 0.99)}"; then
    log "START orig_eval3"; $PY -u orig_eval3.py > logs/orig_eval3.log 2>&1; log "DONE orig_eval3：$(tail -1 logs/orig_eval3.log)"
  else log "hl_embed 一致性不足（$med）→ 不做 orig_eval3"; fi
  touch logs/done_relay_orig3
  grep -q '"pass": true' logs/orig_eval3.json 2>/dev/null && { log "orig_eval3 通過 → 結束"; exit 0; }
fi
if [ ! -f logs/done_relay_HL5 ]; then
  wait_for logs/done_q2_HL5
  log "START HL5 評估"; env $WIDE TRUNK_EVAL_OUT=logs/trunk_eval_HL5_wide.json $PY -u trunk_eval.py HL5=logs/trunk_head_HL5_hm.npz > logs/trunk_eval_HL5_wide.log 2>&1
  touch logs/done_relay_HL5; log "DONE HL5：$(grep '+ HL5 ' logs/trunk_eval_HL5_wide.log)"
  $PY -c "import json,sys; sys.exit(0 if json.load(open('logs/trunk_eval_HL5_wide.json'))['HL5']['cv']>=0.8027 else 1)" && { log "HL5 通過 → 結束"; exit 0; }
fi
if [ ! -f logs/done_relay_HLENS ]; then
  wait_for logs/done_q2_HLs2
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
  touch logs/done_relay_HLENS; log "DONE HLENS：$(grep '+ HLENS ' logs/trunk_eval_HLENS_wide.log)"
fi
log "RELAY_DONE"

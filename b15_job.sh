#!/bin/bash
# 11/23 B15：look A（第 1–3 批對手方抽完）→ 嵌入 → b15_eval A；look B（全部抽完或 11/24 08:00）→ 嵌入其餘 → b15_eval B
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/b15_job.log; }
L="flock logs/ram.lock"
emb() { local todo=""; for n in "$@"; do [ -f logs/done_trainopp$n ] && [ ! -f logs/b10_emb_trainopp$n.npz ] && todo="$todo trainopp$n"; done
  [ -n "$todo" ] && { log "嵌入$todo"; $L env TRUNK_LOCAL=1 HL_EMBED_CPU=1 $PY -u b10_embed.py $todo >> logs/b15_embed.log 2>&1 || log "FAIL 嵌入"; }; }
while [ ! -f logs/b15_lookA_ready ]; do grep -q "Q12_DONE" logs/gpu_q12.log 2>/dev/null && break; sleep 60; done
emb 1 2 3; log "START look A"; $L $PY -u b15_eval.py A > logs/b15_eval_A.log 2>&1 || log "FAIL look A"; log "look A：$(grep '交叉驗證\|→' logs/b15_eval_A.log | tr '\n' ' ')"
while ! grep -q "Q12_DONE" logs/gpu_q12.log 2>/dev/null && [ $(date +%Y%m%d%H) -lt 2026112408 ]; do emb 4 5 6 7; sleep 120; done
emb 4 5 6 7; log "START look B"; $L $PY -u b15_eval.py B > logs/b15_eval_B.log 2>&1 || log "FAIL look B"; log "look B：$(grep '交叉驗證\|→' logs/b15_eval_B.log | tr '\n' ' ')"
log "B15JOB_DONE"

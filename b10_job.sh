#!/bin/bash
# 11/23 B10：等 HL6 訓練結束（GPU 記憶體釋放）→ 補抽第一批 8,000 盤對手方（全域 + 落子點）→ 嵌入 train8k_o
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/b10_job.log; }
while [ ! -f logs/done_q8_HL6 ] && ! grep -q "FAIL HL6" logs/gpu_q8.log; do sleep 30; done
log "START train8k_opp 抽取"
for t in 1 2 3; do env TRUNK_PROCS=4 $PY -u kg_trunk_both.py train8k_opp >> logs/pipe_b10_train8k_opp.log 2>&1 && break; log "抽取失敗第 $t 次，等 2 分鐘"; sleep 120; done
[ -f logs/done_trunk_train8kB_opp ] || { log "FAIL 抽取"; exit 1; }
log "DONE 抽取"
E=$(cat logs/b10_embed.pid); while kill -0 $E 2>/dev/null; do sleep 30; done
TRUNK_LOCAL=1 HL_EMBED_CPU=1 $PY -u b10_embed.py train8k_o >> logs/b10_embed2.log 2>&1 && log "DONE 嵌入 train8k_o" || log "FAIL 嵌入"
log "B10JOB_DONE"

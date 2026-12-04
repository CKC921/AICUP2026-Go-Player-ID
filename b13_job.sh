#!/bin/bash
# 11/23 09:40 B13：HLID6 訓練（GPU，和 C11 抽取同時）→ 嵌入（CPU）→ 認人評估（第 7 批）→ B13 證據 → 交叉驗證
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/b13_job.log; }
L="flock logs/ram.lock"
if [ ! -f logs/done_b13_HLID6 ]; then
  log "START HLID6"
  if $L env FAST_RAM_GB=5 TRUNK_LOCAL=1 TRUNK_MAXSETS=6 TRUNK_VALFRAC=0.01 $PY -u trunk_head_fast.py attn --device cuda --memmap --cap 64 --moves 64 --d 256 --tag HLID6 >> logs/pipe_b13_HLID6.log 2>&1; then touch logs/done_b13_HLID6; log "DONE HLID6"; else log "FAIL HLID6"; exit 1; fi
  rm -f logs/trunk_moves_cache_HLID6*.npy logs/fast_disk_HLID6.npy
fi
log "START 嵌入"
$L env B13_TAGS=HLID6 B13_PREFIX=b13 TRUNK_LOCAL=1 HL_EMBED_CPU=1 $PY -u b13_embed.py holdout_o test_o train8k_o holdout_t test_t trainref > logs/b13_embed.log 2>&1 || { log "FAIL 嵌入"; exit 1; }
log "START 認人評估 + B13"; $L $PY -u b13_eval.py > logs/b13_eval.log 2>&1 || { log "FAIL b13_eval"; exit 1; }
log "DONE：$(grep '→\|認對率' logs/b13_eval.log | tr '\n' ' ')"
log "B13JOB_DONE"

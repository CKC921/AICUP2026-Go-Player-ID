#!/bin/bash
# 11/24 C27：等 gpu_q20 結束 → HL96x5（五批 96 手 30 epoch）；20:00 後不開
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/gpu_q22.log; }
Q=$(cat logs/gpu_q20.pid); while kill -0 $Q 2>/dev/null; do sleep 60; done
[ $(date +%Y%m%d%H) -ge 2026112420 ] && { log "20:00 後不開"; exit 0; }
log "START HL96x5"
flock logs/ram.lock env FAST_RAM_GB=4 TRUNK_LOCAL=1 TRUNK_MAXSETS=5 $PY -u trunk_head_fast.py attn --device cuda --memmap --cap 96 --moves 96 --d 256 --seed 0 --epochs 30 --tag HL96x5 >> logs/pipe_q22_HL96x5.log 2>&1 && log "DONE HL96x5" || log "FAIL HL96x5"
rm -f logs/trunk_moves_cache_HL96x5*.npy logs/fast_disk_HL96x5.npy
log "Q22_DONE"

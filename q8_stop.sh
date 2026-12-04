#!/bin/bash
# 11/23 02:15：gpu_q8 開始 ext8 時停掉它（含 ext8 python，可續跑）；cpu_relay8 評估完 HL7 後停掉
cd /home/kai/aicup2026/AICup-2026-Tutorial
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/q8_stop.log; }
Q8=$(cat logs/gpu_q8.pid); R8=$(cat logs/cpu_relay8.pid)
while kill -0 $Q8 2>/dev/null; do
  if grep -q "START ext8" logs/gpu_q8.log; then
    kids=$(ps -eo pid=,ppid= | awk -v q=$Q8 '$2==q{print $1}')
    kill $Q8; for k in $kids; do kill $k; done; log "停掉 gpu_q8（$Q8）與子程序 $kids"; touch logs/q8_stopped_at_ext8
    echo "[$(date '+%m/%d %H:%M')] 照 11/23 02:10 排程調整停在 ext8（由 q8_stop.sh）" >> logs/gpu_q8.log; break
  fi
  grep -q "Q8_DONE" logs/gpu_q8.log && break; sleep 20; done
while kill -0 $R8 2>/dev/null; do
  if grep -q "HL7 沒通過\|HL7 通過" logs/cpu_relay8.log; then kill $R8; log "停掉 cpu_relay8（$R8）"; echo "[$(date '+%m/%d %H:%M')] 停掉（由 q8_stop.sh；C9 改由 cpu_relay9）" >> logs/cpu_relay8.log; break; fi
  grep -q "跳過" logs/cpu_relay8.log && { kill $R8; log "停掉 cpu_relay8（HL7 被跳過）"; break; }
  sleep 30; done
log "Q8STOP_DONE"

#!/bin/bash
# 獨立的狀態記錄：不依賴監看工具。用法：pipeline_status.sh <接力腳本 PID> <接力 log> <輸出 status log>
PID=$1; PLOG=$2; OUT=$3
cd ~/aicup2026/AICup-2026-Tutorial
last=""; i=0
echo "[$(date '+%m/%d %H:%M')] 開始記錄（接力腳本 PID $PID）" >> "$OUT"
while kill -0 "$PID" 2>/dev/null; do
  cur=$(grep -E "START|DONE|FAIL|SKIP|GIVEUP|增益|略過" "$PLOG" | tail -1)
  if [ "$cur" != "$last" ]; then echo "[$(date '+%m/%d %H:%M')] 步驟變化：$cur" >> "$OUT"; last=$cur; fi
  mem=$(free -m | awk '/Mem:/{print $3}')
  [ "$mem" -gt 11000 ] && echo "[$(date '+%m/%d %H:%M')] WARN 記憶體已用 ${mem} MB" >> "$OUT"
  if [ $((i % 20)) -eq 0 ]; then
    step=$(echo "$last" | grep -oE "(START|DONE) [a-zA-Z0-9_]+" | awk '{print $2}')
    prog=$(grep -v -i warn logs/pipe_${step}.log 2>/dev/null | grep -E "盤|step|Epoch" | tail -1)
    echo "[$(date '+%m/%d %H:%M')] 狀態：${step:-?} | ${prog:-（尚無進度）} | 記憶體 ${mem} MB" >> "$OUT"
  fi
  i=$((i+1)); sleep 30
done
echo "[$(date '+%m/%d %H:%M')] 接力腳本 $PID 已結束；最後：$(tail -1 "$PLOG")" >> "$OUT"

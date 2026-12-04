#!/bin/bash
# 11/21 GPU 依序：候選池微調（H2d64 輸入）→ [通過才] test2 兩池各自訓練 + 提交檔 → 落子點局部主幹特徵抽取 → HL64 訓練 + 評估
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_PROCS=6
export TRUNK_MAXSETS=4   # 和 H2d64 同樣四批
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/cf_job.log; }
step() {   # 完成標記 logs/done_cf_<名稱>；失敗重試一次
  local n=$1; shift
  [ -f logs/done_cf_$n ] && { log "SKIP $n"; return 0; }
  for t in 1 2; do
    log "START $n（第 $t 次）"
    if "$@" >> logs/pipe_cf_$n.log 2>&1; then touch logs/done_cf_$n; log "DONE $n"; return 0; fi
    log "FAIL $n（第 $t 次）"
  done
  log "GIVEUP $n"; return 1
}
HEAD="attn --device cuda --memmap --cap 64 --moves 64 --d 256"
for s in 0 1 2 3; do
  step CF$s $PY -u trunk_head.py $HEAD --tag CF$s --cand-sim $s; rm -f logs/trunk_moves_cache_CF$s.npy
done
step eval env TRUNK_EVAL_KG=1 $PY -u trunk_eval.py H2d64=logs/trunk_head_H2d64_hm.npz 'CF=logs/trunk_head_CF{s}_hm.npz'
$PY -c "
import json; r=json.load(open('logs/trunk_eval_H2d64_CF_kg.json'))
a,b=r['H2d64+L7607c-32']['cv'],r['CF+L7607c-32']['cv']; ok=b-a>=0.003
print('H2d64+L %.4f  CF+L %.4f  增益 %+.4f → %s'%(a,b,b-a,'通過' if ok else '沒通過'))
open('logs/cf_pass','w').write('1') if ok else None" >> logs/cf_job.log 2>&1
if [ -f logs/cf_pass ]; then
  step CFpub $PY -u trunk_head.py $HEAD --tag CFpub --cand-pool public; rm -f logs/trunk_moves_cache_CFpub.npy
  step CFpriv $PY -u trunk_head.py $HEAD --tag CFpriv --cand-pool private; rm -f logs/trunk_moves_cache_CFpriv.npy
  step submit $PY -u cf_finalize.py CF CFpub CFpriv logs/trunk_eval_H2d64_CF_kg.json submission_player_TD_CF.csv
fi
log "CF_PART_DONE"
for m in trainpl trainpl2 trainpl3 trainpl4 holdout_mixed test2pools; do
  step loc_$m env TRUNK_LOCAL=1 $PY -u kg_trunk.py $m
done
step HL64 env TRUNK_LOCAL=1 $PY -u trunk_head.py $HEAD --tag HL64; rm -f logs/trunk_moves_cache_HL64.npy
step evalHL env TRUNK_EVAL_KG=1 $PY -u trunk_eval.py H2d64=logs/trunk_head_H2d64_hm.npz HL64=logs/trunk_head_HL64_hm.npz
log "CF_JOB_DONE"

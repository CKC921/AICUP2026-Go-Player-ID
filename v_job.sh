#!/bin/bash
# 起床前備用（Kai 11/19 01:30）：等 r_job（H2c → 第四批 → H2d → M2）結束 →
# 1. 用最新一輪挑到的 head 大小、全部批次，換 seed 1/2/3 再訓練 attention head → 和原本的組合（HENS）→ 混合模擬 + KataGo 評估
#    → 比目前最好的目標版本 ≥ +0.003 才做 submission_player_TD_HENS.csv
# 2. 競賽二 R1b（全部批次重訓等級 head）→ late fusion（同樣規則）→ 通過才抽競賽二測試題 → kg6
# 都不上傳。log：logs/v_job.log
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_PROCS=6
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/v_job.log; }
step() {
  local n=$1; shift
  [ -f logs/done_vjob_$n ] && { log "SKIP $n"; return 0; }
  log "START $n"
  if "$@" >> logs/pipe_vjob_$n.log 2>&1; then touch logs/done_vjob_$n; log "DONE $n"; return 0; fi
  log "FAIL $n"; return 1
}
RJ=$(cat logs/r_job.pid)
while kill -0 $RJ 2>/dev/null; do sleep 60; done
# 最新一輪挑到的 head（H2d 優先，沒有就 H2c）
W=$(grep -o '驗證挑到 [A-Za-z0-9_]*' logs/r_job.log | tail -1 | awk '{print $2}')
[ -z "$W" ] && { log "FAIL r_job 沒有挑到 head"; exit 1; }
D=${W##*_}
REF=$($PY -c "
import json,glob
c=[json.load(open(f))[k]['cv'] for f in glob.glob('logs/trunk_eval_*_kg.json') for k in json.load(open(f)) if k.endswith('+L7607c-32')]
print(max(c))")
log "用 $W（大小 $D）當基準；目前最好的目標版本 + KataGo 交叉驗證 $REF"
TAGS="$W"
for s in 1 2 3; do
  step HS$s $PY -u trunk_head.py attn --tag HS$s --seed $s --device cuda --memmap --d $D && rm -f logs/trunk_moves_cache_HS$s.npy && TAGS="$TAGS HS$s"
done
step ens $PY head_ens.py HENS $TAGS
TRUNK_EVAL_KG=1 step eval_HENS nice -n 19 $PY trunk_eval.py HENS=logs/trunk_head_HENS_hm.npz
CV=$($PY -c "import json; print(json.load(open('logs/trunk_eval_HENS_kg.json'))['HENS+L7607c-32']['cv'])")
log "HENS（$TAGS）+ L7607c-32 + KataGo：$CV（目前最好 $REF）"
if $PY -c "import sys; sys.exit(0 if $CV >= $REF + 0.003 else 1)"; then
  step sub_HENS nice -n 19 $PY trunk_submit4.py HENS logs/trunk_eval_HENS_kg.json submission_player_TD_HENS.csv \
    && log "TARGET_UPDATE submission_player_TD_HENS.csv（validate 見 logs/submission_player_TD_HENS_validate.txt）"
else
  log "HENS 沒有比目前最好的目標版本多 +0.003，不更新"
fi
# 2. 競賽二 R1b
step R1b $PY -u trunk_rank_head.py --tag R1b --sets 4 --device cuda --memmap --threads 4 && step late_R1b nice -n 19 $PY kg_rank_head_late.py R1b \
  && step rw_R1b nice -n 19 $PY kg_eval_reweight.py R1b
if [ -f logs/rank_head_late_R1b.json ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('logs/rank_head_late_R1b.json'))['pass'] else 1)"; then
  log "R1b late fusion 通過 → 抽競賽二測試題"
  step ranktest $PY kg_trunk.py ranktest_moves && step R1b_infer $PY -u trunk_rank_head.py --tag R1b --sets 4 --device cuda --infer --threads 4 \
    && step kg6 nice -n 19 $PY kg6_head.py R1b && log "KG6_READY submission_rank_kg6.csv"
else
  log "R1b late fusion 沒通過"
fi
log "V_JOB_DONE"

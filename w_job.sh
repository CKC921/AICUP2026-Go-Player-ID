#!/bin/bash
# 11/19 02:55 起（取代 r_job、v_job）：診斷顯示每盤 64 手比 96 手好（H2c64 0.7233 vs H2c 0.7136）
# 1. 目標版本 TD_H2c64（CPU）
# 2. H2d64：四批、每盤 64 手、d=256/384 驗證挑 → 混合模擬 + KataGo → ≥ 目前最好 +0.003 才做 TD 提交檔
# 3. M2（中後盤溫和版）→ emb_after
# 4. 備用：最新 head 大小、64 手、seed 1/2/3 → 組合 HENS → 評估 / 提交檔；競賽二 R1b（四批）→ late fusion → 通過才 kg6
# 都不上傳。log：logs/w_job.log
cd /home/kai/aicup2026/AICup-2026-Tutorial
PY=/home/kai/aicup2026/AICup-2026-Tutorial/.venv/bin/python
export TRUNK_PROCS=6
log() { echo "[$(date '+%m/%d %H:%M')] $*" >> logs/w_job.log; }
step() {
  local n=$1; shift
  [ -f logs/done_wjob_$n ] && { log "SKIP $n"; return 0; }
  log "START $n"
  if "$@" >> logs/pipe_wjob_$n.log 2>&1; then touch logs/done_wjob_$n; log "DONE $n"; return 0; fi
  log "FAIL $n"; return 1
}
REF=$($PY -c "import json; print(json.load(open('logs/trunk_eval_H2c64_kg.json'))['H2c64+L7607c-32']['cv'])")
step sub_H2c64 nice -n 19 $PY trunk_submit4.py H2c64 logs/trunk_eval_H2c64_kg.json submission_player_TD_H2c64.csv \
  && log "TARGET_UPDATE submission_player_TD_H2c64.csv（validate 見 logs/submission_player_TD_H2c64_validate.txt）"
H="--device cuda --memmap --cap 64 --moves 64"
step H2d64_256 $PY -u trunk_head.py attn --tag H2d64_256 $H --d 256 && rm -f logs/trunk_moves_cache_H2d64_256.npy
step H2d64_384 $PY -u trunk_head.py attn --tag H2d64_384 $H --d 384 && rm -f logs/trunk_moves_cache_H2d64_384.npy
W=$($PY -c "
import json,os
c=[(json.load(open('runs-trunk/%s_args.json'%t))['best_val_nn'],t) for t in ('H2d64_256','H2d64_384') if os.path.exists('runs-trunk/%s_args.json'%t)]
print(max(c)[1] if c else '')")
if [ -n "$W" ]; then
  log "H2d64 驗證挑到 $W"
  for suf in hm t2; do cp logs/trunk_head_${W}_$suf.npz logs/trunk_head_H2d64_$suf.npz; done
  TRUNK_EVAL_KG=1 step eval_H2d64 nice -n 19 $PY trunk_eval.py H2d64=logs/trunk_head_H2d64_hm.npz
  CV=$($PY -c "import json; print(json.load(open('logs/trunk_eval_H2d64_kg.json'))['H2d64+L7607c-32']['cv'])")
  log "H2d64 + L7607c-32 + KataGo：$CV（目前最好 $REF）"
  if $PY -c "import sys; sys.exit(0 if $CV >= $REF + 0.003 else 1)"; then
    step sub_H2d64 nice -n 19 $PY trunk_submit4.py H2d64 logs/trunk_eval_H2d64_kg.json submission_player_TD_H2d64.csv \
      && { log "TARGET_UPDATE submission_player_TD_H2d64.csv"; REF=$CV; }
  else
    log "H2d64 沒有比目前最好多 +0.003，不更新"
  fi
  D=${W##*_}
else
  log "FAIL H2d64 兩種大小都沒有結果"; D=256; W=H2c64
fi
step M2 $PY -u emb_train.py --tag M2 --seed 22 --device cuda --epochs 30 --clip 1.0 --lr 3e-4 --margin 0.2 --margin-warmup 6 \
  --seq seq-data/train_seq_full.npz --window 128 --start 128 --max-pos 256 --collapse-check 0.005 --best-on-collapse \
  && step emb_after_M2 nice -n 19 $PY -u emb_after.py M2
# 備用：多 seed
TAGS="$W"
for s in 1 2 3; do
  step HS$s $PY -u trunk_head.py attn --tag HS$s --seed $s $H --d $D && rm -f logs/trunk_moves_cache_HS$s.npy && TAGS="$TAGS HS$s"
done
step ens $PY head_ens.py HENS $TAGS
TRUNK_EVAL_KG=1 step eval_HENS nice -n 19 $PY trunk_eval.py HENS=logs/trunk_head_HENS_hm.npz
CV=$($PY -c "import json; print(json.load(open('logs/trunk_eval_HENS_kg.json'))['HENS+L7607c-32']['cv'])" 2>/dev/null)
log "HENS（$TAGS）+ L7607c-32 + KataGo：$CV（目前最好 $REF）"
if [ -n "$CV" ] && $PY -c "import sys; sys.exit(0 if $CV >= $REF + 0.003 else 1)"; then
  step sub_HENS nice -n 19 $PY trunk_submit4.py HENS logs/trunk_eval_HENS_kg.json submission_player_TD_HENS.csv && log "TARGET_UPDATE submission_player_TD_HENS.csv"
else
  log "HENS 沒有比目前最好多 +0.003，不更新"
fi
# 競賽二 R1b
step R1b $PY -u trunk_rank_head.py --tag R1b --sets 4 --device cuda --memmap --threads 4 && step late_R1b nice -n 19 $PY kg_rank_head_late.py R1b \
  && step rw_R1b nice -n 19 $PY kg_eval_reweight.py R1b
if [ -f logs/rank_head_late_R1b.json ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('logs/rank_head_late_R1b.json'))['pass'] else 1)"; then
  log "R1b late fusion 通過 → 抽競賽二測試題"
  step ranktest $PY kg_trunk.py ranktest_moves && step R1b_infer $PY -u trunk_rank_head.py --tag R1b --sets 4 --device cuda --infer --threads 4 \
    && step kg6 nice -n 19 $PY kg6_head.py R1b && log "KG6_READY submission_rank_kg6.csv"
else
  log "R1b late fusion 沒通過"
fi
log "W_JOB_DONE"

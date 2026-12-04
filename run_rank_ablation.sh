#!/bin/bash
# 競賽二 v2 快速比較：25% 訓練資料，改動逐項往上疊
set -e
cd ~/aicup2026/AICup-2026-Tutorial && source .venv/bin/activate
python -u rank_v2.py --tag E1_base   --frac 0.25
python -u rank_v2.py --tag E2_color  --frac 0.25 --color persp
python -u rank_v2.py --tag E3_cos_ls --frac 0.25 --color persp --sched cosine --ls 0.2
python -u rank_v2.py --tag E4_hd     --frac 0.25 --color persp --sched cosine --ls 0.2 --hd
echo ALL_DONE

"""競賽二 kg6：kg3（完全不動）+ λ · 等級 attention head（題目層級 log 機率平均後加權）。不上傳。
λ = holdout 上整體最好的值（logs/rank_head_late_<tag>.json 的交叉驗證只用來判斷要不要做）。
  python kg6_head.py R1   → submission_rank_kg6.csv + validate
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from kg_fusion import Fusion, kg_features
from kg_predict import LEVELS, load
from rank_v2 import expected_score_decision


def main(tag):
    lam = json.load(open('logs/rank_head_late_%s.json' % tag))['best_lambda']
    parts = [load('logs/kg_train8k.npz', 'rank-packed/kg_train_games.csv'),
             load('logs/kg_holdout.npz', 'rank-packed/kg_holdout_games.csv'),
             load('logs/kg_holdout_ext.npz', 'rank-packed/kg_holdout_ext_games.csv')]
    X = np.concatenate([p[0] for p in parts])
    y = pd.concat([p[1] for p in parts], ignore_index=True)['rank'].map(LEVELS.index).values
    fm = Fusion(use_cnn=False).fit(X, np.zeros((len(y), 0)), y)
    t = np.load('logs/kg_rank_test.npz', allow_pickle=True); o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
    oi = {k: i for i, k in enumerate(o['ids'])}; ii = [oi[k] for k in t['ids']]
    tX = kg_features(t['sums'] + o['sums'][ii], t['cnts'] + o['cnts'][ii]); tX[:, -3:] = np.log1p(t['cnts'])
    tg = fm.game_logp(tX, np.zeros((len(tX), 0)))
    hz = np.load('logs/rank_head_%s_test.npz' % tag, allow_pickle=True)
    H = dict(zip(hz['ids'], hz['logp']))
    qid = np.array([i.split('#')[0] for i in t['ids']])
    hl = np.stack([H.get(i, np.full(10, np.nan)) for i in t['ids']])
    print('kg6：λ=%g；測試題 %d 盤，等級 head 有值 %d 盤' % (lam, len(hl), np.isfinite(hl).all(1).sum()), flush=True)
    rows = []
    for split in ('public', 'private'):
        for q in pd.read_csv(f'tests/rank_prediction_test_{split}.csv', usecols=['question_id'])['question_id']:
            m = qid == q
            h = hl[m][np.isfinite(hl[m]).all(1)]
            M = tg[m].mean(0) + (lam * h.mean(0) if len(h) else 0)
            rows.append([q, LEVELS[expected_score_decision(M[None] * 4)[0]]])
    sub = pd.DataFrame(rows, columns=['question_id', 'pred_rank'])
    sub.to_csv('submission_rank_kg6.csv', index=False)
    k3 = pd.read_csv('submission_rank_kg3.csv')
    dd = sub['pred_rank'].map(LEVELS.index) - k3['pred_rank'].map(LEVELS.index)
    print('和 kg3 不同 %d / 800（往高 %d、往低 %d）' % ((dd != 0).sum(), (dd > 0).sum(), (dd < 0).sum()), flush=True)
    v = subprocess.run([sys.executable, 'validate_submission.py', 'rank', 'submission_rank_kg6.csv'], capture_output=True, text=True).stdout
    print(v, flush=True)
    open('logs/submission_rank_kg6_validate.txt', 'w').write(v)


if __name__ == '__main__':
    main(sys.argv[1])

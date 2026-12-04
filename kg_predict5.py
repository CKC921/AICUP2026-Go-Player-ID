"""競賽二 kg5：更多校正資料。預設 kg3 做法（只用目標訓練、測試用合併證據、手數只用目標、不加 bias、es_t4）。

  python kg_predict5.py target   # kg3 做法：訓練資料 = 所有有目標落子的棋（第一批 8,000 + 第二批 8,000 + holdout 6,000）
  python kg_predict5.py merged   # kg4 做法（對照用）：只用目標 + 對手都有的棋
輸出 submission_rank_kg5.csv（target）或 submission_rank_kg5m.csv（merged），並和 kg3 比較。
11/17 調查：測試題對手相對目標較弱 → kg4 做法在測試題上往低猜，Public 退步；預設用 kg3 做法。
"""
import os
import sys

import numpy as np
import pandas as pd

from kg_check_n import load
from kg_fusion import Fusion, kg_features
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def load_target(paths, csvs):
    T = {}
    for p in paths:
        d = np.load(p, allow_pickle=True)
        T.update({k: (s, c) for k, s, c in zip(d['ids'], d['sums'], d['cnts'])})
    g = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    g = g[g['key'].isin(T)].reset_index(drop=True)
    X = kg_features(np.stack([T[k][0] for k in g['key']]), np.stack([T[k][1] for k in g['key']]))
    return X, g['rank'].map({r: i for i, r in enumerate(LEVELS)}).values


def main(style='target'):
    if style == 'target':
        sets = [(['logs/kg_train8k.npz'], ['rank-packed/kg_train_games.csv']),
                (['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                 ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])]
        if os.path.exists('logs/kg_train8k_b.npz'):
            sets.append((['logs/kg_train8k_b.npz'], ['rank-packed/kg_train_b_games.csv']))
        parts = [load_target(*s) for s in sets]
        X = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
        out = 'submission_rank_kg5.csv'
    else:
        sets = [(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv']),
                (['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                 ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])]
        if os.path.exists('logs/kg_train8k_b_opp.npz'):
            sets.append((['logs/kg_train8k_b.npz'], ['logs/kg_train8k_b_opp.npz'], ['rank-packed/kg_train_b_games.csv']))
        parts = [load(*s) for s in sets]
        X = np.concatenate([p[1] for p in parts]); y = np.concatenate([p[2] for p in parts])
        out = 'submission_rank_kg5m.csv'
    print('做法 %s；校正模型訓練 %d 盤' % (style, len(y)), flush=True)
    fm = Fusion(use_cnn=False).fit(X, np.zeros((len(y), 0)), y)
    t = np.load('logs/kg_rank_test.npz', allow_pickle=True)
    o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
    oi = {k: i for i, k in enumerate(o['ids'])}
    ii = [oi[k] for k in t['ids']]
    tg = fm.game_logp(merged_feat(t['sums'], t['cnts'], o['sums'][ii], o['cnts'][ii]), np.zeros((len(t['ids']), 0)))
    qid = np.array([i.split('#')[0] for i in t['ids']])
    rows = []
    for split in ('public', 'private'):
        for q in pd.read_csv(f'tests/rank_prediction_test_{split}.csv', usecols=['question_id'])['question_id']:
            m = tg[qid == q].mean(0, keepdims=True)
            rows.append([q, LEVELS[expected_score_decision(m * 4)[0]]])
    sub = pd.DataFrame(rows, columns=['question_id', 'pred_rank'])
    sub.to_csv(out, index=False)
    print('寫出 %s（%d 列）預測分布 %s' % (out, len(sub), sub['pred_rank'].value_counts().reindex(LEVELS).fillna(0).astype(int).to_dict()))
    k3 = pd.read_csv('submission_rank_kg3.csv')
    n = pd.concat([pd.read_csv(f'tests/rank_prediction_test_{s}.csv', usecols=['question_id', 'num_games'])
                   for s in ('public', 'private')]).set_index('question_id')['num_games']
    d = sub['pred_rank'].map(LEVELS.index) - k3['pred_rank'].map(LEVELS.index)
    print('和 kg3 不同 %d / 800（往高 %d、往低 %d）；依盤數：%s' % (
        (d != 0).sum(), (d > 0).sum(), (d < 0).sum(),
        {k: int(((d != 0) & (sub['question_id'].map(n) == k)).sum()) for k in (5, 10, 15, 20)}))


if __name__ == '__main__':
    main(*sys.argv[1:])

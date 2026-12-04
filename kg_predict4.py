"""競賽二 kg4：校正模型改用「合併證據」（目標 + 對手落子；手數特徵只用目標）訓練。

訓練資料（目標 + 對手都有的才用）：
  訓練玩家第一批 8,000 盤（kg_train8k + kg_train8k_opp）
  holdout 6,000 盤（kg_holdout + kg_holdout_ext，對手 = kg_holdout_opp + kg_holdout_opp2）
  訓練玩家第二批 8,000 盤（kg_train8k_b + kg_train8k_b_opp，有的話）
先在訓練資料內部 5 次按玩家對半交叉驗證，比較 kg3 做法（只用目標訓練、測試用合併）與 kg4 做法；再產生提交檔。
  python kg_predict4.py [輸出檔，預設 submission_rank_kg4.csv]
"""
import os
import sys

import numpy as np
import pandas as pd

from kg_fusion import Fusion, kg_features, make_questions, q_scores
from rank_v2 import expected_score_decision

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def merged_feat(ts, tc, os_, oc):
    X = kg_features(ts + os_, tc + oc)
    X[:, -3:] = np.log1p(tc)        # 手數特徵只用目標
    return X


def load_pair(t_paths, o_paths, games_csvs):
    """回傳 (只用目標特徵, 合併特徵, 棋局表)；只保留目標與對手都有的棋局。"""
    T, O = {}, {}
    for p in t_paths:
        d = np.load(p, allow_pickle=True)
        T.update({k: (s, c) for k, s, c in zip(d['ids'], d['sums'], d['cnts'])})
    for p in o_paths:
        d = np.load(p, allow_pickle=True)
        O.update({k: (s, c) for k, s, c in zip(d['ids'], d['sums'], d['cnts'])})
    g = pd.concat([pd.read_csv(c) for c in games_csvs], ignore_index=True)
    g = g[g['key'].isin(T) & g['key'].isin(O)].reset_index(drop=True)
    ts = np.stack([T[k][0] for k in g['key']]); tc = np.stack([T[k][1] for k in g['key']])
    os_ = np.stack([O[k][0] for k in g['key']]); oc = np.stack([O[k][1] for k in g['key']])
    return kg_features(ts, tc), merged_feat(ts, tc, os_, oc), g


def main(out='submission_rank_kg4.csv'):
    sets = [(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv']),
            (['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
             ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])]
    if os.path.exists('logs/kg_train8k_b_opp.npz'):
        sets.append((['logs/kg_train8k_b.npz'], ['logs/kg_train8k_b_opp.npz'], ['rank-packed/kg_train_b_games.csv']))
    parts = [load_pair(*[[p for p in ps if os.path.exists(p)] for ps in s[:2]], s[2]) for s in sets]
    Xt = np.concatenate([p[0] for p in parts]); Xm = np.concatenate([p[1] for p in parts])
    g = pd.concat([p[2] for p in parts], ignore_index=True)
    y = g['rank'].map({r: i for i, r in enumerate(LEVELS)}).values
    z = np.zeros((len(y), 0))
    print('訓練資料（目標 + 對手都有）：%d 盤、%d 位玩家' % (len(y), g['player_id'].nunique()), flush=True)

    # 內部交叉驗證（評分一律用合併證據，不加 bias）
    pl = g['player_id'].values
    up = np.unique(pl)
    qs = make_questions(pl)
    res = {'kg3 做法（只用目標訓練）': [], 'kg4 做法（合併證據訓練）': []}
    for rep in range(5):
        half = set(np.random.default_rng(700 + rep).choice(up, len(up) // 2, replace=False))
        gf = np.array([p in half for p in pl]); qf = np.array([p in half for p, _ in qs])
        for name, Xtr in zip(res, (Xt, Xm)):
            sc = np.zeros(len(qs))
            for f in (True, False):
                fm = Fusion(use_cnn=False).fit(Xtr[gf == f], z[gf == f], y[gf == f])
                glp = fm.game_logp(Xm, z)
                te = [k for k, t in enumerate(qf) if t != f]
                s, _, _ = q_scores(glp, y, [qs[k] for k in te])
                sc[te] = s
            res[name].append(sc.mean())
    for k, v in res.items():
        print('  內部交叉驗證 %-20s %.4f（%s）' % (k, np.mean(v), ' '.join('%.3f' % x for x in v)), flush=True)

    # 最終模型：全部資料、合併證據訓練
    fm = Fusion(use_cnn=False).fit(Xm, z, y)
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
    d = sub['pred_rank'].map(LEVELS.index) - k3['pred_rank'].map(LEVELS.index)
    print('和 kg3 不同 %d / 800（差 1 級 %d、差 ≥2 級 %d）' % ((d != 0).sum(), (d.abs() == 1).sum(), (d.abs() >= 2).sum()))


if __name__ == '__main__':
    main(*sys.argv[1:])

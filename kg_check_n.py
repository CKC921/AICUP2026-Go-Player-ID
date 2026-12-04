"""競賽二：分盤數（5/10/15/20）比較 KataGo 校正模型的做法。kg4 退步的調查 + 之後新版本上傳前的把關。

校正模型只用「訓練玩家」的棋訓練（第一批 8,000；第二批有的話也加入），holdout 6,000 盤只用來評分：
  holdout 400 組（同玩家、同執色），其中 200 組有 20 盤 → 5/10/15/20 盤題（kg_fusion_n.questions）
做法：
  kg2：只用目標訓練、測試只用目標
  kg3：只用目標訓練、測試用合併證據（手數只用目標）
  kg4：合併證據訓練、測試用合併證據
全部不加 bias、es_t4。另外用「按玩家」bootstrap 估 kg4 − kg3 差距的不確定性。
  python kg_check_n.py          # kg2/kg3/kg4 做法比較
  python kg_check_n.py size     # kg3 做法：校正資料 8,000 vs 16,000（kg5 上傳前把關）
"""
import os

import numpy as np
import pandas as pd

from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision, rank_score

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def load(t_paths, o_paths, csvs):
    T, O = {}, {}
    for p in t_paths:
        d = np.load(p, allow_pickle=True)
        T.update({k: (s, c) for k, s, c in zip(d['ids'], d['sums'], d['cnts'])})
    for p in o_paths:
        d = np.load(p, allow_pickle=True)
        O.update({k: (s, c) for k, s, c in zip(d['ids'], d['sums'], d['cnts'])})
    g = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    g = g[g['key'].isin(T) & g['key'].isin(O)].reset_index(drop=True)
    ts = np.stack([T[k][0] for k in g['key']]); tc = np.stack([T[k][1] for k in g['key']])
    os_ = np.stack([O[k][0] for k in g['key']]); oc = np.stack([O[k][1] for k in g['key']])
    y = g['rank'].map({r: i for i, r in enumerate(LEVELS)}).values
    return kg_features(ts, tc), merged_feat(ts, tc, os_, oc), y, g


def main():
    tr_sets = [(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])]
    if os.path.exists('logs/kg_train8k_b_opp.npz'):
        tr_sets.append((['logs/kg_train8k_b.npz'], ['logs/kg_train8k_b_opp.npz'], ['rank-packed/kg_train_b_games.csv']))
    parts = [load(*s) for s in tr_sets]
    Xt = np.concatenate([p[0] for p in parts]); Xm = np.concatenate([p[1] for p in parts])
    y = np.concatenate([p[2] for p in parts])
    z = np.zeros((len(y), 0))
    print('校正模型訓練資料（訓練玩家）：%d 盤' % len(y))
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs])
    qp = np.array([p for p, _, _ in qs])
    Y = np.array([hy[i[0]] for _, _, i in qs])
    print('holdout %d 盤；題目數 5/10/15/20 盤 = %s' % (len(hy), [int((ns == n).sum()) for n in (5, 10, 15, 20)]))
    hz = np.zeros((len(hy), 0))
    mt = Fusion(use_cnn=False).fit(Xt, z, y)
    mm = Fusion(use_cnn=False).fit(Xm, z, y)
    variants = {'kg2（目標訓練、目標測試）': mt.game_logp(hXt, hz),
                'kg3（目標訓練、合併測試）': mt.game_logp(hXm, hz),
                'kg4（合併訓練、合併測試）': mm.game_logp(hXm, hz)}
    sc = {}
    pred = {}
    for name, glp in variants.items():
        M = np.stack([glp[i].mean(0) for _, _, i in qs])
        pred[name] = expected_score_decision(M * 4)
        sc[name] = rank_score(pred[name], Y)
    print('\n%-26s %7s %7s %7s %7s | %7s' % ('做法', '5 盤', '10 盤', '15 盤', '20 盤', '四種平均'))
    for name in variants:
        per = [sc[name][ns == n].mean() for n in (5, 10, 15, 20)]
        print('%-26s %7.4f %7.4f %7.4f %7.4f | %7.4f' % ((name,) + tuple(per) + (np.mean(per),)))
    # kg4 − kg3：按玩家 bootstrap
    a, b = sc['kg4（合併訓練、合併測試）'], sc['kg3（目標訓練、合併測試）']
    up = np.unique(qp)
    rng = np.random.default_rng(0)
    print('\nkg4 − kg3（按玩家 bootstrap 1,000 次的 95% 區間）：')
    for n in (5, 10, 15, 20, 'all'):
        m = (ns == n) if n != 'all' else np.ones(len(ns), bool)
        idx = {p: np.where(m & (qp == p))[0] for p in up}
        idx = {p: v for p, v in idx.items() if len(v)}
        keys = list(idx)
        boots = []
        for _ in range(1000):
            pick = rng.choice(len(keys), len(keys))
            ii = np.concatenate([idx[keys[k]] for k in pick])
            boots.append((a[ii] - b[ii]).mean())
        d = (a[m] - b[m]).mean()
        print('  %-4s 盤：%+.4f（%+.4f ～ %+.4f）' % (n, d, np.percentile(boots, 2.5), np.percentile(boots, 97.5)))
    # 預測方向
    d = pred['kg4（合併訓練、合併測試）'] - pred['kg3（目標訓練、合併測試）']
    print('\nkg4 和 kg3 預測不同的題：%d / %d；kg4 猜得較高 %d、較低 %d' % ((d != 0).sum(), len(d), (d > 0).sum(), (d < 0).sum()))
    for n in (5, 10, 15, 20):
        m = ns == n
        print('  %2d 盤：不同 %d 題（較高 %d、較低 %d）' % (n, (d[m] != 0).sum(), (d[m] > 0).sum(), (d[m] < 0).sum()))


def main_size():
    """kg3 做法下，校正資料 8,000（第一批）vs 16,000（第一 + 第二批）在 holdout 上分盤數比較（kg5 上傳前的把關）。"""
    from kg_predict5 import load_target
    A = load_target(['logs/kg_train8k.npz'], ['rank-packed/kg_train_games.csv'])
    B2 = load_target(['logs/kg_train8k_b.npz'], ['rank-packed/kg_train_b_games.csv'])
    B = (np.concatenate([A[0], B2[0]]), np.concatenate([A[1], B2[1]]))
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); qp = np.array([p for p, _, _ in qs])
    Y = np.array([hy[i[0]] for _, _, i in qs])
    hz = np.zeros((len(hy), 0))
    sc = {}
    for name, (X, y) in (('kg3 做法、%d 盤' % len(A[1]), A), ('kg3 做法、%d 盤' % len(B[1]), B)):
        fm = Fusion(use_cnn=False).fit(X, np.zeros((len(y), 0)), y)
        glp = fm.game_logp(hXm, hz)
        M = np.stack([glp[i].mean(0) for _, _, i in qs])
        sc[name] = rank_score(expected_score_decision(M * 4), Y)
        per = [sc[name][ns == n].mean() for n in (5, 10, 15, 20)]
        print('%-20s 5/10/15/20 盤 %s | 平均 %.4f' % (name, ' '.join('%.4f' % x for x in per), np.mean(per)))
    a, b = list(sc.values())[1], list(sc.values())[0]
    rng = np.random.default_rng(0)
    up = np.unique(qp)
    for n in (5, 10, 15, 20, 'all'):
        m = (ns == n) if n != 'all' else np.ones(len(ns), bool)
        idx = {p: np.where(m & (qp == p))[0] for p in up}
        idx = [v for v in idx.values() if len(v)]
        boots = []
        for _ in range(500):
            ii = np.concatenate([idx[k] for k in rng.choice(len(idx), len(idx))])
            boots.append((a - b)[ii].mean())
        print('  資料加倍的差距 %-4s 盤：%+.4f（%+.4f ～ %+.4f）' % (n, (a - b)[m].mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)))


if __name__ == '__main__':
    import sys
    main_size() if len(sys.argv) > 1 and sys.argv[1] == 'size' else main()

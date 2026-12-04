"""競賽二：「玩家活躍度」假設 (a)(b)（CPU，不用測試答案；比較方式事先定好）。

(a) 訓練資料：每位玩家的總盤數 n_p（和單一執色的盤數 n_pc）和等級的關係；holdout 玩家、校正資料玩家的 n_p 分布與選法（從資料反推）
(b) 測試題：kg3 在 public、private 依每題盤數（5/10/15/20）分開的預測等級分布；
    和兩種假設下「預期的預測分布」比較（L1 距離）：
      平均：各等級題數相同（holdout 的出題方式）
      玩家平均：k 盤題從「同一執色 ≥ k 盤」的訓練玩家裡平均抽人（顏色在符合的顏色裡隨機）
    預期的預測分布 = 真實等級分布 × kg3 在 holdout 上 k 盤題的混淆矩陣（列 = 真實、欄 = 預測）
  python kg_activity.py   → logs/kg_activity.json
"""
import json

import numpy as np
import pandas as pd

from kg_check_n import load
from kg_fusion import Fusion
from kg_fusion_n import questions
from rank_v2 import expected_score_decision

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
z_ = lambda n: np.zeros((n, 0))
BINS = [(1, 4), (5, 9), (10, 19), (20, 49), (50, 99), (100, 10 ** 9)]


def main():
    out = {}
    meta = pd.read_csv('rank-packed/meta.csv', usecols=['player_id', 'rank', 'color'])
    pr = meta.groupby('player_id')['rank'].first().map(L.index)
    npl = meta.groupby('player_id').size()
    npc = meta.groupby(['player_id', 'color']).size().unstack(fill_value=0)
    print('=== (a) 訓練資料：%d 位玩家、%d 盤；每位玩家盤數 n_p 分位數 5/25/50/75/95%% = %s ===' % (
        len(npl), len(meta), ' '.join('%d' % x for x in np.percentile(npl, [5, 25, 50, 75, 95]))), flush=True)
    print('各等級玩家數：%s' % ' '.join('%s %d' % (L[k], (pr == k).sum()) for k in range(10)))
    print('各等級每人盤數中位數：%s' % ' '.join('%s %d' % (L[k], npl[pr == k].median()) for k in range(10)))
    print('\nn_p 區間的等級分布（玩家數；每列比例）')
    print('%-10s %6s | %s' % ('n_p', '人數', ' '.join('%6s' % l for l in L)))
    out['a'] = {}
    for lo, hi in BINS:
        m = (npl >= lo) & (npl <= hi)
        c = np.bincount(pr[m].values, minlength=10)
        name = '%d–%s' % (lo, hi if hi < 10 ** 8 else '')
        out['a'][name] = c.tolist()
        print('%-10s %6d | %s' % (name, m.sum(), ' '.join('%6.3f' % x for x in c / max(c.sum(), 1))), flush=True)
    # holdout / 校正資料玩家
    for name, files in (('holdout', ['rank-packed/kg_holdout_games.csv']), ('holdout（含 ext）', ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv']),
                        ('校正資料第一批', ['rank-packed/kg_train_games.csv']), ('校正資料第二批', ['rank-packed/kg_train_b_games.csv'])):
        g = pd.concat([pd.read_csv(f) for f in files])
        ps = g['player_id'].unique(); col = g.groupby('player_id')['color'].first()
        used = g.groupby('player_id').size()
        n_all = npl.loc[ps]; n_col = np.array([npc.loc[p, col[p]] for p in ps])
        print('\n%s：%d 位玩家（每級 %s）；每人用 %s 盤；n_p 最小 %d、中位數 %d；用到的那一色 n_pc 最小 %d、中位數 %d' % (
            name, len(ps), '/'.join(str(x) for x in np.bincount(pr.loc[ps].values, minlength=10)),
            '/'.join(str(x) for x in sorted(used.unique())), n_all.min(), n_all.median(), n_col.min(), np.median(n_col)), flush=True)
    # (b)
    Xt, _, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    m3 = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y)
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); Y = np.array([hy[i[0]] for _, _, i in qs])
    P3 = expected_score_decision(np.stack([m3.game_logp(hXm, z_(len(hy)))[i].mean(0) for _, _, i in qs]) * 4)
    sub = pd.read_csv('submission_rank_kg3.csv')
    nq = {}
    for sp in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{sp}.csv', usecols=['question_id', 'num_games'])
        nq.update(zip(t['question_id'], t['num_games']))
    sub['n'] = sub['question_id'].map(nq); sub['p'] = sub['pred_rank'].map(L.index)
    print('\n=== (b) kg3 測試題預測分布（依盤數）vs 兩種假設的預期預測分布（D→6D）===', flush=True)
    out['b'] = {}
    tot = {'平均': 0.0, '玩家平均': 0.0}
    for k in (5, 10, 15, 20):
        C = np.zeros((10, 10))
        for t_, p_ in zip(Y[ns == k], P3[ns == k]):
            C[t_, p_] += 1
        C = C / np.maximum(C.sum(1, keepdims=True), 1)
        elig = npc[(npc['B'] >= k) | (npc['W'] >= k)].index
        w = np.zeros(10)
        for p in elig:
            w[pr[p]] += 1
        pk = w / w.sum(); pu = np.full(10, 0.1)
        e_u, e_k = pu @ C, pk @ C
        print('\n%2d 盤題：符合條件的訓練玩家 %d 人；玩家平均下的真實等級比例 %s' % (k, len(elig), ' '.join('%.3f' % x for x in pk)), flush=True)
        print('  預期預測分布（平均）     %s' % ' '.join('%.3f' % x for x in e_u))
        print('  預期預測分布（玩家平均） %s' % ' '.join('%.3f' % x for x in e_k))
        r = {'p_player_uniform': pk.tolist()}
        for sp, pre in (('public', 'pub_'), ('private', 'priv_')):
            m = sub['question_id'].str.startswith(pre) & (sub['n'] == k)
            obs = np.bincount(sub['p'][m], minlength=10) / m.sum()
            d_u, d_k = np.abs(obs - e_u).sum(), np.abs(obs - e_k).sum()
            tot['平均'] += d_u; tot['玩家平均'] += d_k
            r[sp] = {'obs': obs.tolist(), 'L1_uniform': float(d_u), 'L1_player': float(d_k)}
            print('  測試 %-8s 實際預測分布 %s｜L1：平均 %.3f、玩家平均 %.3f' % (sp, ' '.join('%.3f' % x for x in obs), d_u, d_k), flush=True)
        out['b'][k] = r
    print('\nL1 合計（4 種盤數 × 2 池）：平均 %.3f、玩家平均 %.3f → %s 比較接近' % (
        tot['平均'], tot['玩家平均'], '玩家平均' if tot['玩家平均'] < tot['平均'] else '平均'), flush=True)
    out['b_total'] = tot
    json.dump(out, open('logs/kg_activity.json', 'w'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()

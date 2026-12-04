"""評估「加入對手落子」與讓子特徵對 KataGo 棋力估計的幫助（holdout 中 1,000 盤，100 位玩家）。

  python kg_opp_eval.py
A：只用目標玩家；B：目標 + 對手（各自一組特徵）；B2：對手 log 機率加進同一份加總（不增加參數）；
C/D/E/F：加讓子特徵（完整 5 維或只用有號讓子數）。
注意：每折只有約 500 盤訓練，多加特徵容易過擬合，會低估 B/C/D 的效果；B2/E/F 參數少，比較公平。
按玩家做 5 次隨機對半交叉擬合取平均（每折只用約 500 盤訓練，各組條件相同）。
"""
import numpy as np
import pandas as pd

from kg_fusion import Fusion, kg_features, make_questions, q_scores
from rank_calib import fit_question_bias

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def hd_features(hd, color):
    tb = (np.asarray(color) == 'B').astype(float)
    hd = np.asarray(hd, float)
    sign = np.where(tb == 1, 1.0, -1.0)      # 目標執黑 = 受讓（較弱）方
    return np.stack([hd == 0, hd == 1, hd >= 2, tb, sign * np.minimum(hd, 9) / 9], 1).astype(float)


def main(opp_path='logs/kg_holdout_opp.npz'):
    sel = pd.read_csv('rank-packed/kg_holdout_opp_games.csv')
    o = np.load(opp_path, allow_pickle=True)
    t = np.load('logs/kg_holdout.npz', allow_pickle=True)
    keys = [k for k in sel['key'] if k in set(o['ids'])]
    ti = {k: i for i, k in enumerate(t['ids'])}
    oi = {k: i for i, k in enumerate(o['ids'])}
    sel = sel.set_index('key').loc[keys].reset_index()
    ts, tc = t['sums'][[ti[k] for k in keys]], t['cnts'][[ti[k] for k in keys]]
    os_, oc = o['sums'][[oi[k] for k in keys]], o['cnts'][[oi[k] for k in keys]]
    tX = kg_features(ts, tc)
    oX = kg_features(os_, oc)
    mX = kg_features(ts + os_, tc + oc)     # 合併證據：對手的 log 機率直接加進同一份加總（不增加參數）
    meta = pd.read_csv('rank-packed/meta.csv').set_index('key')
    hX = hd_features(meta.loc[keys, 'hd'].values, sel['color'].values)
    y = sel['rank'].map({r: i for i, r in enumerate(LEVELS)}).values
    players = sel['player_id'].values
    print('資料 %d 盤、%d 位玩家；讓子棋（HD≥1）%d 盤' % (len(y), len(set(players)), int((meta.loc[keys, 'hd'] >= 1).sum())))
    qs = make_questions(players)
    up = np.unique(players)
    dummy = np.zeros((len(y), 0))
    configs = {'A 只用目標': tX, 'B 目標+對手': np.concatenate([tX, oX], 1),
               'B2 合併證據': mX,
               'C 目標+對手+讓子': np.concatenate([tX, oX, hX], 1), 'D 目標+讓子': np.concatenate([tX, hX], 1),
               'E 目標+有號讓子數': np.concatenate([tX, hX[:, 4:5]], 1),
               'F 合併證據+有號讓子數': np.concatenate([mX, hX[:, 4:5]], 1)}
    res = {k: [] for k in configs}
    acc = {k: [] for k in configs}
    for rep in range(5):
        rng = np.random.default_rng(100 + rep)
        half = set(rng.choice(up, len(up) // 2, replace=False))
        gfold = np.array([p in half for p in players])
        qfold = np.array([p in half for p, _ in qs])
        for name, X in configs.items():
            sc = np.zeros(len(qs))
            ga = np.zeros(len(y))
            for f in (True, False):
                fm = Fusion(use_cnn=False, l2=1e-2).fit(X[gfold == f], dummy[gfold == f], y[gfold == f])
                glp = fm.game_logp(X, dummy)
                ga[gfold != f] = (glp.argmax(1) == y)[gfold != f]
                _, mt, yt = q_scores(glp, y, [q for q, tt in zip(qs, qfold) if tt == f])
                b = fit_question_bias(mt, yt, 'es_t4')
                te = [k for k, tt in enumerate(qfold) if tt != f]
                s, _, _ = q_scores(glp, y, [qs[k] for k in te], bias=b)
                sc[te] = s
            res[name].append(sc.mean())
            acc[name].append(ga.mean())
    base = np.array(res['A 只用目標'])
    for name in configs:
        r = np.array(res[name])
        print('%-16s 題目分數 %.4f（5 次切分：%s）| 相對 A %+.4f（逐次差的標準差 %.4f）| 單盤準確率 %.3f' % (
            name, r.mean(), ' '.join('%.3f' % x for x in r), (r - base).mean(), (r - base).std(), np.mean(acc[name])))


if __name__ == '__main__':
    import sys
    main(*sys.argv[1:])

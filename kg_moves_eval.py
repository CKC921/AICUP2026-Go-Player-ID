"""逐手 KataGo 特徵有沒有幫助：只在訓練玩家 8,000 盤內部，按玩家交叉驗證。

基準：分段加總特徵（kg_features，43 維，和 holdout/測試題可用的一樣）
加強：每個 profile 再加 標準差、首選比例、平均 log(名次+1)、平均（實際 − 首選）log 機率差、開局 50 手首選比例
  python kg_moves_eval.py
"""
import numpy as np
import pandas as pd

from kg_fusion import Fusion, kg_features, make_questions, q_scores
from rank_calib import fit_question_bias

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def move_features(m, j):
    a, b = m['offsets'][j], m['offsets'][j + 1]
    lp = m['lp'][a:b].astype(np.float32)
    top = m['top'][a:b].astype(np.float32)
    rk = m['rank'][a:b].astype(np.float32)
    mi = m['move_idx'][a:b]
    P = lp.shape[1] if lp.ndim == 2 else 10
    if len(lp) == 0:
        return np.zeros(5 * P)
    early = mi < 50
    f = [lp.std(0), (rk == 0).mean(0), np.log1p(rk).mean(0), (lp - top).mean(0),
         (rk[early] == 0).mean(0) if early.any() else np.zeros(P)]
    return np.concatenate(f)


def main():
    d = np.load('logs/kg_train8k.npz', allow_pickle=True)
    m = np.load('logs/kg_train8k_moves.npz', allow_pickle=True)
    assert list(d['ids']) == list(m['ids'])
    tr = pd.read_csv('rank-packed/kg_train_games.csv').set_index('key').loc[list(d['ids'])].reset_index()
    y = tr['rank'].map({r: i for i, r in enumerate(LEVELS)}).values
    players = tr['player_id'].values
    base = kg_features(d['sums'], d['cnts'])
    rich = np.concatenate([base, np.stack([move_features(m, j) for j in range(len(y))])], 1)
    print('%d 盤、%d 位玩家；特徵 基準 %d 維、加強 %d 維；等級 %s' % (
        len(y), len(set(players)), base.shape[1], rich.shape[1], sorted(set(tr['rank']), key=LEVELS.index)))
    qs = make_questions(players)
    up = np.unique(players)
    dummy = np.zeros((len(y), 0))
    res = {'基準（分段加總）': [], '加強（逐手特徵）': []}
    acc = {k: [] for k in res}
    for rep in range(5):
        rng = np.random.default_rng(300 + rep)
        half = set(rng.choice(up, len(up) // 2, replace=False))
        gfold = np.array([p in half for p in players])
        qfold = np.array([p in half for p, _ in qs])
        for name, X in zip(res, (base, rich)):
            sc = np.zeros(len(qs))
            ga = np.zeros(len(y))
            for f in (True, False):
                fm = Fusion(use_cnn=False, l2=float(__import__('os').environ.get('L2', 1e-3))).fit(X[gfold == f], dummy[gfold == f], y[gfold == f])
                glp = fm.game_logp(X, dummy)
                ga[gfold != f] = (glp.argmax(1) == y)[gfold != f]
                _, mt, yt = q_scores(glp, y, [q for q, t in zip(qs, qfold) if t == f])
                b = fit_question_bias(mt, yt, 'es_t4')
                te = [k for k, t in enumerate(qfold) if t != f]
                s, _, _ = q_scores(glp, y, [qs[k] for k in te], bias=b)
                sc[te] = s
            res[name].append(sc.mean())
            acc[name].append(ga.mean())
    b0 = np.array(res['基準（分段加總）'])
    for name in res:
        r = np.array(res[name])
        print('%-14s 題目分數 %.4f（%s）| 相對基準 %+.4f（逐次差標準差 %.4f）| 單盤準確率 %.3f' % (
            name, r.mean(), ' '.join('%.3f' % x for x in r), (r - b0).mean(), (r - b0).std(), np.mean(acc[name])))


if __name__ == '__main__':
    main()

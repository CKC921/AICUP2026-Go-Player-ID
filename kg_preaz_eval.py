"""KataGo 等級設定比較：rank_（2020 年）vs preaz_（2016 年，AlphaZero 之前），同一批 300 盤、同樣 10 個等級。

  python kg_preaz_eval.py
rank_ 的數字取自 logs/kg_probe.npz（20 個 profile 裡的同 10 個）；preaz_ 來自 logs/kg_probe_preaz.npz。
校正模型 = logistic regression，留一位玩家交叉驗證（60 位玩家）。
"""
import numpy as np
import pandas as pd

from kg_analyze import fit_lr, log_softmax, rank_score
from kg_rank import LEVELS, PROFILES, RUN_PROFILES


def feats(sums, cnts):
    tot = sums.sum(2) / np.maximum(cnts.sum(1, keepdims=True), 1)
    F = [tot - tot.max(1, keepdims=True)]
    for k in range(3):
        a = sums[:, :, k] / np.maximum(cnts[:, k:k + 1], 1)
        F.append(a - a.max(1, keepdims=True))
    return np.concatenate(F, 1), tot


def evaluate(name, sums, cnts, y, players):
    X, tot = feats(sums, cnts)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    lp = np.zeros((len(y), 10))
    for p in np.unique(players):
        te = players == p
        W, b = fit_lr(X[~te], y[~te])
        lp[te] = log_softmax(X[te] @ W + b)
    rk = lambda a: pd.Series(a).rank().values
    best = tot.argmax(1)
    q = [rank_score(lp[players == p].sum(0).argmax(), y[players == p][0]) for p in np.unique(players)]
    print('%-8s 單盤準確率 %.3f | 單盤 ±1 級 %.3f | 最像等級 vs 真實 Spearman %.3f | 5 盤題（60 題）%.3f' % (
        name, (lp.argmax(1) == y).mean(), (np.abs(lp.argmax(1) - y) <= 1).mean(),
        np.corrcoef(rk(best), rk(y))[0, 1], np.mean(q)))


def main():
    r = np.load('logs/kg_probe.npz', allow_pickle=True)
    p = np.load('logs/kg_probe_preaz.npz', allow_pickle=True)
    idx = [PROFILES.index(x) for x in RUN_PROFILES]
    pos = {k: i for i, k in enumerate(p['ids'])}
    order = [pos[k] for k in r['key']]
    y = np.array([LEVELS.index(x) for x in r['rank']])
    players = r['player']
    print('同一批 %d 盤、%d 位玩家；10 個等級 %s' % (len(y), len(set(players)), RUN_PROFILES))
    evaluate('rank_', r['sums'][:, idx], r['cnts'], y, players)
    evaluate('preaz_', p['sums'][order], p['cnts'][order], y, players)


if __name__ == '__main__':
    main()

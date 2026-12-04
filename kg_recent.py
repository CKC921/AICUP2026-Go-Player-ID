"""競賽二 A：「近期棋局」假設 (a)(b)(c)（CPU，規則見 EXPERIMENTS.md 11/21，看結果前寫定）。
  python kg_recent.py   → logs/kg_recent.json
"""
import json

import numpy as np
import pandas as pd
import math


def spearmanr(a, b):
    return (pd.Series(np.asarray(a)).rank().corr(pd.Series(np.asarray(b)).rank()),)


class _R:
    def __init__(self, p): self.pvalue = p


def binomtest(k, n, p=0.5):     # 雙尾符號檢定
    pm = [math.comb(n, i) * p ** n for i in range(n + 1)]
    return _R(min(1.0, sum(x for x in pm if x <= pm[k] * (1 + 1e-9))))

from kg_check_n import load
from kg_fusion import Fusion
from rank_v2 import expected_score_decision, rank_score

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
z_ = lambda n: np.zeros((n, 0))
gnum = lambda k: int(k.rsplit('_', 1)[1])


def main():
    out = {}
    meta = pd.read_csv('rank-packed/meta.csv', usecols=['key', 'player_id'])
    meta['n'] = meta['key'].map(gnum)
    cnt = meta.groupby('player_id')['n'].transform('size')
    sd = meta[cnt >= 20].groupby('player_id')['n'].std() / (100000 / np.sqrt(12))
    print('=== (a1) ≥20 盤玩家 game 編號標準差 / 均勻期望：中位數 %.3f（25%% %.3f、75%% %.3f），%d 人 ===' % (
        sd.median(), sd.quantile(.25), sd.quantile(.75), len(sd)), flush=True)
    rng0 = np.random.default_rng(0)
    perm = [meta.assign(n=rng0.permutation(meta['n'].values))[cnt >= 20].groupby('player_id')['n'].std().median() / (100000 / np.sqrt(12))]
    print('  （同樣算法、把編號隨機打亂後：中位數 %.3f）' % perm[0], flush=True)
    out['a1'] = {'median': float(sd.median()), 'q25': float(sd.quantile(.25)), 'q75': float(sd.quantile(.75)), 'shuffled_median': float(perm[0])}
    # 模型
    Xt, Xm_tr, y, _ = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    m3 = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y); m4 = Fusion(use_cnn=False).fit(Xm_tr, z_(len(y)), y)
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    G3, G4 = m3.game_logp(hXm, z_(len(hy))), m4.game_logp(hXm, z_(len(hy)))
    rz = np.load('logs/rank_head_R1b_holdout.npz', allow_pickle=True); RH = dict(zip(rz['ids'], rz['logp']))
    GR = np.stack([RH[k] for k in hg['key']])
    # (a2) 趨勢
    def exp_level(G):
        P = np.exp(G - G.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); return P @ np.arange(10)
    rows = [(hg['player_id'].values, hg['key'].values, exp_level(G3))]
    try:
        ag = pd.read_csv('rank-packed/kg_actsim_games.csv')
        aXt, aXm, ay, ag2 = load(['logs/kg_actsim.npz'], ['logs/kg_actsim_opp.npz'], ['rank-packed/kg_actsim_games.csv'])
        ag2 = ag2.drop_duplicates('key'); idx = ag2.index.values
        rows.append((ag2['player_id'].values, ag2['key'].values, exp_level(m3.game_logp(aXm[idx], z_(len(idx))))))
    except Exception as e:
        print('  actsim 讀取失敗：%s' % e, flush=True)
    rhos = []
    for pid, keys, ev in rows:
        df = pd.DataFrame({'p': pid, 'n': [gnum(k) for k in keys], 'e': ev}).drop_duplicates(['p', 'n'])
        for _, d in df.groupby('p'):
            if len(d) >= 5 and d['e'].std() > 0:
                rhos.append(spearmanr(d['n'], d['e'])[0])
    rhos = np.array(rhos); pos = int((rhos > 0).sum())
    p = binomtest(pos, len(rhos), 0.5).pvalue
    trend = rhos.mean() > 0 and p < 0.01
    print('=== (a2) 每位玩家內 game 編號 vs kg3 期望等級的 Spearman：%d 人，平均 %+.4f，正值 %d（%.1f%%），符號檢定 p=%.3g → %s ===' % (
        len(rhos), rhos.mean(), pos, 100 * pos / len(rhos), p, '有一致趨勢' if trend else '沒有一致趨勢'), flush=True)
    out['a2'] = {'n': len(rhos), 'mean': float(rhos.mean()), 'pos': pos, 'p': float(p), 'trend': bool(trend)}
    # (b)
    hg = hg.assign(i=np.arange(len(hg)), n=hg['key'].map(gnum))
    qs = {'first': [], 'last': [], 'rand': []}       # (玩家, k, 列索引 list 或 seed 版本 list)
    for pid, d in hg.groupby('player_id'):
        d = d.sort_values('n'); ix = d['i'].values
        for k in (5, 10):
            if k == 10 and len(ix) < 20:
                continue
            qs['first'].append((pid, k, [ix[:k]])); qs['last'].append((pid, k, [ix[-k:]]))
            r = np.random.default_rng(abs(hash(pid)) % 2 ** 32 + k)
            qs['rand'].append((pid, k, [np.sort(r.choice(ix, k, replace=False)) for _ in range(5)]))
    Y = np.array([hy[q[2][0][0]] for q in qs['last']]); K = np.array([q[1] for q in qs['last']])
    models = {'kg3': G3, 'kg4': G4, 'kg6': G3 + 0.2 * GR}

    def sc(name, kind):
        G = models[name]
        return np.array([np.mean([rank_score(expected_score_decision(G[s].mean(0, keepdims=True) * 4), np.array([Y[j]]))[0] for s in q[2]])
                         for j, q in enumerate(qs[kind])])
    S = {(m, k): sc(m, k) for m in models for k in qs}
    B = [np.random.default_rng(7).integers(0, len(Y), len(Y)) for _ in range(1000)]
    rngb = np.random.default_rng(7); B = [rngb.integers(0, len(Y), len(Y)) for _ in range(1000)]
    ci = lambda d: (np.percentile([d[b].mean() for b in B], 2.5), np.percentile([d[b].mean() for b in B], 97.5))
    print('\n=== (b) holdout 依 game 編號的模擬題：%d 題（5 盤 %d、10 盤 %d）===' % (len(Y), (K == 5).sum(), (K == 10).sum()), flush=True)
    out['b'] = {}
    for kind in ('first', 'rand', 'last'):
        print('  %-5s ' % kind + '｜'.join('%s %.4f（5 盤 %.4f、10 盤 %.4f）' % (m, S[(m, kind)].mean(), S[(m, kind)][K == 5].mean(), S[(m, kind)][K == 10].mean())
                                          for m in models), flush=True)
        out['b'][kind] = {m: [float(S[(m, kind)].mean()), float(S[(m, kind)][K == 5].mean()), float(S[(m, kind)][K == 10].mean())] for m in models}
        for m in ('kg4', 'kg6'):
            d = S[(m, kind)] - S[('kg3', kind)]; lo, hi = ci(d)
            print('        %s − kg3 %+.4f（%+.4f～%+.4f）' % (m, d.mean(), lo, hi), flush=True)
            out['b'][kind][m + '-kg3'] = [float(d.mean()), float(lo), float(hi)]
    d = S[('kg3', 'last')] - S[('kg3', 'rand')]; lo, hi = ci(d)
    print('  kg3 最後 − 隨機 %+.4f（%+.4f～%+.4f）；最前 − 隨機 %+.4f' % (d.mean(), lo, hi, (S[('kg3', 'first')] - S[('kg3', 'rand')]).mean()), flush=True)
    ok = d.mean() > 0 and out['b']['last']['kg4-kg3'][0] <= 0 and out['b']['last']['kg6-kg3'][0] <= 0
    print('\n=== (c) 通過條件：kg3 最後 > 隨機、且最後 k 盤上 kg4、kg6 都不比 kg3 好 → %s ===' % ('通過' if ok else '沒通過（停在 A）'), flush=True)
    out['c_pass'] = bool(ok)
    json.dump(out, open('logs/kg_recent.json', 'w'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()

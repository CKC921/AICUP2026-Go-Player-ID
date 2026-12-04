"""主幹特徵能不能用來認人（競賽一 test2 型）？全部用 CPU。

玩家：400 位 holdout（ArcFace 沒看過）；候選池 400 人 × 10 盤，題目從 20 盤的 200 人的另外 10 盤出（1/2/3/5 盤，4 seed）。
每盤向量 = 主幹特徵的平均部分（384 維）；轉換只用第一批 8,000 盤（800 位其他玩家）學：
  standard（標準化）、pca_white（PCA 白化）、lda（類內白化後取類間主方向）
玩家向量 = 各盤向量平均（normalize），餘弦相似度。
報告：單獨分數；和現行組合（指紋 + 最佳 ArcFace 組合 e + CNN 過濾 r5:0.2 + CSLS）合併的交叉驗證增益。
  python trunk_id_check.py
"""
import json
import os

import numpy as np
import pandas as pd

import player_fp2 as F
from emb_cv import csls, load_set, topk

W_GRID = (0.5, 1, 2, 4, 8, 12, 16)


class Transform:
    def __init__(self, kind, dim=128):
        self.kind, self.dim = kind, dim

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        if self.kind == 'standard':
            self.P = np.eye(Z.shape[1])
        elif self.kind == 'pca_white':
            U, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
            k = min(self.dim, len(S))
            self.P = Vt[:k].T / (S[:k] / np.sqrt(len(Z)) + 1e-6)
        else:   # lda
            cls = np.unique(y)
            means = np.stack([Z[y == c].mean(0) for c in cls])
            Zw = Z - means[np.searchsorted(cls, y)]
            Sw = Zw.T @ Zw / len(Z) + 1e-3 * np.eye(Z.shape[1])
            ew, ev = np.linalg.eigh(Sw)
            Wh = ev / np.sqrt(ew)                       # 類內白化
            M = (means - means.mean(0)) @ Wh
            _, _, Vt = np.linalg.svd(M, full_matrices=False)
            self.P = Wh @ Vt[:self.dim].T
        return self

    def __call__(self, X):
        return ((X - self.mu) / self.sd) @ self.P


def main():
    tz = np.load(os.environ.get('TRUNK_NPZ', 'logs/kg_trunk.npz'), allow_pickle=True)
    T = dict(zip(tz['ids'], tz['feat'][:, :384].astype(np.float32)))
    tr = pd.read_csv('rank-packed/kg_train_games.csv')
    tr = tr[tr['key'].isin(T)]
    Xtr = np.stack([T[k] for k in tr['key']]); ytr = tr['player_id'].values
    h = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])
    h = h[h['key'].isin(T)]
    groups = {p: list(g['key']) for p, g in h.groupby('player_id')}
    color = dict(zip(h['key'], h['color']))
    print('轉換訓練：%d 盤、%d 位玩家；holdout %d 盤、%d 位玩家' % (len(ytr), len(set(ytr)), len(h), len(groups)), flush=True)
    sims = []
    p20 = sorted(p for p, ks in groups.items() if len(ks) >= 20)
    for seed in range(4):
        rng = np.random.default_rng(1000 + seed)
        cand, qs = {}, []
        for p, ks in sorted(groups.items()):
            ks = list(rng.permutation(ks))
            cand[p] = ks[:10]
            if p in p20:
                n = (1, 2, 3, 5)[(p20.index(p) + seed) % 4]
                qs.append((p, n, ks[10:10 + n]))
        sims.append((cand, qs))
    qplayer = np.concatenate([[p for p, _, _ in qs] for _, qs in sims])
    qn = np.concatenate([[n for _, n, _ in qs] for _, qs in sims])

    def trunk_mats(tf):
        out = []
        for cand, qs in sims:
            players = sorted(cand)
            nv = lambda ks: (lambda v: v / (np.linalg.norm(v) + 1e-9))(tf(np.stack([T[k] for k in ks])).mean(0))
            Pm = np.stack([nv(cand[p]) for p in players])
            S = np.stack([Pm @ nv(q) for _, _, q in qs])
            out.append((players, S, Pm @ Pm.T))
        return out

    alone = {}
    mats = {}
    for kind, dim in (('standard', 384), ('pca_white', 128), ('pca_white', 64), ('lda', 128), ('lda', 64)):
        tf = Transform(kind, dim).fit(Xtr, ytr)
        m = trunk_mats(tf)
        name = '%s-%d' % (kind, dim)
        mats[name] = m
        sc = np.concatenate([topk(S, np.array([players.index(p) for p, _, _ in qs]))
                             for (players, S, _), (_, qs) in zip(m, sims)])
        alone[name] = sc
        print('只用主幹特徵 %-14s test2 型 %.4f | 1/2/3/5 盤 %s' % (
            name, sc.mean(), ' '.join('%.3f' % sc[qn == n].mean() for n in (1, 2, 3, 5))), flush=True)
    best_t = max(alone, key=lambda k: alone[k].mean())

    # 和現行組合合併
    d = F.load()
    gid = dict(zip(d['key'], d['moves']))
    best = open('logs/emb_best.txt').read().split()
    ens = '+'.join(best)
    k2e = load_set(ens)
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    vr = np.where(meta['player_id'].isin(valp).values)[0]
    cnn = dict(zip(meta['key'].values[vr], np.load('runs/E4_hd/val_logp.npy')))
    for k in h['key']:
        F.EMB[gid[k]] = k2e[k]
        F.RANKLP[gid[k]] = cnn[k]
    F.ensure_patterns([gid[k] for k in h['key']], d['color'].tolist())
    cfg = F.parse_cfg('h20i:1,p5i:2,mi:4,e:20,r5:0.2')
    base = []
    for cand, qs in sims:
        c2 = {p: {'B': [gid[k] for k in ks if color[k] == 'B'], 'W': [gid[k] for k in ks if color[k] == 'W']} for p, ks in cand.items()}
        q2 = [(p, n, {'B': [gid[k] for k in ks if color[k] == 'B'], 'W': [gid[k] for k in ks if color[k] == 'W']}) for p, n, ks in qs]
        fams, players, S, truth = F.score_matrix(cfg, c2, q2)
        C = np.stack([sum(w * fm.score(c2[p]) for fm, w in fams) for p in players])
        base.append((players, S, C, truth))
    per = {}
    for name in mats:
        for w in (0,) + W_GRID:
            per[(name, w)] = np.concatenate([topk(csls(S + w * St, C + w * Ct), truth)
                                             for (players, S, C, truth), (_, St, Ct) in zip(base, mats[name])])
    up = np.unique(qplayer)

    def cv(cands):
        out = []
        for rep in range(5):
            half = set(np.random.default_rng(1200 + rep).choice(up, len(up) // 2, replace=False))
            m = np.array([p in half for p in qplayer])
            tot = 0
            for a in (m, ~m):
                b = max(cands, key=lambda c: per[c][a].mean())
                tot += per[b][~a].sum()
            out.append(tot / len(qplayer))
        return float(np.mean(out))
    b0 = per[(best_t, 0)]
    res = {'alone': {k: float(v.mean()) for k, v in alone.items()}, 'base': float(b0.mean())}
    print('\n現行組合（%s e:20 + CNN r5:0.2 + CSLS）：%.4f' % (ens, b0.mean()), flush=True)
    for name in mats:
        c = cv([(name, w) for w in (0,) + W_GRID])
        bw = max(W_GRID, key=lambda w: per[(name, w)].mean())
        res[name] = {'cv': c, 'gain': c - float(b0.mean()), 'best_w': bw}
        print('  + 主幹特徵 %-14s 交叉驗證 %.4f（%+.4f）| 最佳 w=%s' % (name, c, c - b0.mean(), bw), flush=True)
    json.dump(res, open(os.environ.get('TRUNK_ID_OUT', 'logs/trunk_id_check.json'), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

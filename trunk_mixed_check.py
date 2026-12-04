"""主幹特徵認人：黑白混合的 test2 型模擬（CPU）。修正 trunk_id_check 的問題（單色模擬讓主幹特徵變成免費的執色過濾）。

玩家：400 位 holdout（ArcFace、E4 CNN 都沒看過），棋局 = rank-packed/kg_holdout_mixed_games.csv（每人約 10 黑 + 10 白）。
模擬（4 seed）：候選每人 10 盤（盡量 5 黑 5 白），題目從其餘棋局隨機出 1/2/3/5 盤（黑白隨機混合），題目和候選不同盤。
主幹特徵（每盤平均部分 384 維）的轉換：
  L800c   ：第一批 8,000 盤（800 人，每人單色）學 LDA，學之前各自減掉黑、白的平均
  L7607   ：(b) 訓練玩家 45,448 盤（7,607 人，黑白都有）學 LDA，不減執色平均
  L7607c  ：同上，學之前各自減掉黑、白的平均
比對方式：
  合併：玩家向量 = 所有棋局向量平均 → 餘弦
  分色：黑棋只和黑棋比、白棋只和白棋比（同指紋），依題目的黑白盤數加權
報告：轉換後猜執色的準確率、單獨分數、加進現行組合（指紋 + A3+A4+A6+A7+A8 e:20 + CNN r5:w_r + CSLS）的交叉驗證增益
  python trunk_mixed_check.py     → logs/trunk_mixed_check.json、logs/pipe_trunk_mixed_check.log
"""
import json
import os

import numpy as np
import pandas as pd

import player_fp2 as F
from emb_cv import csls, load_set, topk
from trunk_id_check import Transform

WT = (0, 1, 2, 4, 8, 12, 16, 24, 32)
WR = (0.1, 0.2, 0.4, 0.8)
DIMS = (32, 64, 128)


def color_center(X, col, means=None):
    if means is None:
        means = {c: X[col == c].mean(0) for c in 'BW'}
    Y = X.copy()
    for c in 'BW':
        Y[col == c] -= means[c]
    return Y, means


def load_feats(path):
    z = np.load(path, allow_pickle=True)
    return dict(zip(z['ids'], z['feat'][:, :384].astype(np.float32)))


def make_sims(g, seeds=4):
    sims = []
    for seed in range(seeds):
        rng = np.random.default_rng(2000 + seed)
        cand, qs = {}, []
        players = sorted(g['player_id'].unique())
        for j, p in enumerate(players):
            gp = g[g['player_id'] == p]
            gp = gp.iloc[rng.permutation(len(gp))]
            b, w = list(gp['key'][gp['color'] == 'B']), list(gp['key'][gp['color'] == 'W'])
            nb = min(5, len(b)); nw = min(10 - nb, len(w)); nb = min(10 - nw, len(b))
            cand[p] = b[:nb] + w[:nw]
            rest = list(rng.permutation(b[nb:] + w[nw:]))
            n = (1, 2, 3, 5)[(j + seed) % 4]
            if len(rest) >= n:
                qs.append((p, n, rest[:n]))
        sims.append((cand, qs))
    return sims


def main():
    g = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv')
    color = dict(zip(g['key'], g['color']))
    Th = load_feats(os.environ.get('TRUNK_HM', 'logs/kg_trunk_holdout_mixed.npz'))
    g = g[g['key'].isin(Th)]
    sims = make_sims(g)
    qplayer = np.concatenate([[p for p, _, _ in qs] for _, qs in sims])
    qn = np.concatenate([[n for _, n, _ in qs] for _, qs in sims])
    qmix = np.concatenate([[len({color[k] for k in ks}) == 2 for _, _, ks in qs] for _, qs in sims])
    print('混合模擬：%d 個 seed × 約 %d 題，候選池 %d 人；題目黑白都有 %.0f%%' % (
        len(sims), len(sims[0][1]), len(sims[0][0]), 100 * qmix.mean()), flush=True)
    up = np.unique(qplayer)
    halves = [np.array([p in set(np.random.default_rng(1400 + r).choice(up, len(up) // 2, replace=False)) for p in qplayer])
              for r in range(5)]

    def cv(per, cands):
        out = []
        for m in halves:
            tot = 0
            for a in (m, ~m):
                b = max(cands, key=lambda c: per[c][a].mean())
                tot += per[b][~a].sum()
            out.append(tot / len(qplayer))
        return float(np.mean(out))

    by_n = lambda sc: ' '.join('%.3f' % sc[qn == n].mean() for n in (1, 2, 3, 5))
    # ---- 轉換 ----
    T8 = load_feats('logs/kg_trunk.npz')
    tr8 = pd.read_csv('rank-packed/kg_train_games.csv'); tr8 = tr8[tr8['key'].isin(T8)]
    X8 = np.stack([T8[k] for k in tr8['key']]); c8 = tr8['color'].values; y8 = tr8['player_id'].values
    Tp = load_feats(os.environ.get('TRUNK_TP', 'logs/kg_trunk_trainpl.npz'))
    trp = pd.read_csv('rank-packed/kg_trunk_trainpl_games.csv'); trp = trp[trp['key'].isin(Tp)]
    Xp = np.stack([Tp[k] for k in trp['key']]); cp = trp['color'].values; yp = trp['player_id'].values
    hk = list(g['key']); Xh = np.stack([Th[k] for k in hk]); ch = g['color'].values
    vecs = {}
    for name, X, c, y, center in (('L800c', X8, c8, y8, True), ('L7607', Xp, cp, yp, False), ('L7607c', Xp, cp, yp, True)):
        for dim in DIMS:
            if center:
                Xc, means = color_center(X, c)
                Hc, _ = color_center(Xh, ch, means)
            else:
                Xc, Hc = X, Xh
            tf = Transform('lda', dim).fit(Xc, y)
            Z = tf(Hc)
            # 轉換後猜執色（holdout 一半學一半測，線性判別）
            idx = np.random.default_rng(0).permutation(len(Z)); a, b = idx[:len(Z) // 2], idx[len(Z) // 2:]
            isb = ch == 'B'
            Zs = (Z - Z[a].mean(0)) / (Z[a].std(0) + 1e-6)
            w = np.linalg.solve(np.cov(Zs[a].T) + 1e-2 * np.eye(dim), Zs[a][isb[a]].mean(0) - Zs[a][~isb[a]].mean(0))
            acc = ((Zs[b] @ w > (Zs[a] @ w).mean()) == isb[b]).mean()
            vecs['%s-%d' % (name, dim)] = (dict(zip(hk, Z)), float(acc))
            print('轉換 %-12s 猜執色準確率 %.3f（學 LDA：%d 盤、%d 人）' % ('%s-%d' % (name, dim), acc, len(y), len(set(y))), flush=True)

    unit = lambda v: v / (np.linalg.norm(v) + 1e-9)

    def tmats(V, split):
        out = []
        for cand, qs in sims:
            players = sorted(cand)
            if not split:
                pv = lambda ks: unit(np.mean([V[k] for k in ks], 0))
                Pm = np.stack([pv(cand[p]) for p in players])
                S = np.stack([Pm @ pv(q) for _, _, q in qs]); C = Pm @ Pm.T
            else:
                Pc = {}
                for c in 'BW':
                    Pc[c] = np.stack([unit(np.mean([V[k] for k in cand[p] if color[k] == c], 0))
                                      if any(color[k] == c for k in cand[p]) else np.zeros(len(next(iter(V.values()))))
                                      for p in players])

                def sc(ks):
                    s = 0
                    for c in 'BW':
                        kc = [k for k in ks if color[k] == c]
                        if kc:
                            s = s + len(kc) / len(ks) * (Pc[c] @ unit(np.mean([V[k] for k in kc], 0)))
                    return s
                S = np.stack([sc(q) for _, _, q in qs]); C = np.stack([sc(cand[p]) for p in players])
            out.append((S, C))
        return out

    # ---- 現行組合的分數矩陣 ----
    d = F.load()
    gid = dict(zip(d['key'], d['moves']))
    ens = '+'.join(open('logs/emb_best.txt').read().split())
    k2e = load_set(ens)
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    vr = np.where(meta['player_id'].isin(valp).values)[0]
    cnn = dict(zip(meta['key'].values[vr], np.load('runs/E4_hd/val_logp.npy')))
    for k in hk:
        F.EMB[gid[k]] = k2e[k]
        F.RANKLP[gid[k]] = cnn[k]
    F.ensure_patterns([gid[k] for k in hk], d['color'].tolist())
    to2 = lambda ks: {'B': [gid[k] for k in ks if color[k] == 'B'], 'W': [gid[k] for k in ks if color[k] == 'W']}

    def mats(cfg_text):
        cfg = F.parse_cfg(cfg_text)
        out = []
        for cand, qs in sims:
            c2 = {p: to2(ks) for p, ks in cand.items()}
            fams, players, S, truth = F.score_matrix(cfg, c2, [(p, n, to2(ks)) for p, n, ks in qs])
            out.append((S, np.stack([sum(w * f.score(c2[p]) for f, w in fams) for p in players]), truth))
        return out
    fp, em, rc = mats('h20i:1,p5i:2,mi:4'), mats('e:1'), mats('r5:1')
    truth = [t for _, _, t in fp]

    def score(parts):
        sc = []
        for j in range(len(sims)):
            S = sum(w * p[j][0] for p, w in parts); C = sum(w * p[j][1] for p, w in parts)
            sc.append(topk(csls(S, C), truth[j]))
        return np.concatenate(sc)
    res = {'alone': {}, 'color_acc': {k: v[1] for k, v in vecs.items()}}
    for name, parts in (('ArcFace %s' % ens, [(em, 1)]), ('指紋', [(fp, 1)])):
        s = score(parts)
        res['alone'][name] = float(s.mean())
        print('單獨 %-30s %.4f | 1/2/3/5 盤 %s' % (name, s.mean(), by_n(s)), flush=True)
    T = {}
    for name, (V, _) in vecs.items():
        for split in (False, True):
            key = '%s-%s' % (name, '分色' if split else '合併')
            T[key] = tmats(V, split)
            s = score([(T[key], 1)])
            res['alone'][key] = float(s.mean())
            print('單獨 主幹 %-22s %.4f | 1/2/3/5 盤 %s' % (key, s.mean(), by_n(s)), flush=True)
    per = {}
    for wr in WR:
        per[(wr, None, 0)] = score([(fp, 1), (em, 20), (rc, wr)])
        for key in T:
            for wt in WT[1:]:
                per[(wr, key, wt)] = score([(fp, 1), (em, 20), (rc, wr), (T[key], wt)])
    base = cv(per, [c for c in per if c[1] is None])
    res['base_cv'] = base
    print('\n現行組合（CNN 過濾 w_r 交叉驗證）：%.4f' % base, flush=True)
    for key in T:
        c = cv(per, [k for k in per if k[1] in (None, key)])
        bk = max([k for k in per if k[1] == key], key=lambda k: per[k].mean())
        res[key] = {'cv': c, 'gain': c - base, 'best': [bk[0], bk[2]]}
        print('  + %-22s 交叉驗證 %.4f（%+.4f）| 全體最佳 w_r=%s w_t=%s' % (key, c, c - base, bk[0], bk[2]), flush=True)
    c = cv(per, list(per))
    res['all_by_cv'] = {'cv': c, 'gain': c - base}
    print('  轉換、比對方式、權重全部用交叉驗證挑：%.4f（%+.4f）→ %s' % (c, c - base, '超過 +0.01' if c - base >= 0.01 else '沒有超過 +0.01'), flush=True)
    json.dump(res, open(os.environ.get('TRUNK_MIXED_OUT', 'logs/trunk_mixed_check.json'), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

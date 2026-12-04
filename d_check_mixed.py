"""D 在黑白混合 test2 型模擬上的重新驗證（CPU）。取代 d_check.py（單色模擬會灌水指紋與 ArcFace 的基準）。

玩家 / 模擬 = trunk_mixed_check.make_sims（400 位 holdout，每人約 10 黑 + 10 白；候選 10 盤、題目 1/2/3/5 盤，4 seed）
分數 = 指紋（h20i:1,p5i:2,mi:4）+ ArcFace（最佳組合，e:20）+ 棋力過濾 r5:w_r + 池內 CSLS
棋力來源：不過濾 / E4 CNN / KataGo（kg3 做法校正模型，第一批 8,000 盤、只用目標落子）
w_r 在混合模擬上按玩家分兩半交叉驗證挑。KataGo − CNN ≥ +0.005 → 建立 logs/d_go_mixed
  python d_check_mixed.py   → logs/d_check_mixed.json
"""
import json
import os

import numpy as np
import pandas as pd

import player_fp2 as F
from emb_cv import csls, load_set, topk
from kg_fusion import Fusion, kg_features
from kg_predict5 import load_target
from trunk_mixed_check import make_sims

R_WEIGHTS = (0.1, 0.2, 0.4, 0.8, 1.2, 1.6, 2.4, 3.2)
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
THRESH = 0.005


def kg_logp(g):
    Xk, yk = load_target(['logs/kg_train8k.npz'], ['rank-packed/kg_train_games.csv'])
    fm = Fusion(use_cnn=False).fit(Xk, np.zeros((len(yk), 0)), yk)
    T = {}
    for p in ('logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz', os.environ.get('KG_MIXED_NEW', 'logs/kg_holdout_mixed_new.npz')):
        z = np.load(p, allow_pickle=True)
        T.update({k: (s, c) for k, s, c in zip(z['ids'], z['sums'], z['cnts'])})
    ks = [k for k in g['key'] if k in T]
    X = kg_features(np.stack([T[k][0] for k in ks]), np.stack([T[k][1] for k in ks]))
    return dict(zip(ks, fm.game_logp(X, np.zeros((len(X), 0)))))


def main():
    g = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv')
    kg = kg_logp(g)
    print('KataGo：混合 holdout %d / %d 盤有特徵' % (len(kg), len(g)), flush=True)
    g = g[g['key'].isin(kg)]
    color = dict(zip(g['key'], g['color']))
    sims = make_sims(g)
    qplayer = np.concatenate([[p for p, _, _ in qs] for _, qs in sims])
    qn = np.concatenate([[n for _, n, _ in qs] for _, qs in sims])
    print('混合模擬：%d 個 seed × 約 %d 題，候選池 %d 人' % (len(sims), len(sims[0][1]), len(sims[0][0])), flush=True)
    d = F.load()
    gid = dict(zip(d['key'], d['moves']))
    ens = '+'.join(open('logs/emb_best.txt').read().split())
    k2e = load_set(ens)
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    vr = np.where(meta['player_id'].isin(valp).values)[0]
    cnn = dict(zip(meta['key'].values[vr], np.load('runs/E4_hd/val_logp.npy')))
    hk = list(g['key'])
    for k in hk:
        F.EMB[gid[k]] = k2e[k]
    F.ensure_patterns([gid[k] for k in hk], d['color'].tolist())
    to2 = lambda ks: {'B': [gid[k] for k in ks if color[k] == 'B'], 'W': [gid[k] for k in ks if color[k] == 'W']}

    def mats(cfg_text, table=None):
        if table is not None:
            F.RANKLP.clear()
            for k in hk:
                F.RANKLP[gid[k]] = table[k]
        cfg = F.parse_cfg(cfg_text)
        out = []
        for cand, qs in sims:
            c2 = {p: to2(ks) for p, ks in cand.items()}
            fams, players, S, truth = F.score_matrix(cfg, c2, [(p, n, to2(ks)) for p, n, ks in qs])
            out.append((S, np.stack([sum(w * f.score(c2[p]) for f, w in fams) for p in players]), truth))
        return out
    base = mats('h20i:1,p5i:2,mi:4,e:20')
    rm = {'E4 CNN': mats('r5:1', cnn), 'KataGo Human SL': mats('r5:1', kg)}
    truth = [t for _, _, t in base]

    def score(parts):
        return np.concatenate([topk(csls(sum(w * p[j][0] for p, w in parts), sum(w * p[j][1] for p, w in parts)), truth[j])
                               for j in range(len(sims))])
    per = {('不過濾', 0): score([(base, 1)])}
    for src, m in rm.items():
        for wr in R_WEIGHTS:
            per[(src, wr)] = score([(base, 1), (m, wr)])
    up = np.unique(qplayer)
    halves = [np.array([p in set(np.random.default_rng(1500 + r).choice(up, len(up) // 2, replace=False)) for p in qplayer])
              for r in range(5)]

    def cv(cands):
        out = []
        for m in halves:
            tot = 0
            for a in (m, ~m):
                b = max(cands, key=lambda c: per[c][a].mean())
                tot += per[b][~a].sum()
            out.append(tot / len(qplayer))
        return float(np.mean(out)), out
    res, splits = {}, {}
    for src in ('不過濾', 'E4 CNN', 'KataGo Human SL'):
        cands = [c for c in per if c[0] == src]
        res[src], splits[src] = cv(cands)
        bw = max(cands, key=lambda c: per[c].mean())
        print('%-16s 交叉驗證 %.4f | 全體最佳 w_r=%s %.4f | 1/2/3/5 盤 %s' % (
            src, res[src], bw[1], per[bw].mean(), ' '.join('%.3f' % per[bw][qn == n].mean() for n in (1, 2, 3, 5))), flush=True)
    gain = res['KataGo Human SL'] - res['E4 CNN']
    each = np.array(splits['KataGo Human SL']) - np.array(splits['E4 CNN'])
    kg_w = max([c for c in per if c[0] == 'KataGo Human SL'], key=lambda c: per[c].mean())[1]
    go = gain >= THRESH
    print('KataGo − CNN（混合模擬）= %+.4f（5 次切法 %s）→ %s' % (
        gain, ' '.join('%+.4f' % x for x in each), '補完 D' if go else '不補完 D'), flush=True)
    out = {'cv': res, 'kg_minus_cnn': gain, 'kg_minus_cnn_splits': each.tolist(), 'kg_best_w': kg_w,
           'ens': ens, 'w_e': 20, 'go': bool(go)}
    json.dump(out, open(os.environ.get('D_MIXED_OUT', 'logs/d_check_mixed.json'), 'w'), ensure_ascii=False, indent=1)
    if go:
        open(os.environ.get('D_GO_OUT', 'logs/d_go_mixed'), 'w').write('%.4f\n' % gain)
    return out


if __name__ == '__main__':
    main()

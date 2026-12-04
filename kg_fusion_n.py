"""競賽二：依盤數（5/10/15/20）比較 只用 KataGo / 只用 CNN / 融合。

第一層：KataGo 校正模型用訓練玩家 8,000 盤（logs/kg_train8k.npz）訓練（KataGo 沒看過我們的資料，沒有洩漏）。
第二層：融合權重 game_logp = log_softmax(a·KG + b·CNN + c) 只用 holdout 玩家學（CNN 沒看過他們）。
題目：holdout 400 組；其中 200 組補到 20 盤（logs/kg_holdout_ext.npz）→ 5/10/15/20 盤題。
按 holdout 玩家 5 次隨機對半交叉擬合；融合權重與題目 bias 都只在訓練那半學。

  python kg_fusion_n.py [CNN tag，預設 E4_hd]
"""
import sys

import numpy as np
import pandas as pd
import torch

from kg_fusion import Fusion, kg_features
from rank_calib import fit_question_bias
from rank_v2 import expected_score_decision, rank_score

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def load_kg(path, keys):
    import os
    if not os.path.exists(path):
        print('（找不到 %s，略過）' % path)
        return [], np.zeros((0, 43))
    d = np.load(path, allow_pickle=True)
    idx = {k: i for i, k in enumerate(d['ids'])}
    k2 = [k for k in keys if k in idx]
    ii = [idx[k] for k in k2]
    return k2, kg_features(d['sums'][ii], d['cnts'][ii])


def fit_stack(KG, CNN, y, use_kg=True, use_cnn=True):
    """學 a、b（純量）與 c（10 維）：log_softmax(a·KG + b·CNN + c)。"""
    kg, cn, yt = torch.tensor(KG), torch.tensor(CNN), torch.tensor(y)
    a = torch.tensor(1.0 if use_kg else 0.0, requires_grad=use_kg)
    b = torch.tensor(1.0 if use_cnn else 0.0, requires_grad=use_cnn)
    c = torch.zeros(10, requires_grad=True)
    params = [p for p in (a, b, c) if p.requires_grad]
    opt = torch.optim.LBFGS(params, max_iter=200, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(a * kg + b * cn + c, yt)
        loss.backward()
        return loss
    opt.step(closure)
    return float(a), float(b), c.detach().numpy()


def apply_stack(KG, CNN, abc):
    a, b, c = abc
    z = a * KG + b * CNN + c
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def questions(groups):
    """groups: {(player, color): [列號...]} → [(player, n, 列號陣列)]。"""
    qs = []
    for (p, c), idx in groups.items():
        idx = np.array(idx)
        if len(idx) >= 20:
            qs += [(p, 5, idx[i * 5:(i + 1) * 5]) for i in range(4)]
            qs += [(p, 10, idx[:10]), (p, 10, idx[10:20]), (p, 15, idx[:15]), (p, 20, idx[:20])]
        else:
            qs += [(p, 5, idx[:5]), (p, 5, idx[5:10]), (p, 10, idx[:10])]
    return qs


def main(cnn_tag='E4_hd'):
    # 第一層：KataGo 校正模型（訓練玩家 8,000 盤）
    tr = pd.read_csv('rank-packed/kg_train_games.csv')
    tk, tX = load_kg('logs/kg_train8k.npz', list(tr['key']))
    ty = tr.set_index('key').loc[tk, 'rank'].map({r: i for i, r in enumerate(LEVELS)}).values
    kgm = Fusion(use_cnn=False).fit(tX, np.zeros((len(ty), 0)), ty)
    print('第一層 KataGo 校正模型：訓練玩家 %d 盤' % len(ty))

    # holdout：原 4,000 盤 + 補的 2,000 盤
    h = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])
    k1, X1 = load_kg('logs/kg_holdout.npz', list(h['key']))
    k2, X2 = load_kg('logs/kg_holdout_ext.npz', list(h['key']))
    keys = k1 + k2
    X = np.concatenate([X1, X2])
    hh = h.set_index('key').loc[keys].reset_index()
    y = hh['rank'].map({r: i for i, r in enumerate(LEVELS)}).values
    KG = kgm.game_logp(X, np.zeros((len(y), 0)))
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    vr = np.where(meta['player_id'].isin(valp).values)[0]
    pos = {k: i for i, k in enumerate(meta['key'].values[vr])}
    CNN = np.load(f'runs/{cnn_tag}/val_logp.npy')[[pos[k] for k in keys]].astype(np.float64)
    groups = {}
    for i, (p, c) in enumerate(zip(hh['player_id'], hh['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs])
    print('holdout %d 盤；題目數 5/10/15/20 盤 = %s' % (len(y), [int((ns == n).sum()) for n in (5, 10, 15, 20)]))
    players = hh['player_id'].values
    up = np.unique(players)
    methods = {'只用 KataGo': dict(use_cnn=False), '只用 CNN': dict(use_kg=False), '融合': {}}
    scores = {m: [] for m in methods}
    weights = {m: [] for m in methods}
    for rep in range(5):
        rng = np.random.default_rng(200 + rep)
        half = set(rng.choice(up, len(up) // 2, replace=False))
        gfold = np.array([p in half for p in players])
        qfold = np.array([p in half for p, _, _ in qs])
        for m, kw in methods.items():
            sc = np.zeros(len(qs))
            for f in (True, False):
                abc = fit_stack(KG[gfold == f], CNN[gfold == f], y[gfold == f], **kw)
                weights[m].append(abc[:2])
                glp = apply_stack(KG, CNN, abc)
                M = np.stack([glp[i].mean(0) for _, _, i in qs])
                Y = np.array([y[i[0]] for _, _, i in qs])
                bias = fit_question_bias(M[qfold == f], Y[qfold == f], 'es_t4')
                te = qfold != f
                sc[te] = rank_score(expected_score_decision((M[te] + bias) * 4), Y[te])
            scores[m].append(sc)
    print('\n%-12s %8s %8s %8s %8s | %8s | 權重 a(KataGo), b(CNN)' % ('方法', '5 盤', '10 盤', '15 盤', '20 盤', '四種平均'))
    for m in methods:
        S = np.array(scores[m])                        # (5 次, 題目)
        per_n = [S[:, ns == n].mean() for n in (5, 10, 15, 20)]
        w = np.array(weights[m]).mean(0)
        print('%-12s %8.4f %8.4f %8.4f %8.4f | %8.4f | a=%.2f b=%.2f' % ((m,) + tuple(per_n) + (np.mean(per_n), w[0], w[1])))
    # 融合 vs 只用 KataGo 的逐次差（看是否穩定）
    for n in (5, 10, 15, 20):
        d = [(np.array(scores['融合'])[r, ns == n] - np.array(scores['只用 KataGo'])[r, ns == n]).mean() for r in range(5)]
        print('  %2d 盤：融合 − 只用 KataGo = %+.4f（5 次切分的標準差 %.4f）' % (n, np.mean(d), np.std(d)))


if __name__ == '__main__':
    main(*sys.argv[1:])

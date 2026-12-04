"""分析 kg_rank.py probe 的結果（logs/kg_probe.npz）。"""
import json
import math

import numpy as np
import pandas as pd
import torch

from kg_rank import LEVELS, PROFILES

INV_E = 1 / math.e


def rank_score(pred, true):
    d = np.abs(np.asarray(pred) - np.asarray(true))
    return np.where(d == 0, 1.0, np.where(d == 1, INV_E, 0.0))


def fit_lr(X, y, l2=1e-2, epochs=400):
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    W = torch.zeros(X.shape[1], 10, requires_grad=True)
    b = torch.zeros(10, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=epochs, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt @ W + b, yt) + l2 * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def main():
    d = np.load('logs/kg_probe.npz', allow_pickle=True)
    sums, cnts = d['sums'], d['cnts']          # (G, P, 3), (G, 3)
    y = np.array([LEVELS.index(r) for r in d['rank']])
    players = d['player']
    tot = sums.sum(2) / np.maximum(cnts.sum(1, keepdims=True), 1)       # 每手平均 log 機率 (G, P)

    # 1) 直接對應：每盤最像的 profile
    best = tot.argmax(1)
    ct = pd.crosstab(pd.Series([LEVELS[i] for i in y], name='真實'),
                     pd.Series([PROFILES[i] for i in best], name='KataGo 最像'))
    ct = ct.reindex(index=LEVELS, columns=[p for p in PROFILES if p in ct.columns]).fillna(0).astype(int)
    print('=== 每盤最像的 KataGo 等級（列 = 真實等級）===')
    print(ct.to_string())
    med = pd.Series(best).groupby(y).median()
    print('各真實等級的「最像 profile」中位數：', {LEVELS[k]: PROFILES[int(v)] for k, v in med.items()})
    # 以「每盤最像 profile 的序號」和真實等級的 Spearman 相關
    rk = lambda a: pd.Series(a).rank().values
    print('Spearman 相關（最像 profile vs 真實等級）：%.3f' % np.corrcoef(rk(best), rk(y))[0, 1])
    # 用 profile 的 log 機率曲線求「期望等級」（softmax 加權）比較平滑
    w = np.exp(log_softmax(tot * 50))
    exp_rank = (w * np.arange(len(PROFILES))).sum(1)
    print('Spearman 相關（期望 profile vs 真實等級）：%.3f' % np.corrcoef(rk(exp_rank), rk(y))[0, 1])

    # 2) 校正模型：留一位玩家交叉驗證
    feats = {
        'avg': tot - tot.max(1, keepdims=True),
        'avg+phase': np.concatenate([tot - tot.max(1, keepdims=True)] + [
            (sums[:, :, k] / np.maximum(cnts[:, k:k + 1], 1)) - (sums[:, :, k] / np.maximum(cnts[:, k:k + 1], 1)).max(1, keepdims=True)
            for k in range(3)], 1),
    }
    res = {}
    uniq = np.unique(players)
    for name, X in feats.items():
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        game_lp = np.zeros((len(y), 10))
        for p in uniq:
            te = players == p
            W, b = fit_lr(X[~te], y[~te])
            game_lp[te] = log_softmax(X[te] @ W + b)
        acc = (game_lp.argmax(1) == y).mean()
        within1 = (np.abs(game_lp.argmax(1) - y) <= 1).mean()
        # 題目：每位玩家 5 盤 = 1 題，log 機率加總後 argmax
        qp, qt = [], []
        for p in uniq:
            m = players == p
            qp.append(game_lp[m].sum(0).argmax())
            qt.append(y[m][0])
        q = rank_score(qp, qt).mean()
        res[name] = {'game_acc': acc, 'game_within1': within1, 'q5_score': q, 'q5_exact': float(np.mean(np.array(qp) == np.array(qt)))}
        print('校正模型 %-10s 單盤準確率 %.3f（±1 級內 %.3f）| 5 盤題分數 %.3f（完全猜中 %.3f），60 題' % (
            name, acc, within1, q, res[name]['q5_exact']))

    # 3) 同一批棋局上的 E1 CNN
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    val_rows = np.where(meta['player_id'].isin(valp).values)[0]
    pos = {meta['key'].values[r]: i for i, r in enumerate(val_rows)}
    for tag in ('E1_base', 'E2_color'):
        try:
            vlp = np.load(f'runs/{tag}/val_logp.npy')
        except FileNotFoundError:
            continue
        lp = vlp[[pos[k] for k in d['key']]]
        qp, qt = [], []
        for p in uniq:
            m = players == p
            qp.append(lp[m].mean(0).argmax())
            qt.append(y[m][0])
        print('同一批 60 題，%s CNN：單盤準確率 %.3f | 5 盤題分數 %.3f' % (
            tag, (lp.argmax(1) == y).mean(), rank_score(qp, qt).mean()))
    json.dump({k: {kk: float(vv) for kk, vv in v.items()} for k, v in res.items()},
              open('logs/kg_probe_result.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

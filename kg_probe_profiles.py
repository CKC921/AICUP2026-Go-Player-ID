"""競賽二：等級設定（profile）組合的免 GPU 初步檢查。用 11/16 的 300 盤 probe（60 位驗證玩家 × 5 盤，20 個 profile）。

基準 = 正式的 10 個（RUN_PROFILES）；比較加入 3d、5d、6d、7d、9d 的各種組合。
特徵 = kg_features（同正式版），校正模型 = logistic regression，留一位玩家交叉驗證（每次約 295 盤訓練）。
報告：整體與 3D–6D 的單盤分數（中 1、差一級 1/e）、準確率、±1 級、log 損失；5 盤題分數（60 題 / 3D–6D 24 題）；
3D–6D 單盤分數相對基準的差距與按玩家 bootstrap 95% 區間。樣本小，只當方向參考。
  python kg_probe_profiles.py
"""
import numpy as np

from kg_analyze import fit_lr, log_softmax, rank_score
from kg_fusion import kg_features
from kg_rank import LEVELS, PROFILES, RUN_PROFILES

BASE = list(RUN_PROFILES)
COMBOS = [
    ('基準 10 個', []),
    ('+3d', ['3d']), ('+5d', ['5d']), ('+6d', ['6d']), ('+7d', ['7d']), ('+9d', ['9d']),
    ('+3d+5d', ['3d', '5d']),
    ('+5d+7d+9d', ['5d', '7d', '9d']),
    ('+3d+5d+7d+9d', ['3d', '5d', '7d', '9d']),
    ('+3d+5d+6d+7d+9d', ['3d', '5d', '6d', '7d', '9d']),
    ('全部 20 個', [p for p in PROFILES if p not in BASE]),
]


def evaluate(sums, cnts, y, players, cols, l2):
    X = kg_features(sums[:, cols], cnts)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    lp = np.zeros((len(y), 10))
    for p in np.unique(players):
        te = players == p
        W, b = fit_lr(X[~te], y[~te], l2=l2)
        lp[te] = log_softmax(X[te] @ W + b)
    return lp


def main():
    d = np.load('logs/kg_probe.npz', allow_pickle=True)
    sums, cnts = d['sums'], d['cnts']
    y = np.array([LEVELS.index(r) for r in d['rank']])
    players = d['player']
    hi = y >= LEVELS.index('3D')
    up = np.unique(players)
    print('probe：%d 盤、%d 位玩家；3D–6D %d 盤（%d 人）' % (len(y), len(up), hi.sum(), len(np.unique(players[hi]))))
    for l2 in (1e-2, 3e-2):
        print('\n=== l2 = %g ===' % l2)
        print('%-18s %4s | %-30s | %-38s | %s' % ('組合', '維度', '整體：單盤分數 / log 損失 / 5 盤題',
                                              '3D–6D：單盤分數 / 準確率 / ±1 / log 損失', '3D–6D 單盤分數差（95%）'))
        base_sc = None
        rng = np.random.default_rng(0)
        for name, extra in COMBOS:
            cols = [PROFILES.index(p) for p in BASE + extra]
            lp = evaluate(sums, cnts, y, players, cols, l2)
            pred = lp.argmax(1)
            sc = rank_score(pred, y)
            nll = -lp[np.arange(len(y)), y]
            qp, qt, qh = [], [], []
            for p in up:
                m = players == p
                qp.append(lp[m].sum(0).argmax()); qt.append(y[m][0]); qh.append(y[m][0] >= 6)
            qs = rank_score(qp, qt); qh = np.array(qh)
            if base_sc is None:
                base_sc = sc
                diff = ''
            else:
                dd = sc - base_sc
                idx = [np.where((players == p) & hi)[0] for p in np.unique(players[hi])]
                boots = [np.concatenate([idx[i] for i in rng.choice(len(idx), len(idx))]) for _ in range(1000)]
                bs = [dd[b].mean() for b in boots]
                diff = '%+.3f（%+.3f～%+.3f）' % (dd[hi].mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5))
            print('%-18s %4d | %.3f / %.3f / %.3f（3D–6D %.3f） | %.3f / %.3f / %.3f / %.3f | %s' % (
                name, len(cols) * 4 + 3, sc.mean(), nll.mean(), qs.mean(), qs[qh].mean(),
                sc[hi].mean(), (pred[hi] == y[hi]).mean(), (np.abs(pred[hi] - y[hi]) <= 1).mean(), nll[hi].mean(), diff),
                flush=True)


if __name__ == '__main__':
    main()

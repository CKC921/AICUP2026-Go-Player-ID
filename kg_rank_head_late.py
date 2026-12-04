"""競賽二：等級 attention head（trunk_rank_head.py）的 late fusion（CPU）。kg3 完全不動。
  python kg_rank_head_late.py R1   → logs/rank_head_late_R1.json（pass = 整體 ≥ +0.01、各盤數與對手偏弱子集不退步）
（以下為原 kg_trunk_late.py 的說明）

主幹特徵分類器：只用目標玩家落子的主幹特徵（每盤平均 + 標準差 768 維）→ 標準化 + PCA k 維 → logistic regression。
  k、l2 只在第一批 8,000 盤內部按玩家 5 折挑（單盤 log 損失），再用全部 8,000 盤訓練。
題目分數：M = mean(kg3 每盤 log 機率) + λ · mean(主幹分類器每盤 log 機率)，es_t4。
λ 在 holdout 上按玩家分兩半交叉驗證（5 次，一半挑、一半評、互換）。
判斷：整體 +0.01 以上、5/10/15/20 盤都不退步、對手偏弱子集不退步 → 寫 logs/trunk_late.json 的 pass。
  python kg_trunk_late.py
"""
import json

import numpy as np

from kg_check_n import load
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_trunk import PCA
from rank_v2 import expected_score_decision, rank_score

LAMBDAS = (0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)


def main():
    import sys
    tag = sys.argv[1]
    z_ = lambda n: np.zeros((n, 0))
    Xt, _, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    mk = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y)          # kg3 的校正模型（完全不動）
    hz = np.load('logs/rank_head_%s_holdout.npz' % tag, allow_pickle=True)
    Hm = {k: v for k, v in zip(hz['ids'], hz['logp']) if np.isfinite(v).all()}
    # 2) holdout
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    hk = np.array([kk in Hm for kk in hg['key']])
    print('holdout %d 盤，其中 %d 盤有等級 head 的 log 機率' % (len(hk), hk.sum()), flush=True)
    hXt, hXm, hy, hg = hXt[hk], hXm[hk], hy[hk], hg[hk].reset_index(drop=True)
    K = mk.game_logp(hXm, z_(len(hy)))                 # kg3：合併證據
    Tl = np.stack([Hm[kk] for kk in hg['key']])        # 等級 head：只看目標
    print('holdout 單盤 log 損失：kg3 %.4f、等級 head %.4f' % (
        -K[np.arange(len(hy)), hy].mean(), -Tl[np.arange(len(hy)), hy].mean()), flush=True)
    O = {}
    for p in ('logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'):
        d = np.load(p, allow_pickle=True); O.update({kk: (s_, c_) for kk, s_, c_ in zip(d['ids'], d['sums'], d['cnts'])})
    oX = kg_features(np.stack([O[kk][0] for kk in hg['key']]), np.stack([O[kk][1] for kk in hg['key']]))
    er = lambda X: (np.exp(mk.game_logp(X, z_(len(X)))) * np.arange(10)).sum(1)
    gap = er(oX) - er(hXt)
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); qp = np.array([p for p, _, _ in qs])
    Y = np.array([hy[i[0]] for _, _, i in qs]); weak = np.array([gap[i].mean() for _, _, i in qs]) < 0
    Km = np.stack([K[i].mean(0) for _, _, i in qs]); Tq = np.stack([Tl[i].mean(0) for _, _, i in qs])
    per = {lam: rank_score(expected_score_decision((Km + lam * Tq) * 4), Y) for lam in LAMBDAS}
    for lam in LAMBDAS:
        print('  λ=%-5g 5/10/15/20 盤 %s | 整體 %.4f' % (
            lam, ' '.join('%.4f' % per[lam][ns == n].mean() for n in (5, 10, 15, 20)), per[lam].mean()), flush=True)
    # 3) λ 交叉驗證（按玩家分兩半）
    upq = np.unique(qp); cvsc = np.zeros(len(qs)); picks = []
    for rep in range(5):
        half = set(np.random.default_rng(1300 + rep).choice(upq, len(upq) // 2, replace=False))
        m = np.array([p in half for p in qp])
        for a in (m, ~m):
            lam = max(LAMBDAS, key=lambda l: per[l][a].mean())
            picks.append(lam)
            cvsc[~a] += per[lam][~a] / 5
    base = per[0]; d = cvsc - base
    pn = [float(d[ns == n].mean()) for n in (5, 10, 15, 20)]
    idx = [np.where(qp == p)[0] for p in upq]; rng = np.random.default_rng(1)
    boots = [d[np.concatenate([idx[i] for i in rng.choice(len(idx), len(idx))])].mean() for _ in range(500)]
    ok = d.mean() >= 0.01 and min(pn) >= 0 and d[weak].mean() >= 0
    print('kg3（基準）         5/10/15/20 盤 %s | 整體 %.4f' % (' '.join('%.4f' % base[ns == n].mean() for n in (5, 10, 15, 20)), base.mean()))
    print('kg3 + λ·等級 head  交叉驗證差距 %s | 整體 %+.4f（%+.4f～%+.4f）| 對手偏弱 %+.4f | 3D–6D %+.4f | 挑到的 λ %s → %s' % (
        ' '.join('%+.4f' % x for x in pn), d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5),
        d[weak].mean(), d[Y >= 6].mean(), picks, '符合' if ok else '不符合'), flush=True)
    json.dump({'tag': tag, 'picks': picks, 'best_lambda': float(max(LAMBDAS, key=lambda l: per[l].mean())), 'diff_per_n': pn, 'diff_all': float(d.mean()),
               'diff_weak': float(d[weak].mean()), 'diff_3D6D': float(d[Y >= 6].mean()), 'pass': bool(ok)},
              open('logs/rank_head_late_%s.json' % tag, 'w'), ensure_ascii=False, indent=1)
    print('判斷：%s' % ('採用' if ok else '不採用'), flush=True)


if __name__ == '__main__':
    main()

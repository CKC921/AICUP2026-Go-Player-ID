"""競賽二：主幹特徵退步的原因檢查（CPU）。holdout 分盤數 5/10/15/20，和 kg_trunk.py decide 同一批題目。

  (1) kg3（預設 l2）
  (2) 新流程拿掉主幹特徵（l2 = decide 挑的值；l2 相同時和 (1) 完全一樣）
  (3) 新流程（kg3 + 主幹特徵，= decide 的結果）
  (4) kg2：測試只用目標落子（不合併對手）
  (5) kg2 + 主幹特徵（測試只用目標）
另外報 holdout 單盤 log 損失（只用目標 vs 加主幹特徵），對照 decide 時的內部交叉驗證。
  python kg_trunk_ablate.py     → logs/kg_trunk_ablate.json
"""
import json

import numpy as np

from kg_check_n import load
from kg_fusion import Fusion
from kg_fusion_n import questions
from kg_trunk import PCA, build
from rank_v2 import expected_score_decision, rank_score


def main():
    dec = json.load(open('logs/trunk_decision.json'))
    k, l2 = dec['k'], dec['l2']
    z_ = lambda n: np.zeros((n, 0))
    tz = np.load('logs/kg_trunk.npz', allow_pickle=True)
    Tm = dict(zip(tz['ids'], tz['feat'].astype(np.float32)))
    Xt, Xm, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    keep = np.array([kk in Tm for kk in g['key']]); Xt, y, g = Xt[keep], y[keep], g[keep].reset_index(drop=True)
    Ttr = np.stack([Tm[kk] for kk in g['key']])
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    hk = np.array([kk in Tm for kk in hg['key']]); hXt, hXm, hy, hg = hXt[hk], hXm[hk], hy[hk], hg[hk].reset_index(drop=True)
    Th = np.stack([Tm[kk] for kk in hg['key']])
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs])
    Y = np.array([hy[i[0]] for _, _, i in qs])
    pca = PCA().fit(Ttr, k)
    m_kg3 = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y)
    m_l2 = Fusion(use_cnn=False, l2=l2).fit(Xt, z_(len(y)), y)
    m_tr = Fusion(use_cnn=False, l2=l2).fit(build(Xt, Ttr, pca), z_(len(y)), y)
    variants = {
        '(1) kg3': (m_kg3, hXm),
        '(2) 新流程拿掉主幹特徵': (m_l2, hXm),
        '(3) kg3 + 主幹特徵': (m_tr, build(hXm, Th, pca)),
        '(4) kg2（測試只用目標）': (m_kg3, hXt),
        '(5) kg2 + 主幹特徵': (m_tr, build(hXt, Th, pca)),
    }
    res = {}
    print('%-24s %7s %7s %7s %7s | %7s | 單盤 log 損失' % ('做法', '5 盤', '10 盤', '15 盤', '20 盤', '整體'))
    for name, (m, X) in variants.items():
        glp = m.game_logp(X, z_(len(X)))
        M = np.stack([glp[i].mean(0) for _, _, i in qs])
        sc = rank_score(expected_score_decision(M * 4), Y)
        per = [float(sc[ns == n].mean()) for n in (5, 10, 15, 20)]
        nll = float(-glp[np.arange(len(hy)), hy].mean())
        res[name] = {'per_n': per, 'all': float(sc.mean()), 'nll': nll}
        print('%-24s %s | %.4f | %.4f' % (name, ' '.join('%7.4f' % x for x in per), sc.mean(), nll), flush=True)
    json.dump(res, open('logs/kg_trunk_ablate.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

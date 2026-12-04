"""競賽二：「對手強度分布和測試題一致」的 holdout 評估（CPU，不使用任何測試答案）。

每題的對手強度 = KataGo 估計的「對手 − 目標」期望等級差（kg3 校正模型分別套在目標、對手落子上，各盤平均）。
測試題也算同一個量（只用 KataGo 特徵）→ 依盤數（5/10/15/20）分開，用 10 個分位數區間做密度比，
holdout 題目的權重 = 測試題在該區間的比例 / holdout 在該區間的比例。加權平均分數 = 新評估。
評估：kg3、kg4（合併證據訓練）、R1 late fusion（λ 用加權分數按玩家兩半交叉驗證）
檢查：新評估也顯示 kg4 < kg3（Public kg4 0.6927 < kg3 0.7113）→ 這個評估比較貼近測試題
  python kg_eval_reweight.py [R1]
"""
import json
import sys

import numpy as np

from kg_check_n import load
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision, rank_score

LAMBDAS = (0, 0.05, 0.1, 0.2, 0.3, 0.5)


def main(tag=None):
    z_ = lambda n: np.zeros((n, 0))
    Xt, Xm, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    m3 = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y)       # kg3：目標訓練
    m4 = Fusion(use_cnn=False).fit(Xm, z_(len(y)), y)       # kg4：合併證據訓練
    er = lambda X: (np.exp(m3.game_logp(X, z_(len(X)))) * np.arange(10)).sum(1)
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    O = {}
    for p in ('logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'):
        d = np.load(p, allow_pickle=True); O.update({k: (s, c) for k, s, c in zip(d['ids'], d['sums'], d['cnts'])})
    oX = kg_features(np.stack([O[k][0] for k in hg['key']]), np.stack([O[k][1] for k in hg['key']]))
    hgap = er(oX) - er(hXt)
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); qp = np.array([p for p, _, _ in qs])
    Y = np.array([hy[i[0]] for _, _, i in qs])
    qgap = np.array([hgap[i].mean() for _, _, i in qs])
    # 測試題的對手強度（只用 KataGo 特徵）
    t = np.load('logs/kg_rank_test.npz', allow_pickle=True); o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
    oi = {k: i for i, k in enumerate(o['ids'])}; ii = [oi[k] for k in t['ids']]
    tg = er(kg_features(o['sums'][ii], o['cnts'][ii])) - er(kg_features(t['sums'], t['cnts']))
    tq = np.array([i.split('#')[0] for i in t['ids']])
    tn = {q: (tq == q).sum() for q in np.unique(tq)}
    tgap = {q: tg[tq == q].mean() for q in tn}
    print('對手 − 目標（KataGo 期望等級差）題目平均：holdout %+.3f、測試題 %+.3f' % (qgap.mean(), np.mean(list(tgap.values()))), flush=True)
    w = np.zeros(len(qs))
    for n in (5, 10, 15, 20):
        m = ns == n
        tv = np.array([tgap[q] for q in tn if tn[q] == n])
        edges = np.quantile(qgap[m], np.linspace(0, 1, 11)); edges[0], edges[-1] = -np.inf, np.inf
        hb = np.digitize(qgap[m], edges[1:-1]); tb = np.digitize(tv, edges[1:-1])
        ph = np.bincount(hb, minlength=10) / m.sum(); pt = (np.bincount(tb, minlength=10) + 0.5) / (len(tv) + 5)
        w[m] = (pt / ph)[hb]
        print('  %2d 盤：holdout %d 題、測試題 %d 題；測試題落在 10 個區間的比例 %s' % (
            n, m.sum(), len(tv), ' '.join('%.2f' % x for x in pt)), flush=True)
    w = w / w.mean()
    print('權重：最小 %.2f、最大 %.2f、有效樣本數 %.0f / %d；加權後 holdout 對手 − 目標 %+.3f' % (
        w.min(), w.max(), w.sum() ** 2 / (w ** 2).sum(), len(w), (w * qgap).sum() / w.sum()), flush=True)
    wm = lambda sc, m=None: float((sc * w)[m].sum() / w[m].sum()) if m is not None else float((sc * w).sum() / w.sum())

    def score(glp):
        M = np.stack([glp[i].mean(0) for _, _, i in qs])
        return rank_score(expected_score_decision(M * 4), Y)
    sc = {'kg3': score(m3.game_logp(hXm, z_(len(hy)))), 'kg4': score(m4.game_logp(hXm, z_(len(hy))))}
    res = {}
    print('\n%-10s | %-36s | %-36s' % ('做法', '原本的 holdout（5/10/15/20 盤｜整體）', '對手強度和測試題一致（加權）'))
    for k, v in sc.items():
        a = [v[ns == n].mean() for n in (5, 10, 15, 20)]
        b = [wm(v, ns == n) for n in (5, 10, 15, 20)]
        res[k] = {'plain': float(v.mean()), 'weighted': wm(v), 'weighted_per_n': b}
        print('%-10s | %s｜%.4f | %s｜%.4f' % (k, ' '.join('%.3f' % x for x in a), v.mean(), ' '.join('%.3f' % x for x in b), wm(v)), flush=True)
    d = sc['kg4'] - sc['kg3']
    print('kg4 − kg3：原本 %+.4f、加權 %+.4f（Public 實際 −0.0186）→ %s' % (
        d.mean(), wm(d), '新評估方向和 Public 一致' if wm(d) < 0 else '新評估方向和 Public 不一致'), flush=True)
    res['kg4_minus_kg3'] = {'plain': float(d.mean()), 'weighted': wm(d)}
    if tag:
        hz = np.load('logs/rank_head_%s_holdout.npz' % tag, allow_pickle=True)
        H = dict(zip(hz['ids'], hz['logp']))
        K = m3.game_logp(hXm, z_(len(hy))); Hl = np.stack([H[k] for k in hg['key']])
        Km = np.stack([K[i].mean(0) for _, _, i in qs]); Hq = np.stack([Hl[i].mean(0) for _, _, i in qs])
        per = {l: rank_score(expected_score_decision((Km + l * Hq) * 4), Y) for l in LAMBDAS}
        up = np.unique(qp); cvs = np.zeros(len(qs)); picks = []
        for rep in range(5):
            half = set(np.random.default_rng(1300 + rep).choice(up, len(up) // 2, replace=False))
            m = np.array([p in half for p in qp])
            for a in (m, ~m):
                l = max(LAMBDAS, key=lambda l: wm(per[l], a)); picks.append(l)
                cvs[~a] += per[l][~a] / 5
        dd = cvs - sc['kg3']
        pn = [wm(dd, ns == n) for n in (5, 10, 15, 20)]
        print('\n%s late fusion（λ 用加權分數交叉驗證，挑到 %s）：加權差距 5/10/15/20 盤 %s｜整體 %+.4f；原本的 holdout 整體 %+.4f' % (
            tag, picks, ' '.join('%+.4f' % x for x in pn), wm(dd), dd.mean()), flush=True)
        for l in LAMBDAS:
            print('  λ=%-4g 加權整體 %.4f（原本 %.4f）' % (l, wm(per[l]), per[l].mean()), flush=True)
        res[tag] = {'weighted_cv_gain': wm(dd), 'weighted_per_n': pn, 'plain_cv_gain': float(dd.mean()), 'picks': picks,
                    'pass': bool(wm(dd) >= 0.01 and min(pn) >= 0)}
    json.dump(res, open('logs/kg_eval_reweight.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:2])

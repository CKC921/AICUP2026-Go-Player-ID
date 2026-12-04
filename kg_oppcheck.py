"""競賽二：「測試題的對手和目標等級配得比較近」假設（Kai 11/19，CPU，規則事先定好）。

每盤的「對手 − 目標」= kg3 校正模型（第一批 8,000 盤）估的對手期望等級 − 目標期望等級。
(a) holdout vs 測試題（public、private 分開）：題目平均差距的平均、標準差、|平均差距|、每題內各盤差距的標準差；
    依盤數（5/10/15/20）分開算再等權平均（測試題每種盤數各 100 題），避免盤數組成不同造成假差異
(b) 每種盤數各自用「|平均差距| × 題內標準差」的 4×4 分位數格子做密度比，把 holdout 題目加權成測試題的分布（public、private 各一次）；
    重新評估 kg2（只用目標）、kg3、kg4、kg6（kg3 + 0.2·R1b）
(c) 通過（用 public 加權）：kg4 − kg3 ≤ 0、kg6 − kg3 ≤ 0、kg3 − kg2 的增益 > 原本的 holdout（同樣依盤數等權、不加權）
(d) 通過才做：kg3 但對手證據權重 w = 1.25 / 1.5 / 2（加權評估 ≥ +0.005、各盤數都不退步）；R1 套用在對手落子只估計 GPU 時間
  python kg_oppcheck.py   → logs/kg_oppcheck.json
"""
import json

import numpy as np
import pandas as pd

from kg_check_n import load
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from rank_v2 import expected_score_decision, rank_score

z_ = lambda n: np.zeros((n, 0))
NS = (5, 10, 15, 20)


def main():
    out = {}
    Xt, Xm, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    m3 = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y); m4 = Fusion(use_cnn=False).fit(Xm, z_(len(y)), y)
    er = lambda X: (np.exp(m3.game_logp(X, z_(len(X)))) * np.arange(10)).sum(1)
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    T, O = {}, {}
    for p in ('logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'):
        d = np.load(p, allow_pickle=True); T.update({k: (s, c) for k, s, c in zip(d['ids'], d['sums'], d['cnts'])})
    for p in ('logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'):
        d = np.load(p, allow_pickle=True); O.update({k: (s, c) for k, s, c in zip(d['ids'], d['sums'], d['cnts'])})
    ts = np.stack([T[k][0] for k in hg['key']]); tc = np.stack([T[k][1] for k in hg['key']])
    os_ = np.stack([O[k][0] for k in hg['key']]); oc = np.stack([O[k][1] for k in hg['key']])
    hgap = er(kg_features(os_, oc)) - er(hXt)
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); qp = np.array([p for p, _, _ in qs]); Y = np.array([hy[i[0]] for _, _, i in qs])
    hm = np.array([hgap[i].mean() for _, _, i in qs]); hs = np.array([hgap[i].std() for _, _, i in qs])
    # 測試題
    t = np.load('logs/kg_rank_test.npz', allow_pickle=True); o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
    oi = {k: i for i, k in enumerate(o['ids'])}; ii = [oi[k] for k in t['ids']]
    tgap = er(kg_features(o['sums'][ii], o['cnts'][ii])) - er(kg_features(t['sums'], t['cnts']))
    tq = np.array([i.split('#')[0] for i in t['ids']])
    test = {}
    for sp, pre in (('public', 'pub_'), ('private', 'priv_')):
        qq = sorted({q for q in tq if q.startswith(pre)})
        test[sp] = {'n': np.array([(tq == q).sum() for q in qq]), 'm': np.array([tgap[tq == q].mean() for q in qq]),
                    's': np.array([tgap[tq == q].std() for q in qq])}
    # (a)
    eq = lambda v, nn: float(np.mean([v[nn == n].mean() for n in NS]))
    eqstd = lambda v, nn: float(np.mean([v[nn == n].std() for n in NS]))
    print('=== (a) 「對手 − 目標」（依盤數分開、等權平均）===', flush=True)
    print('%-10s %12s %16s %14s %16s' % ('', '平均差距', '題目平均的標準差', '|平均差距|', '題內各盤標準差'))
    rows = [('holdout', hm, hs, ns)] + [(sp, test[sp]['m'], test[sp]['s'], test[sp]['n']) for sp in ('public', 'private')]
    out['a'] = {}
    for name, m, s, nn in rows:
        r = {'mean': eq(m, nn), 'sd_of_mean': eqstd(m, nn), 'abs': eq(np.abs(m), nn), 'within_sd': eq(s, nn)}
        out['a'][name] = r
        print('%-10s %+12.3f %16.3f %14.3f %16.3f' % (name, r['mean'], r['sd_of_mean'], r['abs'], r['within_sd']), flush=True)
    for n in NS:
        print('  %2d 盤：holdout |差距| %.3f、題內標準差 %.3f｜public %.3f / %.3f｜private %.3f / %.3f' % (
            n, np.abs(hm[ns == n]).mean(), hs[ns == n].mean(), np.abs(test['public']['m'][test['public']['n'] == n]).mean(),
            test['public']['s'][test['public']['n'] == n].mean(), np.abs(test['private']['m'][test['private']['n'] == n]).mean(),
            test['private']['s'][test['private']['n'] == n].mean()), flush=True)
    # 分數
    z = np.load('logs/rank_head_R1b_holdout.npz', allow_pickle=True); H = dict(zip(z['ids'], z['logp']))
    gm = lambda A: np.stack([A[i].mean(0) for _, _, i in qs])
    M2, M3, M4 = gm(m3.game_logp(hXt, z_(len(hy)))), gm(m3.game_logp(hXm, z_(len(hy)))), gm(m4.game_logp(hXm, z_(len(hy))))
    MR = gm(np.stack([H[k] for k in hg['key']]))
    sc = {'kg2': rank_score(expected_score_decision(M2 * 4), Y), 'kg3': rank_score(expected_score_decision(M3 * 4), Y),
          'kg4': rank_score(expected_score_decision(M4 * 4), Y), 'kg6': rank_score(expected_score_decision((M3 + 0.2 * MR) * 4), Y)}

    def weights(sp):
        w = np.zeros(len(ns))
        for n in NS:
            m = ns == n
            tm = test[sp]['n'] == n
            ea = np.quantile(np.abs(hm[m]), [0, .25, .5, .75, 1]); es = np.quantile(hs[m], [0, .25, .5, .75, 1])
            ea[0] = es[0] = -np.inf; ea[-1] = es[-1] = np.inf
            hb = (np.digitize(np.abs(hm[m]), ea[1:-1]) * 4 + np.digitize(hs[m], es[1:-1]))
            tb = (np.digitize(np.abs(test[sp]['m'][tm]), ea[1:-1]) * 4 + np.digitize(test[sp]['s'][tm], es[1:-1]))
            ph = np.bincount(hb, minlength=16) / m.sum(); pt = (np.bincount(tb, minlength=16) + 0.5) / (tm.sum() + 8)
            w[m] = (pt / np.maximum(ph, 1e-9))[hb]
            w[m] /= w[m].sum()                       # 每種盤數總權重相同（測試題每種盤數各 100 題）
        return w
    W = {'原本（依盤數等權）': np.array([1.0 / (ns == n).sum() for n in ns])}
    W['public 加權'] = weights('public'); W['private 加權'] = weights('private')
    ess = lambda w: w.sum() ** 2 / (w ** 2).sum()
    print('\n=== (b) 加權評估（kg2 / kg3 / kg4 / kg6）===', flush=True)
    out['b'] = {}
    for name, w in W.items():
        wm = lambda s: float((s * w).sum() / w.sum())
        r = {k: wm(v) for k, v in sc.items()}
        out['b'][name] = r
        print('%-16s 有效樣本 %4.0f｜kg2 %.4f｜kg3 %.4f（kg3 − kg2 %+.4f）｜kg4 − kg3 %+.4f｜kg6 − kg3 %+.4f' % (
            name, ess(w), r['kg2'], r['kg3'], r['kg3'] - r['kg2'], r['kg4'] - r['kg3'], r['kg6'] - r['kg3']), flush=True)
    print('（參考：原本 holdout 不等權 kg3 − kg2 %+.4f；Public 實際 kg3 − kg2 +0.114、kg4 − kg3 −0.019、kg6 − kg3 −0.0145）' % (
        (sc['kg3'] - sc['kg2']).mean()), flush=True)
    # (c)
    b0, bp = out['b']['原本（依盤數等權）'], out['b']['public 加權']
    c1, c2, c3 = bp['kg4'] - bp['kg3'] <= 0, bp['kg6'] - bp['kg3'] <= 0, (bp['kg3'] - bp['kg2']) > (b0['kg3'] - b0['kg2'])
    ok = c1 and c2 and c3
    print('\n=== (c) 通過條件（public 加權）：kg4 ≤ kg3 %s｜kg6 ≤ kg3 %s｜kg3 − kg2 增益大於原本 %s → %s ===' % (
        '✓' if c1 else '✗', '✓' if c2 else '✗', '✓' if c3 else '✗', '通過' if ok else '沒通過（照規則停，競賽二維持 kg3）'), flush=True)
    out['c'] = {'kg4_le_kg3': bool(c1), 'kg6_le_kg3': bool(c2), 'gain_bigger': bool(c3), 'pass': bool(ok)}
    # (d)
    if ok:
        print('\n=== (d) kg3 但對手證據權重 w（加權評估）===', flush=True)
        out['d'] = {}
        for wo in (1.0, 1.25, 1.5, 2.0):
            X = kg_features(ts + wo * os_, tc + wo * oc); X[:, -3:] = np.log1p(tc)
            Mw = gm(m3.game_logp(X, z_(len(hy)))); s_ = rank_score(expected_score_decision(Mw * 4), Y)
            r = {}
            for name in ('public 加權', 'private 加權'):
                w = W[name]; dlt = s_ - sc['kg3']
                pn = [float((dlt * w)[ns == n].sum() / w[ns == n].sum()) for n in NS]
                r[name] = {'gain': float((dlt * w).sum() / w.sum()), 'per_n': pn}
            out['d'][wo] = r
            print('  w=%-5g public 加權 %+.4f（5/10/15/20 盤 %s）｜private 加權 %+.4f（%s）' % (
                wo, r['public 加權']['gain'], ' '.join('%+.4f' % x for x in r['public 加權']['per_n']),
                r['private 加權']['gain'], ' '.join('%+.4f' % x for x in r['private 加權']['per_n'])), flush=True)
        print('  R1 套用在對手落子：需要補抽 holdout 6,000 盤 + 測試題 10,000 盤「對手一方」的每手主幹向量，約 1.6 萬盤 → GPU 約 40–50 分（排在 kata1 之後）', flush=True)
    json.dump(out, open('logs/kg_oppcheck.json', 'w'), ensure_ascii=False, indent=1, default=str)


if __name__ == '__main__':
    main()

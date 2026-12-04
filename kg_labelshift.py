"""競賽二：考慮「等級組成不同」（label shift）的評估（CPU，不用測試答案；規則事先定好）。

(a) EM（Saerens et al. 2002）：從 kg3 題目層級事後機率估各池的等級比例。
    事後機率 = softmax(T · 題目平均 log 機率)，T 只用 holdout 的題目層級 log 損失挑（EM 需要校準過的機率）。
    先在 holdout 上驗證：把 holdout 重抽成幾種已知、不平均的等級比例（各 400 題），看 EM 估得準不準。
    再分別估 public、private（kg3 最終版校正模型）。
(b) kg3、kg4、kg6 在 holdout 上「各真實等級」的分數。
(c) 用估出的 public 比例替 holdout 題目加權（權重 = π_public(真實等級) / 0.1），預測 kg4、kg6、kg3_bal 在 public 相對 kg3 的差距；
    kg3_bal 用「依 π_public 重抽的 400 題池」實際做平衡解碼（20 次平均）。
    通過條件：三個都和實際 Public 方向一致（kg4 −0.019、kg6 −0.0145、kg3_bal −0.042）。
(d) 通過才做：用 π_private 加權，評估 kg3、kg6（λ=0.2·R1b）、R1c 版本（λ=0.2·R1c）、「EM 修正事後機率」做法（public 也列）。
  python kg_labelshift.py   → logs/kg_labelshift.json、logs/pipe_kg_labelshift.log
"""
import json

import numpy as np
import pandas as pd

from kg_check_n import load
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_mismatch import balanced
from kg_predict import load as kload
from rank_v2 import expected_score_decision, rank_score

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
z_ = lambda n: np.zeros((n, 0))
PUBLIC_DIFF = {'kg4': -0.019, 'kg6': -0.0145, 'kg3_bal': -0.042}


def softmax(Z):
    Z = Z - Z.max(1, keepdims=True); P = np.exp(Z); return P / P.sum(1, keepdims=True)


def em_prior(P, prior0=None, iters=500):
    """Saerens EM：P 是在平衡先驗下校準過的事後機率 (Q, 10) → 新池的等級比例、修正後事後機率。"""
    p0 = np.full(10, 0.1) if prior0 is None else prior0
    pi = p0.copy()
    for _ in range(iters):
        A = P * (pi / p0); A /= A.sum(1, keepdims=True)
        new = A.mean(0)
        if np.abs(new - pi).sum() < 1e-7:
            pi = new; break
        pi = new
    return pi, A


def main():
    out = {}
    Xt, Xm, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    m3 = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y); m4 = Fusion(use_cnn=False).fit(Xm, z_(len(y)), y)
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); Y = np.array([hy[i[0]] for _, _, i in qs])
    gm = lambda A: np.stack([A[i].mean(0) for _, _, i in qs])
    M3, M4 = gm(m3.game_logp(hXm, z_(len(hy)))), gm(m4.game_logp(hXm, z_(len(hy))))
    R = {}
    for tag in ('R1b', 'R1c'):
        z = np.load('logs/rank_head_%s_holdout.npz' % tag, allow_pickle=True); H = dict(zip(z['ids'], z['logp']))
        R[tag] = gm(np.stack([H[k] for k in hg['key']]))
    preds = {'kg3': expected_score_decision(M3 * 4), 'kg4': expected_score_decision(M4 * 4),
             'kg6': expected_score_decision((M3 + 0.2 * R['R1b']) * 4), 'R1c 版': expected_score_decision((M3 + 0.2 * R['R1c']) * 4)}
    sc = {k: rank_score(v, Y) for k, v in preds.items()}
    # 溫度：holdout 題目層級 log 損失
    Ts = np.arange(1, 12.01, 0.5)
    nll = [-np.log(softmax(M3 * T)[np.arange(len(Y)), Y] + 1e-12).mean() for T in Ts]
    T = float(Ts[int(np.argmin(nll))])
    print('kg3 題目層級事後機率的溫度（holdout log 損失最小）：T = %.1f（log 損失 %.3f；決策用的 T=4 是 %.3f）' % (
        T, min(nll), nll[list(Ts).index(4.0)]), flush=True)
    P3 = softmax(M3 * T)
    # (a) EM 在 holdout 上的驗證
    print('\n=== (a) EM 估等級比例：holdout 驗證（重抽 400 題，各 10 次）===', flush=True)
    scen = {'低段多': np.array([.18, .16, .14, .12, .1, .08, .07, .06, .05, .04]),
            '高段多': np.array([.04, .05, .06, .07, .08, .1, .12, .14, .16, .18]),
            '中段多': np.array([.04, .06, .1, .14, .16, .16, .14, .1, .06, .04]),
            '隨機（Dirichlet）': None}
    out['a_holdout'] = {}
    for name, pi_true in scen.items():
        errs, naive = [], []
        for rep in range(10):
            r_ = np.random.default_rng(700 + rep)
            pt = pi_true if pi_true is not None else r_.dirichlet(np.full(10, 2.0))
            cnt = r_.multinomial(400, pt)
            idx = np.concatenate([r_.choice(np.where(Y == k)[0], c, replace=True) for k, c in enumerate(cnt)])
            emp = np.bincount(Y[idx], minlength=10) / len(idx)
            pi, _ = em_prior(P3[idx])
            errs.append(np.abs(pi - emp).sum()); naive.append(np.abs(P3[idx].mean(0) - emp).sum())
        out['a_holdout'][name] = {'em_L1': float(np.mean(errs)), 'naive_L1': float(np.mean(naive))}
        print('  %-14s EM 誤差（L1）%.3f；直接平均事後機率 %.3f' % (name, np.mean(errs), np.mean(naive)), flush=True)
    # 測試題（kg3 最終版）
    parts = [kload('logs/kg_train8k.npz', 'rank-packed/kg_train_games.csv'), kload('logs/kg_holdout.npz', 'rank-packed/kg_holdout_games.csv'),
             kload('logs/kg_holdout_ext.npz', 'rank-packed/kg_holdout_ext_games.csv')]
    Xa = np.concatenate([p[0] for p in parts]); ya = pd.concat([p[1] for p in parts])['rank'].map(L.index).values
    fa = Fusion(use_cnn=False).fit(Xa, z_(len(ya)), ya)
    t = np.load('logs/kg_rank_test.npz', allow_pickle=True); o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
    oi = {k: i for i, k in enumerate(o['ids'])}; ii = [oi[k] for k in t['ids']]
    tX = kg_features(t['sums'] + o['sums'][ii], t['cnts'] + o['cnts'][ii]); tX[:, -3:] = np.log1p(t['cnts'])
    tg = fa.game_logp(tX, z_(len(tX))); qid = np.array([i.split('#')[0] for i in t['ids']])
    pis = {}
    for sp in ('public', 'private'):
        qq = list(pd.read_csv(f'tests/rank_prediction_test_{sp}.csv', usecols=['question_id'])['question_id'])
        Mt = np.stack([tg[qid == q].mean(0) for q in qq])
        pi, _ = em_prior(softmax(Mt * T))
        pis[sp] = pi
        print('  估計 %-8s 等級比例（D→6D）：%s' % (sp, ' '.join('%.3f' % x for x in pi)), flush=True)
    out['pi'] = {k: v.tolist() for k, v in pis.items()}
    # (b)
    print('\n=== (b) holdout 各真實等級的分數（每級 220 題）===', flush=True)
    print('%-8s %s' % ('', ' '.join('%6s' % l for l in L)))
    out['b'] = {}
    for k in ('kg3', 'kg4', 'kg6', 'R1c 版'):
        v = [float(sc[k][Y == c].mean()) for c in range(10)]
        out['b'][k] = v
        print('%-8s %s' % (k, ' '.join('%6.3f' % x for x in v)), flush=True)
    # (c)
    print('\n=== (c) 用估出的 public 比例加權 → 預測 public 上相對 kg3 的差距 ===', flush=True)
    w = pis['public'][Y] / 0.1
    wm = lambda s: float((s * w).sum() / w.sum())
    pred = {'kg4': wm(sc['kg4'] - sc['kg3']), 'kg6': wm(sc['kg6'] - sc['kg3'])}
    bal = []
    for rep in range(20):
        r_ = np.random.default_rng(900 + rep)
        cnt = r_.multinomial(400, pis['public'])
        idx = np.concatenate([r_.choice(np.where(Y == k)[0], c, replace=True) for k, c in enumerate(cnt)])
        pb, _ = balanced(M3[idx])
        bal.append(rank_score(pb, Y[idx]).mean() - sc['kg3'][idx].mean())
    pred['kg3_bal'] = float(np.mean(bal))
    ok = all(np.sign(pred[k]) == np.sign(PUBLIC_DIFF[k]) for k in PUBLIC_DIFF)
    for k in ('kg4', 'kg6', 'kg3_bal'):
        print('  %-8s 預測 %+.4f｜實際 Public %+.4f｜原本的 holdout %+.4f' % (
            k, pred[k], PUBLIC_DIFF[k], float((sc[k] - sc['kg3']).mean()) if k in sc else float('nan')), flush=True)
    print('  → %s' % ('三個方向都和 Public 一致：通過' if ok else '方向不一致：沒有通過（照規則停在這裡）'), flush=True)
    out['c'] = {'pred': pred, 'pass': bool(ok)}
    # (d)
    if ok:
        print('\n=== (d) 用估出的 private 比例加權（預期 private 表現）===', flush=True)
        out['d'] = {}
        for sp in ('private', 'public'):
            w2 = pis[sp][Y] / 0.1
            wm2 = lambda s: float((s * w2).sum() / w2.sum())
            # EM 修正事後機率：在依 π_sp 重抽的池上估先驗，再修正事後機率做期望分數決策
            em_g = []
            for rep in range(20):
                r_ = np.random.default_rng(1100 + rep)
                cnt = r_.multinomial(400, pis[sp])
                idx = np.concatenate([r_.choice(np.where(Y == k)[0], c, replace=True) for k, c in enumerate(cnt)])
                _, A = em_prior(P3[idx])
                pe = expected_score_decision(np.log(A + 1e-12))
                em_g.append(rank_score(pe, Y[idx]).mean() - sc['kg3'][idx].mean())
            r = {'kg3': wm2(sc['kg3']), 'kg6-kg3': wm2(sc['kg6'] - sc['kg3']), 'R1c-kg3': wm2(sc['R1c 版'] - sc['kg3']),
                 'EM-kg3': float(np.mean(em_g))}
            out['d'][sp] = r
            print('  %-8s kg3 %.4f｜kg6 − kg3 %+.4f｜R1c 版 − kg3 %+.4f｜EM 修正 − kg3 %+.4f' % (
                sp, r['kg3'], r['kg6-kg3'], r['R1c-kg3'], r['EM-kg3']), flush=True)
    json.dump(out, open('logs/kg_labelshift.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

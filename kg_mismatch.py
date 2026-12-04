"""競賽二：holdout 評估和測試題為什麼不一致（CPU，不使用任何測試答案）。

kg4、kg6 都是 holdout 進步、Public 退步 0.015～0.019 → 找原因。
 (a) holdout 題目 vs 測試題的差異：HD1 比例、HD≥2、手數、執色、對手強度、kg3 預測等級分布
 (b) adversarial validation：logistic regression 分辨「holdout 題目」和「測試題」（按題目 5 折），各特徵的單變量 AUC 與係數；
     用它的機率替 holdout 題目加權（w = p / (1 − p)，依盤數正規化）→ 「像測試題」的評估
 (c) 可信度檢查：新評估要重現「kg4、kg6 都比 kg3 差」（Public：kg4 −0.019、kg6 −0.0145）；另外單獨用 HD1 比例加權
 (d) kg3 / kg4 / kg6 在測試題（public、private）和 holdout 的預測等級分布
 (e) 平衡解碼：同一池內調各等級的偏移量，讓預測的各等級題數相等（最優運輸的對偶解）；
     holdout 上用每級 40 題的 400 題池測可行性；kg3 套用到測試題（public、private 分開）改了幾題
  python kg_mismatch.py   → logs/kg_mismatch.json、logs/pipe_kg_mismatch.log
"""
import json
import re

import numpy as np
import pandas as pd
import torch

from kg_check_n import load
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_predict import load as kload
from rank_v2 import expected_score_decision, rank_score

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
INV_E = 1 / np.e
SC = np.array([[1.0 if i == j else (INV_E if abs(i - j) == 1 else 0.0) for j in range(10)] for i in range(10)])
z_ = lambda n: np.zeros((n, 0))


def balanced(M, T=4.0, iters=3000):
    """M (Q,10) 題目層級平均 log 機率 → 期望分數矩陣 E；找偏移量 b 讓 argmax(E + b) 各等級題數相等。"""
    P = np.exp(M * T - (M * T).max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    E = P @ SC.T                      # E[q, k] = Σ_j p(j) · score(k, j)
    Q = len(E); target = Q / 10
    b = np.zeros(10)
    best, bb = None, b.copy()
    for it in range(iters):
        pred = (E + b).argmax(1)
        cnt = np.bincount(pred, minlength=10)
        dev = np.abs(cnt - target).sum()
        if best is None or dev < best:
            best, bb = dev, b.copy()
        if dev <= 10:
            break
        b -= 0.002 * (cnt - target) / target
    return (E + bb).argmax(1), bb


def auc(x, y):
    o = np.argsort(x); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    out = {}
    meta = pd.read_csv('rank-packed/meta.csv', usecols=['key', 'hd', 'n_moves'])
    hd, nm = dict(zip(meta['key'], meta['hd'])), dict(zip(meta['key'], meta['n_moves']))
    # ---- 校正模型（holdout 評估用：只用第一批 8,000 盤）----
    Xt, Xm, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    m3 = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y)
    m4 = Fusion(use_cnn=False).fit(Xm, z_(len(y)), y)
    er = lambda X: (np.exp(m3.game_logp(X, z_(len(X)))) * np.arange(10)).sum(1)
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    O = {}
    for p in ('logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'):
        d = np.load(p, allow_pickle=True); O.update({k: (s, c) for k, s, c in zip(d['ids'], d['sums'], d['cnts'])})
    hoX = kg_features(np.stack([O[k][0] for k in hg['key']]), np.stack([O[k][1] for k in hg['key']]))
    hz = np.load('logs/rank_head_R1b_holdout.npz', allow_pickle=True); RH = dict(zip(hz['ids'], hz['logp']))
    K3 = m3.game_logp(hXm, z_(len(hy))); K4 = m4.game_logp(hXm, z_(len(hy))); Rh = np.stack([RH[k] for k in hg['key']])
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); Y = np.array([hy[i[0]] for _, _, i in qs])
    gm = lambda A: np.stack([A[i].mean(0) for _, _, i in qs])
    M3, M4, MR = gm(K3), gm(K4), gm(Rh)
    p3, p4, p6 = (expected_score_decision(M * 4) for M in (M3, M4, M3 + 0.2 * MR))
    s3, s4, s6 = (rank_score(p, Y) for p in (p3, p4, p6))
    hkeys = hg['key'].values
    hfeat = pd.DataFrame({
        'n': ns,
        'HD1 比例': [np.mean([hd[hkeys[j]] == 1 for j in i]) for _, _, i in qs],
        'HD≥2 比例': [np.mean([hd[hkeys[j]] >= 2 for j in i]) for _, _, i in qs],
        '平均手數': [np.mean([nm[hkeys[j]] for j in i]) for _, _, i in qs],
        '執黑': [float(hg['color'][i[0]] == 'B') for _, _, i in qs],
        '對手 − 目標': [(er(hoX[i]) - er(hXt[i])).mean() for _, _, i in qs],
        'kg3 期望等級': (np.exp(M3 * 4) / np.exp(M3 * 4).sum(1, keepdims=True) * np.arange(10)).sum(1),
        'kg3 最大機率': (np.exp(M3 * 4) / np.exp(M3 * 4).sum(1, keepdims=True)).max(1),
        '目標每盤落子數': [np.expm1(hXt[i][:, -3:]).sum(1).mean() for _, _, i in qs],
    })
    # ---- 測試題（同樣的特徵；只用 KataGo 特徵和 SGF，不用答案）----
    t = np.load('logs/kg_rank_test.npz', allow_pickle=True); o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
    oi = {k: i for i, k in enumerate(o['ids'])}; ii = [oi[k] for k in t['ids']]
    tXt = kg_features(t['sums'], t['cnts']); toX = kg_features(o['sums'][ii], o['cnts'][ii])
    tXm = kg_features(t['sums'] + o['sums'][ii], t['cnts'] + o['cnts'][ii]); tXm[:, -3:] = np.log1p(t['cnts'])
    T3 = m3.game_logp(tXm, z_(len(tXm)))
    sgf, col = {}, {}
    for sp in ('public', 'private'):
        tt = pd.read_csv(f'tests/rank_prediction_test_{sp}.csv', dtype=str, keep_default_na=False)
        for _, r in tt.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                sgf['%s#%d' % (r['question_id'], i)] = r['sgf_%d' % i]; col[r['question_id']] = r['color_%d' % i]
    tid = np.array(t['ids']); tq = np.array([i.split('#')[0] for i in tid])
    tqs = sorted(set(tq), key=lambda q: (q.split('_')[0], q)); tidx = {q: np.where(tq == q)[0] for q in tqs}
    thd = np.array([int(re.search(r'HD\[(\d+)\]', sgf[i]).group(1)) for i in tid])
    tnm = np.array([len(re.findall(r';[BW]\[', sgf[i])) for i in tid])
    TM3 = np.stack([T3[tidx[q]].mean(0) for q in tqs])
    tfeat = pd.DataFrame({
        'n': [len(tidx[q]) for q in tqs],
        'HD1 比例': [(thd[tidx[q]] == 1).mean() for q in tqs],
        'HD≥2 比例': [(thd[tidx[q]] >= 2).mean() for q in tqs],
        '平均手數': [tnm[tidx[q]].mean() for q in tqs],
        '執黑': [float(col[q] == 'B') for q in tqs],
        '對手 − 目標': [(er(toX[tidx[q]]) - er(tXt[tidx[q]])).mean() for q in tqs],
        'kg3 期望等級': (np.exp(TM3 * 4) / np.exp(TM3 * 4).sum(1, keepdims=True) * np.arange(10)).sum(1),
        'kg3 最大機率': (np.exp(TM3 * 4) / np.exp(TM3 * 4).sum(1, keepdims=True)).max(1),
        '目標每盤落子數': [np.expm1(tXt[tidx[q]][:, -3:]).sum(1).mean() for q in tqs],
    })
    feats = [c for c in hfeat.columns if c != 'n']
    # (a)
    print('=== (a) holdout 題目 vs 測試題（題目層級平均；holdout %d 題、測試題 %d 題）===' % (len(hfeat), len(tfeat)), flush=True)
    print('%-14s %10s %10s %10s' % ('特徵', 'holdout', '測試題', '差（標準差）'))
    out['a'] = {}
    for f in feats:
        a, b = hfeat[f].values, tfeat[f].values
        dz = (b.mean() - a.mean()) / (a.std() + 1e-9)
        out['a'][f] = {'holdout': float(a.mean()), 'test': float(b.mean()), 'dz': float(dz)}
        print('%-14s %10.3f %10.3f %+10.2f' % (f, a.mean(), b.mean(), dz), flush=True)
    # (b) adversarial validation
    X = np.concatenate([hfeat[feats].values, tfeat[feats].values]).astype(np.float32)
    yy = np.r_[np.zeros(len(hfeat)), np.ones(len(tfeat))]
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    print('\n=== (b) adversarial validation ===', flush=True)
    print('單變量 AUC（0.5 = 分不出來）：' + '、'.join('%s %.3f' % (f, max(auc(Z[:, j], yy), 1 - auc(Z[:, j], yy))) for j, f in enumerate(feats)), flush=True)

    def fit_lr(Zt, yt, l2=1e-2):
        Xt_ = torch.tensor(Zt); yt_ = torch.tensor(yt, dtype=torch.float32)
        w = torch.zeros(Zt.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
        pw = torch.tensor((1 - yt).sum() / yt.sum())
        opt = torch.optim.LBFGS([w, b], max_iter=300, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            l = torch.nn.functional.binary_cross_entropy_with_logits(Xt_ @ w + b, yt_, pos_weight=pw) + l2 * (w ** 2).sum()
            l.backward(); return l
        opt.step(closure)
        return w.detach().numpy(), float(b.detach())
    rng = np.random.default_rng(0); fold = rng.integers(0, 5, len(yy)); oof = np.zeros(len(yy))
    for f_ in range(5):
        w, b = fit_lr(Z[fold != f_], yy[fold != f_]); oof[fold == f_] = Z[fold == f_] @ w + b
    w, b = fit_lr(Z, yy)
    print('5 折 AUC %.3f；係數（標準化）：%s' % (auc(oof, yy), '、'.join('%s %+.2f' % (f, c) for f, c in sorted(zip(feats, w), key=lambda x: -abs(x[1])))), flush=True)
    out['b'] = {'auc_cv': float(auc(oof, yy)), 'coef': dict(zip(feats, map(float, w)))}
    ph = 1 / (1 + np.exp(-oof[:len(hfeat)]))

    def norm_w(raw):
        wv = np.clip(raw, 0, np.percentile(raw, 99))
        for n in (5, 10, 15, 20):
            m = ns == n; wv[m] = wv[m] / wv[m].mean()
        return wv
    W_adv = norm_w(ph / (1 - ph))
    # HD1 比例加權（依盤數分開，HD1 比例分 6 區間）
    W_hd = np.zeros(len(ns)); hh = hfeat['HD1 比例'].values; th = tfeat['HD1 比例'].values; tn = tfeat['n'].values
    edges = [-0.01, 0.0001, 0.2001, 0.4001, 0.6001, 0.8001, 1.01]
    for n in (5, 10, 15, 20):
        m = ns == n
        hb = np.digitize(hh[m], edges) - 1; tb = np.digitize(th[tn == n], edges) - 1
        phh = np.bincount(hb, minlength=6) / m.sum(); ptt = (np.bincount(tb, minlength=6) + 0.5) / ((tn == n).sum() + 3)
        W_hd[m] = (ptt / np.maximum(phh, 1e-9))[hb]
    W_hd = norm_w(W_hd)
    # (c)
    print('\n=== (c) 可信度檢查（Public：kg4 − kg3 = −0.019、kg6 − kg3 = −0.0145）===', flush=True)
    out['c'] = {}
    for name, W in (('原本的 holdout', np.ones(len(ns))), ('adversarial 加權', W_adv), ('HD1 比例加權', W_hd)):
        wm = lambda s: float((s * W).sum() / W.sum())
        ess = W.sum() ** 2 / (W ** 2).sum()
        r = {'kg3': wm(s3), 'kg4-kg3': wm(s4 - s3), 'kg6-kg3': wm(s6 - s3), 'ess': float(ess)}
        out['c'][name] = r
        ok = r['kg4-kg3'] < 0 and r['kg6-kg3'] < 0
        print('%-16s 有效樣本 %4.0f｜kg3 %.4f｜kg4 − kg3 %+.4f｜kg6 − kg3 %+.4f → %s' % (
            name, ess, r['kg3'], r['kg4-kg3'], r['kg6-kg3'], '重現 Public 的方向（可信）' if ok else '沒有重現'), flush=True)
    # (d)
    print('\n=== (d) 預測等級分布（D C B A 1D 2D 3D 4D 5D 6D）===', flush=True)
    cnt = lambda p: np.bincount(p, minlength=10)
    print('holdout 真實   %s（每級 %d 題）' % (cnt(Y).tolist(), len(Y) // 10))
    for nme, p in (('kg3', p3), ('kg4', p4), ('kg6', p6)):
        print('holdout %-6s %s' % (nme, cnt(p).tolist()))
    out['d'] = {}
    for f in ('kg3', 'kg4', 'kg6'):
        s = pd.read_csv('submission_rank_%s.csv' % f)
        for sp in ('pub_', 'priv_'):
            c = s[s['question_id'].str.startswith(sp)]['pred_rank'].map(L.index).values
            out['d']['%s_%s' % (f, sp)] = cnt(c).tolist()
            print('測試 %-5s %-4s %s（假設每級 40 題）' % (sp, f, cnt(c).tolist()), flush=True)
    # (e) 平衡解碼
    print('\n=== (e) 平衡解碼 ===', flush=True)
    gains = []
    for rep in range(10):
        r_ = np.random.default_rng(500 + rep)
        pool = np.concatenate([r_.choice(np.where(Y == k)[0], 40, replace=False) for k in range(10)])
        pb, _ = balanced(M3[pool])
        gains.append((rank_score(pb, Y[pool]).mean(), s3[pool].mean()))
    gains = np.array(gains)
    print('holdout（10 個每級 40 題的 400 題池）：kg3 %.4f → 平衡解碼 %.4f（%+.4f，10 池中進步 %d 池）' % (
        gains[:, 1].mean(), gains[:, 0].mean(), (gains[:, 0] - gains[:, 1]).mean(), (gains[:, 0] > gains[:, 1]).sum()), flush=True)
    out['e'] = {'holdout_kg3': float(gains[:, 1].mean()), 'holdout_bal': float(gains[:, 0].mean())}
    # 測試題：kg3 最終版（第一批 + holdout 校正）的題目層級 M
    parts = [kload('logs/kg_train8k.npz', 'rank-packed/kg_train_games.csv'), kload('logs/kg_holdout.npz', 'rank-packed/kg_holdout_games.csv'),
             kload('logs/kg_holdout_ext.npz', 'rank-packed/kg_holdout_ext_games.csv')]
    Xa = np.concatenate([p[0] for p in parts]); ya = pd.concat([p[1] for p in parts])['rank'].map(L.index).values
    fa = Fusion(use_cnn=False).fit(Xa, z_(len(ya)), ya)
    TA = fa.game_logp(tXm, z_(len(tXm)))
    sub3 = pd.read_csv('submission_rank_kg3.csv').set_index('question_id')['pred_rank'].map(L.index)
    for sp in ('pub_', 'priv_'):
        qq = [q for q in tqs if q.startswith(sp)]
        Mq = np.stack([TA[tidx[q]].mean(0) for q in qq])
        base = expected_score_decision(Mq * 4)
        same = (base == sub3.loc[qq].values).mean()
        pb, bb = balanced(Mq)
        ch = (pb != base)
        print('測試 %-5s kg3（重算，和提交檔一致 %.1f%%）→ 平衡解碼改 %d / %d 題（往高 %d、往低 %d）；平衡後分布 %s；偏移量 %s' % (
            sp, 100 * same, ch.sum(), len(qq), (pb > base).sum(), (pb < base).sum(), cnt(pb).tolist(),
            ' '.join('%+.2f' % x for x in bb)), flush=True)
        out['e'][sp] = {'changed': int(ch.sum()), 'up': int((pb > base).sum()), 'down': int((pb < base).sum()), 'dist': cnt(pb).tolist()}
    json.dump(out, open('logs/kg_mismatch.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

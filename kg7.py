"""競賽二 kg7：kg3 + λ·R1（R1b 或 R1c），但不跨「級 / 段」邊界（Kai 11/19 規則，事先定好）。

新判斷和 kg3 不同、而且跨過級（D C B A）和段（1D–6D）之間的邊界 → 維持 kg3 的判斷。
holdout：R1 版本和 λ 一起用按玩家兩半交叉驗證挑（挑的時候就用「不跨邊界」後的分數），列各真實等級分數。
採用條件：整體 ≥ +0.005，且 A、1D 以外沒有任何等級退步超過 0.01 → 通過才做 submission_rank_kg7.csv + validate。
  python kg7.py
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from kg_check_n import load
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_predict import load as kload
from rank_v2 import expected_score_decision, rank_score

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
LAMBDAS = (0.05, 0.1, 0.2, 0.3)
z_ = lambda n: np.zeros((n, 0))


def guard(new, base):
    """跨級 / 段邊界的改動 → 維持 kg3。"""
    cross = (new <= 3) != (base <= 3)
    return np.where((new != base) & cross, base, new)


def main():
    Xt, _, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    m3 = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y)
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); qp = np.array([p for p, _, _ in qs]); Y = np.array([hy[i[0]] for _, _, i in qs])
    gm = lambda A: np.stack([A[i].mean(0) for _, _, i in qs])
    M3 = gm(m3.game_logp(hXm, z_(len(hy))))
    p3 = expected_score_decision(M3 * 4); s3 = rank_score(p3, Y)
    R = {}
    for tag in ('R1b', 'R1c'):
        z = np.load('logs/rank_head_%s_holdout.npz' % tag, allow_pickle=True); H = dict(zip(z['ids'], z['logp']))
        R[tag] = gm(np.stack([H[k] for k in hg['key']]))
    per = {}
    for tag in R:
        for lam in LAMBDAS:
            pn = guard(expected_score_decision((M3 + lam * R[tag]) * 4), p3)
            per[(tag, lam)] = rank_score(pn, Y)
    up = np.unique(qp); cvs = np.zeros(len(qs)); picks = []
    for rep in range(5):
        half = set(np.random.default_rng(1300 + rep).choice(up, len(up) // 2, replace=False))
        m = np.array([p in half for p in qp])
        for a in (m, ~m):
            c = max(per, key=lambda c: per[c][a].mean()); picks.append(c)
            cvs[~a] += per[c][~a] / 5
    d = cvs - s3
    lv = [float(d[Y == k].mean()) for k in range(10)]
    pn_ = [float(d[ns == n].mean()) for n in (5, 10, 15, 20)]
    bad = [L[k] for k in range(10) if k not in (3, 4) and lv[k] < -0.01]
    ok = d.mean() >= 0.005 and not bad
    print('kg3（holdout）整體 %.4f' % s3.mean(), flush=True)
    for c in per:
        print('  %s λ=%-4g（不跨邊界）全體 %.4f（%+.4f）' % (c[0], c[1], per[c].mean(), per[c].mean() - s3.mean()), flush=True)
    print('交叉驗證挑到：%s' % ', '.join('%s λ=%g' % c for c in picks), flush=True)
    print('交叉驗證差距：整體 %+.4f｜5/10/15/20 盤 %s' % (d.mean(), ' '.join('%+.4f' % x for x in pn_)), flush=True)
    print('各真實等級（D→6D）：kg3 %s' % ' '.join('%.3f' % s3[Y == k].mean() for k in range(10)), flush=True)
    print('             差距 %s' % ' '.join('%+.3f' % x for x in lv), flush=True)
    print('判斷：整體 %+.4f（需 ≥ +0.005）；A、1D 以外退步超過 0.01 的等級：%s → %s' % (
        d.mean(), '、'.join(bad) if bad else '無', '通過' if ok else '沒通過'), flush=True)
    res = {'cv_gain': float(d.mean()), 'per_level': lv, 'per_n': pn_, 'bad': bad, 'pass': bool(ok), 'picks': [list(c) for c in picks]}
    if ok:
        tag, lam = max(per, key=lambda c: per[c].mean())
        print('\n最終版本：%s λ=%g（holdout 全體最佳）' % (tag, lam), flush=True)
        parts = [kload('logs/kg_train8k.npz', 'rank-packed/kg_train_games.csv'), kload('logs/kg_holdout.npz', 'rank-packed/kg_holdout_games.csv'),
                 kload('logs/kg_holdout_ext.npz', 'rank-packed/kg_holdout_ext_games.csv')]
        Xa = np.concatenate([p[0] for p in parts]); ya = pd.concat([p[1] for p in parts])['rank'].map(L.index).values
        fa = Fusion(use_cnn=False).fit(Xa, z_(len(ya)), ya)
        t = np.load('logs/kg_rank_test.npz', allow_pickle=True); o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
        oi = {k: i for i, k in enumerate(o['ids'])}; ii = [oi[k] for k in t['ids']]
        tX = kg_features(t['sums'] + o['sums'][ii], t['cnts'] + o['cnts'][ii]); tX[:, -3:] = np.log1p(t['cnts'])
        tg = fa.game_logp(tX, z_(len(tX))); qid = np.array([i.split('#')[0] for i in t['ids']])
        hz = np.load('logs/rank_head_%s_test.npz' % tag, allow_pickle=True); H = dict(zip(hz['ids'], hz['logp']))
        hl = np.stack([H[i] for i in t['ids']])
        k3 = pd.read_csv('submission_rank_kg3.csv').set_index('question_id')['pred_rank']
        rows, base_all, new_all, sp_all = [], [], [], []
        for split in ('public', 'private'):
            for q in pd.read_csv(f'tests/rank_prediction_test_{split}.csv', usecols=['question_id'])['question_id']:
                m = qid == q
                b = expected_score_decision(tg[m].mean(0, keepdims=True) * 4)[0]
                assert L[b] == k3[q]
                n = guard(expected_score_decision((tg[m].mean(0) + lam * hl[m].mean(0))[None] * 4), np.array([b]))[0]
                rows.append([q, L[n]]); base_all.append(b); new_all.append(n); sp_all.append(split)
        sub = pd.DataFrame(rows, columns=['question_id', 'pred_rank']); sub.to_csv('submission_rank_kg7.csv', index=False)
        b, n, sp = np.array(base_all), np.array(new_all), np.array(sp_all)
        ch = b != n
        print('和 kg3 不同 %d / 800（public %d、private %d；往高 %d、往低 %d）' % (
            ch.sum(), (ch & (sp == 'public')).sum(), (ch & (sp == 'private')).sum(), (n > b).sum(), (n < b).sum()), flush=True)
        moves = pd.Series(['%s→%s' % (L[x], L[z]) for x, z in zip(b[ch], n[ch])]).value_counts()
        print('改動分布：%s' % '、'.join('%s %d' % (k, v) for k, v in moves.items()), flush=True)
        print('kg7 預測分布 public %s、private %s' % (np.bincount(n[sp == 'public'], minlength=10).tolist(), np.bincount(n[sp == 'private'], minlength=10).tolist()), flush=True)
        v = subprocess.run([sys.executable, 'validate_submission.py', 'rank', 'submission_rank_kg7.csv'], capture_output=True, text=True).stdout
        print(v, flush=True); open('logs/submission_rank_kg7_validate.txt', 'w').write(v)
        res.update({'final': [tag, lam], 'changed': int(ch.sum()), 'moves': moves.to_dict()})
    json.dump(res, open('logs/kg7.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

"""競賽二：依玩家抽樣模擬題（kg_actsim_make.py，600 題）上評估（Kai 11/20，規則事先定好）。

(c) kg3 / kg4（第一批 8,000 盤校正，模擬玩家不在裡面）/ kg6（kg3 + 0.2 × R1x，R1x 訓練時排除模擬玩家）；分盤數、bootstrap 95% 區間
    kg3 本身的分數和 Public 0.711、holdout 0.672 比較
(d) 通過：kg4 − kg3、kg6 − kg3 的點估計都 ≤ 0（和 Public 方向一致）
(e) 通過才做，各自判斷（增益 ≥ +0.01、bootstrap 區間下界 > 0、沒有等級顯著退步）：
    E1 依盤數的等級先驗：訓練資料「同一執色 ≥ k 盤」玩家平均抽樣下的等級比例，logits = 4·M + log(π_k / 0.1)
    E2 校正模型加入模擬題重新訓練：第一批 8,000 盤 + 模擬題其他 4 折（依玩家 5 折交叉驗證）
    E3 R1 late fusion：kg3 + λ·R1x，λ 依玩家兩半交叉驗證
  python kg_actsim_eval.py   → logs/kg_actsim_eval.json
"""
import json

import numpy as np
import pandas as pd

from kg_fusion import Fusion, kg_features
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision, rank_score

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
z_ = lambda n: np.zeros((n, 0))
LAMBDAS = (0.05, 0.1, 0.2, 0.3, 0.5)


def feats(npz_t, npz_o, keys):
    T = np.load(npz_t, allow_pickle=True); O = np.load(npz_o, allow_pickle=True)
    ti = {k: i for i, k in enumerate(T['ids'])}; oi = {k: i for i, k in enumerate(O['ids'])}
    a = [ti[k] for k in keys]; b = [oi[k] for k in keys]
    ts, tc, os_, oc = T['sums'][a], T['cnts'][a], O['sums'][b], O['cnts'][b]
    return kg_features(ts, tc), merged_feat(ts, tc, os_, oc)


def main():
    out = {}
    tr = pd.read_csv('rank-packed/kg_train_games.csv')
    Xt, Xm = feats('logs/kg_train8k.npz', 'logs/kg_train8k_opp.npz', list(tr['key']))
    y = tr['rank'].map(L.index).values
    m3 = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y); m4 = Fusion(use_cnn=False).fit(Xm, z_(len(y)), y)
    g = pd.read_csv('rank-packed/kg_actsim_games.csv')
    aXt, aXm = feats('logs/kg_actsim.npz', 'logs/kg_actsim_opp.npz', list(g['key']))
    ay = g['rank'].map(L.index).values
    qids = list(dict.fromkeys(g['qid'])); qi = {q: np.where(g['qid'].values == q)[0] for q in qids}
    Y = np.array([ay[qi[q][0]] for q in qids]); K = np.array([g['k'].values[qi[q][0]] for q in qids])
    gm = lambda A: np.stack([A[qi[q]].mean(0) for q in qids])
    M3, M4 = gm(m3.game_logp(aXm, z_(len(ay)))), gm(m4.game_logp(aXm, z_(len(ay))))
    hz = np.load('logs/rank_head_R1x_actsim.npz', allow_pickle=True); H = dict(zip(hz['ids'], hz['logp']))
    MR = gm(np.stack([H[k] for k in g['key']]))
    sc = {'kg3': rank_score(expected_score_decision(M3 * 4), Y), 'kg4': rank_score(expected_score_decision(M4 * 4), Y),
          'kg6': rank_score(expected_score_decision((M3 + 0.2 * MR) * 4), Y)}
    rng = np.random.default_rng(0); B = [rng.integers(0, len(Y), len(Y)) for _ in range(1000)]

    def ci(d):
        bs = np.array([d[b].mean() for b in B]); return np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    def lvl_ci(d):
        lo, hi = [], []
        for k in range(10):
            bs = [d[b][Y[b] == k].mean() for b in B if (Y[b] == k).any()]
            lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
        return np.array(lo), np.array(hi)
    print('=== (c) 依玩家抽樣模擬題：%d 題（5/10/15/20 盤各 150）===' % len(Y), flush=True)
    for k_, v in sc.items():
        print('  %-4s %.4f｜5/10/15/20 盤 %s' % (k_, v.mean(), ' '.join('%.4f' % v[K == n].mean() for n in (5, 10, 15, 20))), flush=True)
    print('  （參考：kg3 在 Public 0.711、在 holdout 0.672）', flush=True)
    out['c'] = {k_: float(v.mean()) for k_, v in sc.items()}
    out['c']['kg3_per_k'] = [float(sc['kg3'][K == n].mean()) for n in (5, 10, 15, 20)]
    for k_ in ('kg4', 'kg6'):
        d = sc[k_] - sc['kg3']; lo, hi = ci(d)
        out['c'][k_ + '-kg3'] = [float(d.mean()), float(lo), float(hi)]
        print('  %s − kg3 %+.4f（%+.4f～%+.4f）｜5/10/15/20 盤 %s｜各等級 %s' % (
            k_, d.mean(), lo, hi, ' '.join('%+.4f' % d[K == n].mean() for n in (5, 10, 15, 20)),
            ' '.join('%s %+.3f' % (L[c], d[Y == c].mean()) for c in range(10))), flush=True)
    print('  各真實等級 kg3：%s' % ' '.join('%s %.3f' % (L[c], sc['kg3'][Y == c].mean()) for c in range(10)), flush=True)
    ok = out['c']['kg4-kg3'][0] <= 0 and out['c']['kg6-kg3'][0] <= 0
    print('\n=== (d) 通過條件：kg4 − kg3 ≤ 0 且 kg6 − kg3 ≤ 0 → %s ===' % ('通過' if ok else '沒通過（照規則停，先回報）'), flush=True)
    out['d_pass'] = bool(ok)
    if ok:
        print('\n=== (e) 三個做法（增益 ≥ +0.01、區間下界 > 0、沒有等級顯著退步）===', flush=True)
        meta = pd.read_csv('rank-packed/meta.csv', usecols=['player_id', 'rank', 'color'])
        pr = meta.groupby('player_id')['rank'].first().map(L.index)
        npc = meta.groupby(['player_id', 'color']).size().unstack(fill_value=0)
        pri = {}
        for n in (5, 10, 15, 20):
            el = npc[(npc['B'] >= n) | (npc['W'] >= n)].index
            pri[n] = np.bincount(pr.loc[el].values, minlength=10) / len(el)

        def judge(name, s_new):
            d = s_new - sc['kg3']; lo, hi = ci(d); llo, lhi = lvl_ci(d)
            sig = [L[c] for c in range(10) if lhi[c] < 0]
            okk = d.mean() >= 0.01 and lo > 0 and not sig
            print('  %s：%+.4f（%+.4f～%+.4f）｜5/10/15/20 盤 %s｜顯著退步 %s → %s' % (
                name, d.mean(), lo, hi, ' '.join('%+.4f' % d[K == n].mean() for n in (5, 10, 15, 20)), '、'.join(sig) if sig else '無',
                '採用' if okk else '不採用'), flush=True)
            return {'gain': float(d.mean()), 'ci': [float(lo), float(hi)], 'sig_bad': sig, 'pass': bool(okk)}
        out['E1'] = judge('E1 依盤數的等級先驗', rank_score(expected_score_decision(M3 * 4 + np.log(np.stack([pri[n] for n in K]) / 0.1)), Y))
        players = np.array([g['player_id'].values[qi[q][0]] for q in qids])
        fold = {p: f for p, f in zip(np.unique(players), np.random.default_rng(1).integers(0, 5, len(np.unique(players))))}
        gf = np.array([fold[p] for p in g['player_id']]); M2 = np.zeros_like(M3)
        qf = np.array([fold[p] for p in players])
        for f in range(5):
            m = Fusion(use_cnn=False).fit(np.concatenate([Xt, aXt[gf != f]]), z_(len(y) + (gf != f).sum()), np.concatenate([y, ay[gf != f]]))
            M2[qf == f] = gm(m.game_logp(aXm, z_(len(ay))))[qf == f]
        out['E2'] = judge('E2 校正模型加入模擬題（5 折）', rank_score(expected_score_decision(M2 * 4), Y))
        per = {l: rank_score(expected_score_decision((M3 + l * MR) * 4), Y) for l in LAMBDAS}
        cvs = np.zeros(len(Y)); picks = []
        for r in range(5):
            half = np.random.default_rng(1300 + r).random(len(Y)) < 0.5
            for a in (half, ~half):
                l = max(LAMBDAS, key=lambda l: per[l][a].mean()); picks.append(l); cvs[~a] += per[l][~a] / 5
        print('  E3 挑到的 λ：%s' % picks, flush=True)
        out['E3'] = judge('E3 R1 late fusion（交叉驗證）', cvs)
    json.dump(out, open('logs/kg_actsim_eval.json', 'w'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()

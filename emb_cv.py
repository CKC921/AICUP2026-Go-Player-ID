"""用交叉驗證挑 embedding 組合與融合權重（避免在同一批模擬題上挑、分數偏樂觀）。全部用 CPU。

  python emb_cv.py A1+A2 A3 A1+A2+A3          # 每個參數是一個組合（+ 連接的模型串接後平均）
test2 型模擬題（驗證玩家、3 seed × 400 題）；分數 = P6 設定（h20i:1,p5i:2,mi:4,r5:0.2）+ w·embedding，再做池內 CSLS（k10 α0.5）。
交叉驗證：按玩家分兩半，一半挑最佳 (組合, w)、另一半算分數，互換平均；換 5 種切法。
報告：每個組合在「同一批題目挑 w」的最高分（舊做法，偏樂觀）與「交叉驗證」的分數。
"""
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

import emb_eval as E
import player_fp2 as F

WEIGHTS = tuple(int(x) for x in __import__('os').environ.get('CV_WEIGHTS', '2,4,6,8,10,12,16,20').split(','))
K, ALPHA = 10, 0.5


def load_set(spec):
    tags = spec.split('+')
    arrs, keys = [], None
    for t in tags:
        z = np.load(f'runs-emb/{t}/val_emb.npz', allow_pickle=True)
        if keys is None:
            keys = z['key']
        assert (z['key'] == keys).all()
        arrs.append(z['emb'].astype(np.float32))
    return dict(zip(keys, np.concatenate(arrs, 1) / np.sqrt(len(tags))))


def csls(S, C):
    C = C.copy()
    np.fill_diagonal(C, -np.inf)
    r = -np.sort(-C, 1)[:, :K].mean(1)
    return S - ALPHA * r[None, :]


def topk(S, truth):
    out = np.zeros(len(S))
    for i in range(len(S)):
        order = np.argsort(-S[i])[:5]
        hit = np.where(order == truth[i])[0]
        out[i] = np.exp(-hit[0]) if len(hit) else 0.0
    return out


def main(specs, seeds=(0, 1, 2)):
    d = F.load()
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    vr = np.where(meta['player_id'].isin(valp).values)[0]
    key2lp = dict(zip(meta['key'].values[vr], np.load('runs/E4_hd/val_logp.npy')))
    dv = d[d['player_id'].isin(valp)]
    for g, k in zip(dv['moves'], dv['key']):
        F.RANKLP[g] = key2lp[k]
    sims = [F.simulate(dv, 'v2', s) for s in seeds]
    gids = [x for c, q in sims for gl in c.values() for x in gl['B'] + gl['W']]
    gids += [x for c, q in sims for _, _, qq in q for x in qq['B'] + qq['W']]
    F.ensure_patterns(gids, d['color'].tolist())
    gid2key = dict(zip(dv['moves'], dv['key']))

    base_cfg = F.parse_cfg(E.BASE)
    pre = []          # 每個 sim：S_base, C_base, truth, 題目玩家
    for cand, qs in sims:
        fams, players, S, truth = F.score_matrix(base_cfg, cand, qs)
        C = np.stack([sum(w * fm.score(cand[p]) for fm, w in fams) for p in players])
        pre.append((cand, qs, players, S, C, truth, np.array([p for p, _, _ in qs])))
    qplayer = np.concatenate([p[6] for p in pre])

    # 每個 (組合, w) 的逐題分數
    per = {}
    for spec in specs:
        k2e = load_set(spec)
        F.EMB.clear()
        for g, k in gid2key.items():
            F.EMB[g] = k2e[k]
        for w in (0,) + WEIGHTS:
            per[(spec, w)] = []
        for cand, qs, players, S, C, truth, _ in pre:
            ef = F.EmbFamily().fit(cand)
            Se = np.stack([ef.score(q) for _, _, q in qs])
            Ce = np.stack([ef.score(cand[p]) for p in players])
            for w in (0,) + WEIGHTS:
                per[(spec, w)].append(topk(csls(S + w * Se, C + w * Ce), truth))
        for w in (0,) + WEIGHTS:
            per[(spec, w)] = np.concatenate(per[(spec, w)])
    base = per[(specs[0], 0)].mean()

    up = np.unique(qplayer)

    def cv(cands, reps=5):
        """在 cands（(組合, w) 清單）裡，一半挑、一半評；回傳 5 次切法的平均與每次的分數。"""
        scores = []
        for rep in range(reps):
            half = set(np.random.default_rng(900 + rep).choice(up, len(up) // 2, replace=False))
            m = np.array([p in half for p in qplayer])
            tot = 0
            for a in (m, ~m):
                best = max(cands, key=lambda c: per[c][a].mean())
                tot += per[best][~a].sum()
            scores.append(tot / len(qplayer))
        return np.mean(scores), scores

    print('基準（P6 + CSLS，不加 embedding）：%.4f' % base)
    print('%-16s %-24s %-24s' % ('組合', '同一批挑 w（舊做法）', '交叉驗證（5 次切法）'))
    out = {}
    for spec in specs:
        same = max(WEIGHTS, key=lambda w: per[(spec, w)].mean())
        m, sc = cv([(spec, w) for w in WEIGHTS])
        out[spec] = {'same_set': float(per[(spec, same)].mean()), 'w': int(same), 'cv': float(m)}
        print('%-16s %.4f（w=%-2d）              %.4f（%s）' % (spec, per[(spec, same)].mean(), same, m, ' '.join('%.3f' % x for x in sc)), flush=True)
    if len(specs) > 1:
        m, sc = cv([(s, w) for s in specs for w in WEIGHTS])
        print('在全部組合裡挑（交叉驗證）：%.4f（%s）' % (m, ' '.join('%.3f' % x for x in sc)))
    return out


if __name__ == '__main__':
    main(sys.argv[1:])

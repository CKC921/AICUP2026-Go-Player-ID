"""競賽二 B7：每手相對下限（規則見 EXPERIMENTS.md 11/21，看結果前寫定）。python kg_clip.py → logs/kg_clip.json"""
import json

import numpy as np
import pandas as pd

from kg_fusion import Fusion, kg_features
from rank_v2 import expected_score_decision, rank_score

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
z_ = lambda n: np.zeros((n, 0))
CS = (None, 0.5, 1, 2, 4)


def phase_sums(path, c):
    m = np.load(path, allow_pickle=True)
    lp = m['lp'].astype(np.float32)
    if c is not None:
        mx = lp.max(1, keepdims=True); lp = mx + np.maximum(lp - mx, -c)
    ph = np.digitize(m['move_idx'], (50, 150)); o = m['offsets']
    gi = np.repeat(np.arange(len(o) - 1), np.diff(o))
    S = np.zeros((len(o) - 1, 10, 3)); C = np.zeros((len(o) - 1, 3))
    for p in range(3):
        k = ph == p
        np.add.at(S[:, :, p], gi[k], lp[k]); np.add.at(C[:, p], gi[k], 1)
    return list(m['ids']), S, C


def qscore(G, groups, Y):
    qs = []
    for key, ix in groups.items():
        ix = np.array(ix)
        qs += [(ix[:5], 5), (ix[5:10], 5), (ix[:10], 10)] if len(ix) >= 10 else [(ix[:5], 5)]
    yq = np.array([Y[i[0]] for i, _ in qs]); pl = [groups_key for groups_key, ix in groups.items() for _ in range(3 if len(ix) >= 10 else 1)]
    s = rank_score(expected_score_decision(np.stack([G[i].mean(0) for i, _ in qs]) * 4), yq)
    return s, yq, np.array(pl, dtype=object)


def main():
    tr = pd.read_csv('rank-packed/kg_train_games.csv').set_index('key')
    he = pd.read_csv('rank-packed/kg_holdout_ext_games.csv').set_index('key')
    data = {}
    for c in CS:
        ids, S, C = phase_sums('logs/kg_train8k_moves.npz', c); hids, hS, hC = phase_sums('logs/kg_holdout_ext_moves.npz', c)
        data[c] = (ids, kg_features(S, C), hids, kg_features(hS, hC))
    ids, hids = data[None][0], data[None][2]
    y = tr.loc[ids, 'rank'].map(L.index).values; pid = tr.loc[ids, 'player_id'].values
    hy = he.loc[hids, 'rank'].map(L.index).values; hp = he.loc[hids, 'player_id'].values; hc = he.loc[hids, 'color'].values
    up = np.unique(pid); cv = {c: [] for c in CS}
    for r in range(5):
        half = set(np.random.default_rng(500 + r).choice(up, len(up) // 2, replace=False)); a = np.array([p in half for p in pid])
        for A, Bm in ((a, ~a), (~a, a)):
            for c in CS:
                X = data[c][1]; m = Fusion(use_cnn=False).fit(X[A], z_(A.sum()), y[A])
                G = m.game_logp(X[Bm], z_(Bm.sum())); gr = {}
                for j, p in enumerate(pid[Bm]):
                    gr.setdefault(p, []).append(j)
                cv[c].append(qscore(G, gr, y[Bm])[0].mean())
    for c in CS:
        print('第一批內部交叉驗證 c=%s：%.4f' % (c, np.mean(cv[c])), flush=True)
    best = max(CS[1:], key=lambda c: np.mean(cv[c]))
    print('挑到 c=%s（基準不截斷 %.4f）' % (best, np.mean(cv[None])), flush=True)
    gr = {}
    for j, (p, c_) in enumerate(zip(hp, hc)):
        gr.setdefault((p, c_), []).append(j)
    res = {}
    for c in (None, best):
        m = Fusion(use_cnn=False).fit(data[c][1], z_(len(y)), y)
        res[c] = qscore(m.game_logp(data[c][3], z_(len(hy))), gr, hy)
    s0, yq, pl = res[None]; s1 = res[best][0]; d = s1 - s0
    pk = np.array([str(k) for k in pl]); upk = np.unique(pk); pidx = {p: np.where(pk == p)[0] for p in upk}
    rng = np.random.default_rng(0); B = [np.concatenate([pidx[p] for p in rng.choice(upk, len(upk))]) for _ in range(1000)]
    lo, hi = np.percentile([d[b].mean() for b in B], [2.5, 97.5])
    sig = [L[k] for k in range(10) if np.percentile([d[b][yq[b] == k].mean() for b in B if (yq[b] == k).any()], 97.5) < 0]
    ok = d.mean() >= 0.03 and not sig
    print('holdout_ext %d 題（只用目標）：不截斷 %.4f → c=%s %.4f（%+.4f，%+.4f～%+.4f）｜各等級 %s｜顯著退步 %s → %s' % (
        len(yq), s0.mean(), best, s1.mean(), d.mean(), lo, hi, ' '.join('%s %+.3f' % (L[k], d[yq == k].mean()) for k in range(10)),
        '、'.join(sig) or '無', '通過' if ok else '沒通過'), flush=True)
    json.dump({'cv': {str(c): float(np.mean(v)) for c, v in cv.items()}, 'best': best, 'base': float(s0.mean()), 'new': float(s1.mean()),
               'gain': float(d.mean()), 'ci': [float(lo), float(hi)], 'sig_bad': sig, 'pass': bool(ok)}, open('logs/kg_clip.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

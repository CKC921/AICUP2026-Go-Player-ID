"""競賽二 B5 第一階段：學習式每手聚合（規則見 EXPERIMENTS.md 11/22）。python kg_b5.py → logs/kg_b5.json"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from kg_clip import phase_sums
from kg_fusion import Fusion, kg_features
from rank_v2 import expected_score_decision, rank_score

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
z_ = lambda n: np.zeros((n, 0))
torch.manual_seed(0); torch.set_num_threads(8)


def move_feats(path):
    m = np.load(path, allow_pickle=True)
    lp, top, rk = m['lp'].astype(np.float32), m['top'].astype(np.float32), m['rank'].astype(np.float32)
    mx = lp.max(1, keepdims=True)
    X = np.concatenate([lp - mx, mx, top - lp, np.log1p(rk), m['move_idx'][:, None].astype(np.float32) / 200], 1)
    return list(m['ids']), m['offsets'], X, lp - mx


class B5(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(32, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.att = nn.Linear(d, 1); self.w = nn.Linear(d, 1)
        self.out = nn.Linear(2 * d, 10); self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, rel, mask):
        h = self.f(x); m = mask.float()[..., None]
        a = torch.softmax(self.att(h).squeeze(-1).masked_fill(~mask, -1e4), 1)[..., None]
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        w = Fn.softplus(self.w(h)) * m
        lik = (w * rel).sum(1) / w.sum(1).clamp(min=1e-6)
        return self.out(torch.cat([(a * h).sum(1), mean], 1)) + self.beta * lik * 10


def batches(off, X, R, rows, mu, sd):
    lens = [off[r + 1] - off[r] for r in rows]; Lm = max(lens)
    x = torch.zeros(len(rows), Lm, 32); rel = torch.zeros(len(rows), Lm, 10); mk = torch.zeros(len(rows), Lm, dtype=torch.bool)
    for i, r in enumerate(rows):
        a, b = off[r], off[r + 1]
        x[i, :b - a] = torch.from_numpy((X[a:b] - mu) / sd); rel[i, :b - a] = torch.from_numpy(R[a:b]); mk[i, :b - a] = True
    return x, rel, mk


def main():
    tr = pd.read_csv('rank-packed/kg_train_games.csv').set_index('key'); he = pd.read_csv('rank-packed/kg_holdout_ext_games.csv').set_index('key')
    ids, off, X, R = move_feats('logs/kg_train8k_moves.npz'); hids, hoff, HX, HR = move_feats('logs/kg_holdout_ext_moves.npz')
    y = tr.loc[ids, 'rank'].map(L.index).values; pid = tr.loc[ids, 'player_id'].values
    hy = he.loc[hids, 'rank'].map(L.index).values
    mu, sd = X.mean(0), X.std(0) + 1e-6
    rng = np.random.default_rng(0); up = np.unique(pid); vp = set(rng.choice(up, len(up) // 10, replace=False))
    va = np.array([p in vp for p in pid]); tri, vai = np.where(~va)[0], np.where(va)[0]
    model = B5(); opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    yt = torch.from_numpy(y)
    best, state = 1e9, None
    for ep in range(30):
        model.train(); perm = rng.permutation(tri)
        for s in range(0, len(perm), 64):
            r = perm[s:s + 64]; loss = Fn.cross_entropy(model(*batches(off, X, R, r, mu, sd)), yt[r])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([Fn.cross_entropy(model(*batches(off, X, R, vai[s:s + 256], mu, sd)), yt[vai[s:s + 256]], reduction='sum').item()
                                for s in range(0, len(vai), 256)]) * 256 / 256) / 1
            vl = sum(Fn.cross_entropy(model(*batches(off, X, R, vai[s:s + 256], mu, sd)), yt[vai[s:s + 256]], reduction='sum').item()
                     for s in range(0, len(vai), 256)) / len(vai)
        if vl < best:
            best, best_ep, state = vl, ep + 1, {k: v.clone() for k, v in model.state_dict().items()}
        print('epoch %d 驗證單盤 log 損失 %.4f（最佳 %.4f @ %d）' % (ep + 1, vl, best, best_ep), flush=True)
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        GB = torch.cat([Fn.log_softmax(model(*batches(hoff, HX, HR, np.arange(s, min(s + 256, len(hids))), mu, sd)), 1)
                        for s in range(0, len(hids), 256)]).numpy()
    # LR 基準（同 B7 的不截斷版本，用全部 8,000 盤）
    _, S, C = phase_sums('logs/kg_train8k_moves.npz', None); _, hS, hC = phase_sums('logs/kg_holdout_ext_moves.npz', None)
    lr = Fusion(use_cnn=False).fit(kg_features(S, C), z_(len(y)), y); GL = lr.game_logp(kg_features(hS, hC), z_(len(hy)))
    gr = {}
    for j, (p, c) in enumerate(zip(he.loc[hids, 'player_id'], he.loc[hids, 'color'])):
        gr.setdefault((p, c), []).append(j)
    qs, qp = [], []
    for k_, ix in gr.items():
        ix = np.array(ix); qs += [ix[:5], ix[5:10], ix[:10]]; qp += [str(k_)] * 3
    Y = np.array([hy[i[0]] for i in qs]); qp = np.array(qp)
    sc = lambda G: rank_score(expected_score_decision(np.stack([G[i].mean(0) for i in qs]) * 4), Y)
    sL, sB, sE = sc(GL), sc(GB), sc(0.5 * GB + 0.5 * GL); d = sE - sL
    upk = np.unique(qp); pidx = {p: np.where(qp == p)[0] for p in upk}
    rb = np.random.default_rng(0); B = [np.concatenate([pidx[p] for p in rb.choice(upk, len(upk))]) for _ in range(1000)]
    lo, hi = np.percentile([d[b].mean() for b in B], [2.5, 97.5])
    sig = [L[k] for k in range(10) if np.percentile([d[b][Y[b] == k].mean() for b in B if (Y[b] == k).any()], 97.5) < 0]
    ok = d.mean() >= 0.03 and not sig
    print('holdout_ext %d 題（只用目標）：LR %.4f｜B5 單獨 %.4f（%+.4f）｜B5E %.4f（%+.4f，%+.4f～%+.4f）' % (
        len(Y), sL.mean(), sB.mean(), sB.mean() - sL.mean(), sE.mean(), d.mean(), lo, hi), flush=True)
    print('  B5E 各等級 %s｜顯著退步 %s → %s' % (' '.join('%s %+.3f' % (L[k], d[Y == k].mean()) for k in range(10)), '、'.join(sig) or '無',
                                         '通過（排第二階段）' if ok else '沒通過'), flush=True)
    json.dump({'best_ep': best_ep, 'val_ll': best, 'LR': float(sL.mean()), 'B5': float(sB.mean()), 'B5E': float(sE.mean()), 'gain': float(d.mean()),
               'ci': [float(lo), float(hi)], 'sig_bad': sig, 'pass': bool(ok)}, open('logs/kg_b5.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

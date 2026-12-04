"""競賽二 B8：題目層級訓練的校正模型（規則見 EXPERIMENTS.md 11/21）。python kg_qlevel.py → logs/kg_qlevel.json"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_oppmarg import raw
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision, rank_score

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
z_ = lambda n: np.zeros((n, 0))


class QModel:
    def fit(self, X, qsets, qy, qw, l2=1e-3):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        G = max(len(s) for s in qsets)
        idx = torch.zeros(len(qsets), G, dtype=torch.long); msk = torch.zeros(len(qsets), G)
        for i, s in enumerate(qsets):
            idx[i, :len(s)] = torch.tensor(s); msk[i, :len(s)] = 1
        ln = torch.log(msk.sum(1)); yt = torch.tensor(qy); wt = torch.tensor(qw, dtype=torch.float32)
        W = torch.zeros(X.shape[1], 10, requires_grad=True); b = torch.zeros(10, requires_grad=True)
        ac = torch.tensor([0.0, 1.0], requires_grad=True)
        opt = torch.optim.LBFGS([W, b, ac], max_iter=500, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            g = Xt @ W
            m = (g[idx] * msk[..., None]).sum(1) / msk.sum(1, keepdims=True)
            logit = (ac[0] * ln + ac[1])[:, None] * m + b
            loss = (torch.nn.functional.cross_entropy(logit, yt, reduction='none') * wt).sum() / wt.sum() + l2 * (W ** 2).sum()
            loss.backward(); return loss
        opt.step(closure)
        self.W, self.b, self.ac = W.detach().numpy(), b.detach().numpy(), ac.detach().numpy()
        return self

    def qlogit(self, X, qsets):
        g = ((X - self.mu) / self.sd) @ self.W
        return np.stack([(self.ac[0] * np.log(len(s)) + self.ac[1]) * g[s].mean(0) + self.b for s in qsets])


def main():
    ts, tc, os_, oc, tr, _ = raw(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    y = tr['rank'].map(L.index).values; Xt = kg_features(ts, tc)
    m3 = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y)
    rng = np.random.default_rng(0); qsets, qy, qw = [], [], []
    for (p, c), d in tr.groupby(['player_id', 'color']):
        ix = d.index.values
        for _ in range(20):
            if len(ix) >= 5:
                qsets.append(np.sort(rng.choice(ix, 5, replace=False))); qy.append(y[ix[0]]); qw.append(1.0)
        if len(ix) >= 10:
            qsets.append(ix[:10]); qy.append(y[ix[0]]); qw.append(20.0)
    print('訓練題目 %d（玩家 × 執色 %d 組）' % (len(qsets), tr.groupby(['player_id', 'color']).ngroups), flush=True)
    qm = QModel().fit(Xt, qsets, np.array(qy), np.array(qw))
    print('s(n) = %.3f·log n + %.3f → n=5 %.2f、10 %.2f、20 %.2f' % (qm.ac[0], qm.ac[1], *(qm.ac[0] * np.log(n) + qm.ac[1] for n in (5, 10, 20))), flush=True)
    hts, htc, hos, hoc, hg, _ = raw(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                                    ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    hy = hg['rank'].map(L.index).values; HX = merged_feat(hts, htc, hos, hoc)
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups); ns = np.array([n for _, n, _ in qs]); Y = np.array([hy[i[0]] for _, _, i in qs]); P = np.array([p for p, _, _ in qs])
    G3 = m3.game_logp(HX, z_(len(hy)))
    s3 = rank_score(expected_score_decision(np.stack([G3[i].mean(0) for _, _, i in qs]) * 4), Y)
    s8 = rank_score(expected_score_decision(qm.qlogit(HX, [i for _, _, i in qs])), Y); d = s8 - s3
    up = np.unique(P); pidx = {p: np.where(P == p)[0] for p in up}
    rb = np.random.default_rng(0); B = [np.concatenate([pidx[p] for p in rb.choice(up, len(up))]) for _ in range(1000)]
    lo, hi = np.percentile([d[b].mean() for b in B], [2.5, 97.5])
    sig = [L[k] for k in range(10) if np.percentile([d[b][Y[b] == k].mean() for b in B if (Y[b] == k).any()], 97.5) < 0]
    ok = d.mean() >= 0.03 and not sig
    print('holdout %d 題：kg3 %.4f → B8 %.4f（%+.4f，%+.4f～%+.4f）｜5/10/15/20 盤 %s' % (
        len(Y), s3.mean(), s8.mean(), d.mean(), lo, hi, ' '.join('%+.4f' % d[ns == n].mean() for n in (5, 10, 15, 20))), flush=True)
    print('  各等級 %s｜顯著退步 %s → %s' % (' '.join('%s %+.3f' % (L[k], d[Y == k].mean()) for k in range(10)), '、'.join(sig) or '無',
                                       '通過' if ok else '沒通過'), flush=True)
    json.dump({'kg3': float(s3.mean()), 'B8': float(s8.mean()), 'gain': float(d.mean()), 'ci': [float(lo), float(hi)],
               'by_n': [float(d[ns == n].mean()) for n in (5, 10, 15, 20)], 'sig_bad': sig, 'pass': bool(ok)},
              open('logs/kg_qlevel.json', 'w'), ensure_ascii=False, indent=1)
    if ok:
        print('通過：之後再寫提交檔（kg3 同一套測試特徵）', flush=True)


if __name__ == '__main__':
    main()

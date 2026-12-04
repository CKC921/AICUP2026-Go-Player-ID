"""B16：學習式每盤證據（多特徵 LR，用訓練第 1–3 批 12.8 萬盤訓練）→ kg3 + λ·B16 交叉驗證（規則見 EXPERIMENTS.md B16）。"""
import json, re
import numpy as np, pandas as pd
import torch
import kg_rank as K
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_oppmarg import raw
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision, rank_score
class LogisticRegression:      # 沒有 sklearn → torch 版多項式 LR（L2 = 1 / (2C·N)，LBFGS）
    def __init__(self, C=1.0, max_iter=300): self.C, self.it = C, max_iter
    def fit(self, X, y):
        Xt = torch.tensor(X, dtype=torch.float64); yt = torch.tensor(y); n, d = Xt.shape
        self.W = torch.zeros(d, 10, dtype=torch.float64, requires_grad=True); self.b = torch.zeros(10, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([self.W, self.b], max_iter=self.it, line_search_fn='strong_wolfe')
        def clo():
            opt.zero_grad(); loss = torch.nn.functional.cross_entropy(Xt @ self.W + self.b, yt) + (self.W ** 2).sum() / (2 * self.C * n); loss.backward(); return loss
        opt.step(clo); return self
    def predict_proba(self, X):
        with torch.no_grad(): return torch.softmax(torch.tensor(X, dtype=torch.float64) @ self.W + self.b, 1).numpy()
    def predict(self, X): return self.predict_proba(X).argmax(1)


L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']; TAU = 0.03; LAM = (0.3, 0.5, 1.0, 1.5, 2.0, 3.0)
unit = lambda V: V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
rows = []
for n in ('', '2', '3', '4', '5', '6', '7'):
    d = pd.read_csv('rank-packed/kg_trunk_trainpl%s_games.csv' % n); d['set'] = int(n or 1); rows.append(d)
meta = pd.concat(rows, ignore_index=True).drop_duplicates('key').set_index('key')
z = np.load('logs/b10_emb_trainref.npz', allow_pickle=True); rid = list(z['ids']); RE = unit(np.nan_to_num(z['emb'])); rpos = {k: i for i, k in enumerate(rid)}
m = meta.loc[rid]; ref = (m['set'].values <= 5) & (np.abs(RE).sum(1) > 0)
players = np.array(sorted(m['player_id'][ref].unique())); pidx = {p: i for i, p in enumerate(players)}
pi = np.array([pidx.get(p, -1) for p in m['player_id']]); Pm = np.zeros((len(players), RE.shape[1])); np.add.at(Pm, pi[ref], RE[ref]); Pm = unit(Pm)
prank = m[ref].groupby('player_id')['rank'].first().reindex(players).map(L.index).values
OH = np.eye(10)[prank]


def post(V, excl=None):
    """→ (rank 分布 10 維, 最像機率, 熵)；excl：每列要排除的玩家（-1 = 不排除）。"""
    V = unit(np.nan_to_num(V)); Q = np.zeros((len(V), 10)); C = np.zeros(len(V)); H = np.zeros(len(V))
    for s0 in range(0, len(V), 2000):
        S = V[s0:s0 + 2000] @ Pm.T / TAU; S -= S.max(1, keepdims=True); P = np.exp(S)
        if excl is not None:
            ex = excl[s0:s0 + 2000]; w = ex >= 0; P[np.where(w)[0], ex[w]] = 0
        P /= P.sum(1, keepdims=True); Q[s0:s0 + 2000] = P @ OH; C[s0:s0 + 2000] = P.max(1); H[s0:s0 + 2000] = -(P * np.log(P + 1e-12)).sum(1)
    return Q, C, H


hd_of = lambda sgfs: np.array([int(re.search(r'HD\[(\d+)\]', s).group(1)) if re.search(r'HD\[(\d+)\]', s) else 0 for s in sgfs])
bucket = lambda hd, tc: np.where(hd == 0, 0, np.where(hd == 1, np.where(tc == 'B', 1, 2), np.where(tc == 'B', 3, 4)))


def feats(Qo, Co, Ho, Qt, b):
    return np.concatenate([np.log(Qo + 1e-3), np.log(Qt + 1e-3), Co[:, None], Ho[:, None], np.eye(5)[b]], 1)


# 訓練資料：第 1–3 批
X, Y, G = [], [], []
for n in (1, 2, 3):
    zo = np.load('logs/b10_emb_trainopp%d.npz' % n, allow_pickle=True); keys = list(zo['ids'])
    mm = meta.loc[keys]; self_ = np.array([pidx.get(p, -1) for p in mm['player_id']])
    sg = K.load_training_sgf(keys); b = bucket(hd_of([sg[k] for k in keys]), mm['color'].values)
    Qo, Co, Ho = post(zo['emb'], self_)
    Et = RE[[rpos[k] for k in keys]]; Qt, _, _ = post(Et, self_)
    X.append(feats(Qo, Co, Ho, Qt, b)); Y.append(mm['rank'].map(L.index).values); G.append(mm['player_id'].values)
    print('第 %d 批：%d 盤' % (n, len(keys)), flush=True)
X, Y, G = np.concatenate(X), np.concatenate(Y), np.concatenate(G)
ok = np.isfinite(X).all(1); X, Y, G = X[ok], Y[ok], G[ok]
mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = (X - mu) / sd
up = np.unique(G); rng = np.random.default_rng(0); fold = dict(zip(up, rng.integers(0, 3, len(up)))); F = np.array([fold[g] for g in G])
best = None
for Cc in (0.1, 1.0):
    ll = 0.0
    for f in range(3):
        lr = LogisticRegression(C=Cc, max_iter=300).fit(Xs[F != f], Y[F != f]); p = lr.predict_proba(Xs[F == f]); ll += np.log(p[np.arange(len(p)), Y[F == f]] + 1e-12).sum()
    print('C %g：3 折 log 機率 %.4f' % (Cc, ll / len(Y)), flush=True)
    if best is None or ll > best[1]: best = (Cc, ll)
lr = LogisticRegression(C=best[0], max_iter=300).fit(Xs, Y); prior = np.bincount(Y, minlength=10) / len(Y)
print('→ C %g；訓練資料單盤準確率 %.3f' % (best[0], (lr.predict(Xs) == Y).mean()), flush=True)
ev = lambda Xn: np.log(lr.predict_proba((Xn - mu) / sd) + 1e-12) - np.log(prior)
# holdout / 測試
hg = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')], ignore_index=True)
sh = K.load_training_sgf(hg['key']); bh = bucket(hd_of([sh[k] for k in hg['key']]), hg['color'].values)
Qo, Co, Ho = post(np.load('logs/b10_emb_holdout_o.npz', allow_pickle=True)['emb']); Qt, _, _ = post(np.load('logs/b10_emb_holdout_t.npz', allow_pickle=True)['emb'])
EHo = ev(feats(Qo, Co, Ho, Qt, bh))
tid, tcol, tsgf = [], [], []
for split in ('public', 'private'):
    t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
    for _, r in t.iterrows():
        for i in range(1, int(r['num_games']) + 1):
            tid.append('%s#%d' % (r['question_id'], i)); tcol.append(r['color_%d' % i]); tsgf.append(r['sgf_%d' % i])
bt = bucket(hd_of(tsgf), np.array(tcol))
Qo2, Co2, Ho2 = post(np.load('logs/b10_emb_test_o.npz', allow_pickle=True)['emb']); Qt2, _, _ = post(np.load('logs/b10_emb_test_t.npz', allow_pickle=True)['emb'])
ETe = ev(feats(Qo2, Co2, Ho2, Qt2, bt))
np.savez('logs/rank_head_B16_holdout.npz', ids=np.array(list(hg['key']), dtype=object), logp=EHo)
np.savez('logs/rank_head_B16_test.npz', ids=np.array(tid, dtype=object), logp=ETe)
# 交叉驗證（比較對象 kg3 + B10）
z_ = lambda n: np.zeros((n, 0))
ts, tc, os_, oc, tr, _ = raw(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
m3 = Fusion(use_cnn=False).fit(kg_features(ts, tc), z_(len(tr)), tr['rank'].map(L.index).values)
hts, htc, hos, hoc, hg2, _ = raw(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                                 ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
hy = hg['rank'].map(L.index).values; G3 = m3.game_logp(merged_feat(hts, htc, hos, hoc), z_(len(hy)))
zb = np.load('logs/rank_head_B10_holdout.npz', allow_pickle=True); HB = dict(zip(zb['ids'], zb['logp'])); GB = np.stack([HB[k] for k in hg['key']])
groups = {}
for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])): groups.setdefault((p, c), []).append(i)
qs = questions(groups); Yq = np.array([hy[i[0]] for _, _, i in qs]); Pq = np.array([p for p, _, _ in qs])
agg = lambda Gm: np.stack([Gm[i].mean(0) for _, _, i in qs])
M3, MB, M16 = agg(G3), agg(GB), agg(EHo)
s3 = rank_score(expected_score_decision(M3 * 4), Yq); sB = rank_score(expected_score_decision((M3 + MB) * 4), Yq)
alone = rank_score(expected_score_decision(M16 * 4), Yq).mean()
per = {l: rank_score(expected_score_decision((M3 + l * M16) * 4), Yq) for l in LAM}
upq = np.unique(Pq); cvs = np.zeros(len(Yq)); picks = []
for r in range(5):
    half = set(np.random.default_rng(1300 + r).choice(upq, len(upq) // 2, replace=False)); A = np.array([p in half for p in Pq])
    for S in (A, ~A):
        k = max(per, key=lambda k: per[k][S].mean()); picks.append(k); cvs[~S] += per[k][~S] / 5
rb = np.random.default_rng(0); pix = {p: np.where(Pq == p)[0] for p in upq}
BS = [np.concatenate([pix[p] for p in rb.choice(upq, len(upq))]) for _ in range(1000)]
d = cvs - sB; lo, hi = np.percentile([d[b].mean() for b in BS], [2.5, 97.5])
sig = [L[k] for k in range(10) if np.percentile([d[b][Yq[b] == k].mean() for b in BS if (Yq[b] == k).any()], 97.5) < 0]
passA = d.mean() >= 0.03 and not sig; passB = d.mean() >= 0.01 and lo > 0 and not sig
print('B16 單獨 %.4f｜kg3 %.4f｜kg3+B10 %.4f｜kg3+λ·B16 交叉驗證 %.4f（比 B10 %+.4f，%+.4f～%+.4f；比 kg3 %+.4f）挑到 %s' % (alone, s3.mean(), sB.mean(), cvs.mean(), d.mean(), lo, hi, (cvs - s3).mean(), picks), flush=True)
print('  各等級（比 B10）%s｜顯著退步 %s → %s' % (' '.join('%s %+.3f' % (L[k], d[Yq == k].mean()) for k in range(10)), '、'.join(sig) or '無',
      '建議上傳' if passA else ('需要 Public 驗證' if passB else '沒通過')), flush=True)
out = {'cv': float(cvs.mean()), 'gain_vs_B10': float(d.mean()), 'ci': [float(lo), float(hi)], 'sig_bad': sig, 'passA': bool(passA), 'passB': bool(passB), 'picks': picks, 'alone': float(alone), 'C': best[0]}
if passA or passB:
    lam = max(LAM, key=lambda l: per[l].mean()); out['lam'] = lam
    import kg_rl_submit; kg_rl_submit.main('B16', lam)
json.dump(out, open('logs/b16_eval.json', 'w'), indent=1, ensure_ascii=False)

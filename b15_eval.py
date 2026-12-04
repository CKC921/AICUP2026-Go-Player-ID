"""B15：個人化配對（每位訓練玩家平常面對的目標等級分布）→ rank_head_B15_{holdout,test}.npz → 交叉驗證（規則見 EXPERIMENTS.md B15）。
  python b15_eval.py A|B
"""
import json, os, re, sys
import numpy as np, pandas as pd
import kg_rank as K
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_oppmarg import raw
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision, rank_score
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
TAU = 0.03; ALPHAS = (2.0, 5.0, 10.0); LAM = (0.3, 0.5, 1.0, 1.5, 2.0, 3.0)
unit = lambda V: V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
look = sys.argv[1]
rows = []
for n in ('', '2', '3', '4', '5', '6', '7'):
    d = pd.read_csv('rank-packed/kg_trunk_trainpl%s_games.csv' % n); d['set'] = int(n or 1); rows.append(d)
meta = pd.concat(rows, ignore_index=True).drop_duplicates('key').set_index('key')
z = np.load('logs/b10_emb_trainref.npz', allow_pickle=True); ids = list(z['ids']); E = unit(np.nan_to_num(z['emb']))
m = meta.loc[ids]; ref = (m['set'].values <= 5) & (np.abs(E).sum(1) > 0)
players = np.array(sorted(m['player_id'][ref].unique())); pidx = {p: i for i, p in enumerate(players)}
pi = np.array([pidx.get(p, -1) for p in m['player_id']]); Pm = np.zeros((len(players), E.shape[1])); np.add.at(Pm, pi[ref], E[ref]); Pm = unit(Pm)
prank = m[ref].groupby('player_id')['rank'].first().reindex(players).map(L.index).values
NP = len(players)


def softmax_players(V, excl=None):
    V = unit(np.nan_to_num(V)); out = []
    for s0 in range(0, len(V), 2000):
        S = V[s0:s0 + 2000] @ Pm.T / TAU; S -= S.max(1, keepdims=True); P = np.exp(S)
        if excl is not None:
            ex = excl[s0:s0 + 2000]; w = ex >= 0; P[np.where(w)[0], ex[w]] = 0
        P /= P.sum(1, keepdims=True); out.append(P.astype(np.float32))
    return out


hd_of = lambda sgfs: np.array([int(re.search(r'HD\[(\d+)\]', s).group(1)) if re.search(r'HD\[(\d+)\]', s) else 0 for s in sgfs])
bucket = lambda hd, tc: np.where(hd == 0, 0, np.where(hd == 1, np.where(tc == 'B', 1, 2), np.where(tc == 'B', 3, 4)))
# B10 的關係矩陣（第一批 8,000 盤）
g8 = pd.read_csv('rank-packed/kg_train_games.csv'); E8 = np.load('logs/b10_emb_train8k_o.npz', allow_pickle=True)['emb']
Q8 = np.concatenate([P @ np.eye(10)[prank] for P in softmax_players(E8)])
s8 = K.load_training_sgf(g8['key']); b8 = bucket(hd_of([s8[k] for k in g8['key']]), g8['color'].values); y8 = g8['rank'].map(L.index).values
Cb = np.ones((5, 10, 10))
for b, t, q in zip(b8, y8, Q8): Cb[b, t] += q
Pt_o = Cb / Cb.sum(1, keepdims=True); Pb = Cb.sum(2) / Cb.sum((1, 2))[:, None]
# 個人化計數
done = [n for n in range(1, 8) if os.path.exists('logs/b10_emb_trainopp%d.npz' % n)]
print('look %s：用第 %s 批對手方' % (look, done), flush=True)
Cj = np.zeros((NP, 10)); ng = 0
for n in done:
    zo = np.load('logs/b10_emb_trainopp%d.npz' % n, allow_pickle=True); keys = list(zo['ids'])
    mm = meta.loc[keys]; sg = K.load_training_sgf(keys); hd = hd_of([sg[k] for k in keys]); keep = (hd == 0) & np.isfinite(zo['emb'][:, 0])
    tX = mm['rank'].map(L.index).values; selfi = np.array([pidx.get(p, -1) for p in mm['player_id']])
    idx = np.where(keep)[0]
    Ps = softmax_players(zo['emb'][idx], selfi[idx])
    o = 0
    for P in Ps:
        tt = tX[idx[o:o + len(P)]]
        for t in range(10):
            w = tt == t
            if w.any(): Cj[:, t] += P[w].sum(0)
        o += len(P)
    ng += len(idx)
print('個人化計數：%d 盤（HD0）；每位玩家有效盤數中位數 %.1f' % (ng, np.median(Cj.sum(1))), flush=True)
base = Pt_o[0][:, prank].T          # (NP, 10)：P(t | rank_j, HD0)


def evidence(Eo, b, alpha):
    Pp = (Cj + alpha * base) / (Cj.sum(1, keepdims=True) + alpha)
    Ps = softmax_players(Eo); P = np.concatenate(Ps)
    e_pers = np.log(P @ Pp + 1e-12) - np.log(Pb[0])
    Q = P @ np.eye(10)[prank]; e_b10 = np.log(np.einsum('no,nto->nt', Q, Pt_o[b]) + 1e-12) - np.log(Pb[b])
    return np.where((b == 0)[:, None], e_pers, e_b10)


hg = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')], ignore_index=True)
sh = K.load_training_sgf(hg['key']); bh = bucket(hd_of([sh[k] for k in hg['key']]), hg['color'].values)
Eh = np.load('logs/b10_emb_holdout_o.npz', allow_pickle=True)['emb']
EH = {a: evidence(Eh, bh, a) for a in ALPHAS}
# 交叉驗證（同 kg_rl_eval / b12_cv）
z_ = lambda n: np.zeros((n, 0))
ts, tc, os_, oc, tr, _ = raw(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
m3 = Fusion(use_cnn=False).fit(kg_features(ts, tc), z_(len(tr)), tr['rank'].map(L.index).values)
hts, htc, hos, hoc, hg2, _ = raw(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                                 ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
assert list(hg2['key']) == list(hg['key'])
hy = hg['rank'].map(L.index).values; G3 = m3.game_logp(merged_feat(hts, htc, hos, hoc), z_(len(hy)))
zb = np.load('logs/rank_head_B10_holdout.npz', allow_pickle=True); HB = dict(zip(zb['ids'], zb['logp'])); GB = np.stack([HB[k] for k in hg['key']])
groups = {}
for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])): groups.setdefault((p, c), []).append(i)
qs = questions(groups); Y = np.array([hy[i[0]] for _, _, i in qs]); Pq = np.array([p for p, _, _ in qs])
agg = lambda G: np.stack([G[i].mean(0) for _, _, i in qs])
M3, MB = agg(G3), agg(GB); MA = {a: agg(EH[a]) for a in ALPHAS}
s3 = rank_score(expected_score_decision(M3 * 4), Y); sB = rank_score(expected_score_decision((M3 + MB) * 4), Y)
alone = {a: float(rank_score(expected_score_decision(MA[a] * 4), Y).mean()) for a in ALPHAS}
per = {(l, a): rank_score(expected_score_decision((M3 + l * MA[a]) * 4), Y) for l in LAM for a in ALPHAS}
up = np.unique(Pq); cvs = np.zeros(len(Y)); picks = []
for r in range(5):
    half = set(np.random.default_rng(1300 + r).choice(up, len(up) // 2, replace=False)); A = np.array([p in half for p in Pq])
    for S in (A, ~A):
        k = max(per, key=lambda k: per[k][S].mean()); picks.append(k); cvs[~S] += per[k][~S] / 5
rb = np.random.default_rng(0); pix = {p: np.where(Pq == p)[0] for p in up}
BS = [np.concatenate([pix[p] for p in rb.choice(up, len(up))]) for _ in range(1000)]
d = cvs - sB; lo, hi = np.percentile([d[b].mean() for b in BS], [2.5, 97.5])
sig = [L[k] for k in range(10) if np.percentile([d[b][Y[b] == k].mean() for b in BS if (Y[b] == k).any()], 97.5) < 0]
ok = d.mean() >= 0.03 and not sig
print('B15 單獨 %s｜kg3 %.4f｜kg3+B10 %.4f｜kg3+λ·B15 交叉驗證 %.4f（比 B10 %+.4f，%+.4f～%+.4f；比 kg3 %+.4f）挑到 %s' % (
    {a: round(v, 4) for a, v in alone.items()}, s3.mean(), sB.mean(), cvs.mean(), d.mean(), lo, hi, (cvs - s3).mean(), picks), flush=True)
print('  各等級（比 B10）%s｜顯著退步 %s → %s' % (' '.join('%s %+.3f' % (L[k], d[Y == k].mean()) for k in range(10)), '、'.join(sig) or '無', '通過' if ok else '沒通過'), flush=True)
print('  全體最佳 %s %.4f' % max(((k, v.mean()) for k, v in per.items()), key=lambda x: x[1]), flush=True)
out = {'look': look, 'batches': done, 'cv': float(cvs.mean()), 'gain_vs_B10': float(d.mean()), 'ci': [float(lo), float(hi)], 'sig_bad': sig, 'pass': bool(ok),
       'picks': [list(k) for k in picks], 'alone': alone}
if ok:
    lam, a = max(per, key=lambda k: per[k].mean())
    tid, tcol, tsgf = [], [], []
    for split in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                tid.append('%s#%d' % (r['question_id'], i)); tcol.append(r['color_%d' % i]); tsgf.append(r['sgf_%d' % i])
    bt = bucket(hd_of(tsgf), np.array(tcol)); Et = np.load('logs/b10_emb_test_o.npz', allow_pickle=True)['emb']
    tag = 'B15' + look
    np.savez('logs/rank_head_%s_test.npz' % tag, ids=np.array(tid, dtype=object), logp=evidence(Et, bt, a))
    np.savez('logs/rank_head_%s_holdout.npz' % tag, ids=np.array(list(hg['key']), dtype=object), logp=EH[a])
    out['final'] = {'lam': lam, 'alpha': a}
    print('通過 → 產生 submission_rank_kg%s.csv（λ=%g、α=%g）' % (tag, lam, a), flush=True)
    import kg_rl_submit; kg_rl_submit.main(tag, lam)
json.dump(out, open('logs/b15_eval_%s.json' % look, 'w'), indent=1, ensure_ascii=False)

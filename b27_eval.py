"""B23：B20 + HLALL 嵌入、第 1–7 批參考；認人先驗 ∝ n_j^γ（n_j = 訓練資料總盤數）（規則見 EXPERIMENTS.md B20）。"""
import json, re, subprocess, sys
import numpy as np, pandas as pd
import kg_rank as K
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']; TAU = 0.03; GAMMAS = (1.0,)
unit = lambda V: V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
rows = [pd.read_csv('rank-packed/kg_trunk_trainpl%s_games.csv' % n).assign(set=int(n or 1)) for n in ('', '2', '3', '4', '5', '6', '7')]
meta = pd.concat(rows, ignore_index=True).drop_duplicates('key').set_index('key')
z = np.load('logs/b12_emb_trainref.npz', allow_pickle=True); ids = list(z['ids']); E = unit(np.nan_to_num(z['emb']))
m = meta.loc[ids]; ref = (m['set'].values <= 7) & (np.abs(E).sum(1) > 0)
players = np.array(sorted(m['player_id'][ref].unique())); pidx = {p: i for i, p in enumerate(players)}
pi = np.array([pidx.get(p, -1) for p in m['player_id']]); Pm = np.zeros((len(players), E.shape[1])); np.add.at(Pm, pi[ref], E[ref]); Pm = unit(Pm)
prank = m[ref].groupby('player_id')['rank'].first().reindex(players).map(L.index).values; OH = np.eye(10)[prank]
cnt = pd.read_csv('rank-packed/meta.csv', usecols=['player_id'])['player_id'].value_counts().reindex(players).fillna(1).values.astype(float)
print('每位訓練玩家總盤數：中位數 %d、最多 %d' % (np.median(cnt), cnt.max()), flush=True)


def rank_post(V, g):
    V = unit(np.nan_to_num(V)); Q = np.zeros((len(V), 10)); lp = g * np.log(cnt)
    for s0 in range(0, len(V), 4000):
        S = V[s0:s0 + 4000] @ Pm.T / TAU + lp; S -= S.max(1, keepdims=True); P = np.exp(S); P /= P.sum(1, keepdims=True); Q[s0:s0 + 4000] = P @ OH
    return Q


hd_of = lambda sgfs: np.array([int(re.search(r'HD\[(\d+)\]', s).group(1)) if re.search(r'HD\[(\d+)\]', s) else 0 for s in sgfs])
bucket = lambda hd, tc: np.where(hd == 0, 0, np.where(hd == 1, np.where(tc == 'B', 1, 2), np.where(tc == 'B', 3, 4)))
g8 = pd.read_csv('rank-packed/kg_train_games.csv'); E8 = np.load('logs/b12_emb_train8k_o.npz', allow_pickle=True)['emb']
s8 = K.load_training_sgf(g8['key']); b8 = bucket(hd_of([s8[k] for k in g8['key']]), g8['color'].values); y8 = g8['rank'].map(L.index).values
up = np.array(sorted(g8['player_id'].unique())); half = set(np.random.default_rng(0).choice(up, len(up) // 2, replace=False)); A = g8['player_id'].isin(half).values


def matrix(Q, sel):
    C = np.ones((5, 10, 10))
    for b, t, q in zip(b8[sel], y8[sel], Q[sel]): C[b, t] += q
    return C / C.sum(1, keepdims=True), C.sum(2) / C.sum((1, 2))[:, None]


best = None
for g in GAMMAS:
    Q8 = rank_post(E8, g); ll = 0.0
    for S in (A, ~A):
        Pt, Pb = matrix(Q8, S); T = ~S
        p = np.einsum('no,nto->nt', Q8[T], Pt[b8[T]]); ll += np.log(p[np.arange(T.sum()), y8[T]] + 1e-12).sum()
    print('γ %g：第一批（兩半互估）目標等級平均 log 機率 %.4f' % (g, ll / len(y8)), flush=True)
    if best is None or ll > best[1]: best = (g, ll)
g = best[0]; print('→ γ = %g' % g, flush=True)
def rank_post_ex(V, g, ex):
    V = unit(np.nan_to_num(V)); Q = np.zeros((len(V), 10)); lp = g * np.log(cnt)
    for s0 in range(0, len(V), 4000):
        S = V[s0:s0 + 4000] @ Pm.T / TAU + lp; S -= S.max(1, keepdims=True); P = np.exp(S)
        e = ex[s0:s0 + 4000]; w = e >= 0; P[np.where(w)[0], e[w]] = 0
        P /= P.sum(1, keepdims=True); Q[s0:s0 + 4000] = P @ OH
    return Q
C = np.ones((5, 10, 10)); nn = 0
for n in (1, 2, 3):
    zo = np.load('logs/b12_emb_trainopp%d.npz' % n, allow_pickle=True); keys = list(zo['ids'])
    gg = pd.read_csv('rank-packed/kg_trunk_trainpl%s_games.csv' % ('' if n == 1 else n)).set_index('key').loc[keys]
    sg = K.load_training_sgf(keys); bb = bucket(hd_of([sg[k] for k in keys]), gg['color'].values); yy = gg['rank'].map(L.index).values
    ex = np.array([pidx.get(p, -1) for p in gg['player_id']]); Q = rank_post_ex(zo['emb'], g, ex)
    for b, t, q in zip(bb, yy, Q): C[b, t] += q
    nn += len(keys)
Pt = C / C.sum(1, keepdims=True); Pb = C.sum(2) / C.sum((1, 2))[:, None]
print('關係矩陣：第 1–3 批對手方 %d 盤' % nn, flush=True)
ev = lambda Q, b: np.log(np.einsum('no,nto->nt', Q, Pt[b]) + 1e-12) - np.log(Pb[b])
hg = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')], ignore_index=True)
sh = K.load_training_sgf(hg['key']); bh = bucket(hd_of([sh[k] for k in hg['key']]), hg['color'].values)
tid, tcol, tsgf = [], [], []
for split in ('public', 'private'):
    t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
    for _, r in t.iterrows():
        for i in range(1, int(r['num_games']) + 1):
            tid.append('%s#%d' % (r['question_id'], i)); tcol.append(r['color_%d' % i]); tsgf.append(r['sgf_%d' % i])
bt = bucket(hd_of(tsgf), np.array(tcol))
Qh = rank_post(np.load('logs/b12_emb_holdout_o.npz', allow_pickle=True)['emb'], g); Qt = rank_post(np.load('logs/b12_emb_test_o.npz', allow_pickle=True)['emb'], g)
np.savez('logs/rank_head_B27_holdout.npz', ids=np.array(list(hg['key']), dtype=object), logp=ev(Qh, bh))
np.savez('logs/rank_head_B27_test.npz', ids=np.array(tid, dtype=object), logp=ev(Qt, bt))
yh = hg['rank'].map(L.index).values
print('holdout 對手期望等級和目標相關 %.3f（B10 0.870）' % np.corrcoef((Qh * np.arange(10)).sum(1), yh)[0, 1], flush=True)
json.dump({'gamma': g}, open('logs/b27_eval.json', 'w'))

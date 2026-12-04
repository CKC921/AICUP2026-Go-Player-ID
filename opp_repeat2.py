"""診斷：同一位目標玩家的不同棋局，對手是不是常常同一人？（第一批 8,000 盤對手方，HL5ENS 認人 posterior 的重疊）"""
import numpy as np, pandas as pd
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
unit = lambda V: V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
rows = []
for n in ('', '2', '3', '4', '5'):
    rows.append(pd.read_csv('rank-packed/kg_trunk_trainpl%s_games.csv' % n))
meta = pd.concat(rows, ignore_index=True).drop_duplicates('key').set_index('key')
z = np.load('logs/b10_emb_trainref.npz', allow_pickle=True); ids = list(z['ids']); E = unit(z['emb'])
keep = np.array([k in meta.index for k in ids]); ids = [k for k, f in zip(ids, keep) if f]; E = E[keep]
pl = meta.loc[ids, 'player_id'].values; players = np.array(sorted(set(pl))); pi = {p: i for i, p in enumerate(players)}
P = np.zeros((len(players), E.shape[1])); np.add.at(P, [pi[p] for p in pl], E); P = unit(P)
g8 = pd.read_csv('rank-packed/kg_train_games.csv'); z8 = np.load('logs/b10_emb_train8k_o.npz', allow_pickle=True); E8 = unit(np.nan_to_num(z8['emb']))
S = E8 @ P.T / 0.03; S -= S.max(1, keepdims=True); Q = np.exp(S); Q /= Q.sum(1, keepdims=True)
# 自己是目標玩家的那位（對手不可能是自己）→ 不排除也沒關係，只比較同人 vs 不同人
tp = g8['player_id'].values; rk = g8['rank'].map(L.index).values
same, diff = [], []
rng = np.random.default_rng(0)
by = {}
for i, p in enumerate(tp): by.setdefault(p, []).append(i)
for p, ii in by.items():
    for a in range(len(ii)):
        for b in range(a + 1, len(ii)):
            same.append(float(Q[ii[a]] @ Q[ii[b]]))
for _ in range(len(same)):
    a = rng.integers(len(tp)); cand = np.where((rk == rk[a]) & (tp != tp[a]))[0]; b = rng.choice(cand)
    diff.append(float(Q[a] @ Q[b]))
same, diff = np.array(same), np.array(diff)
top = Q.argmax(1)
s_top = np.mean([top[ii[a]] == top[ii[b]] for ii in by.values() for a in range(len(ii)) for b in range(a + 1, len(ii))])
print('同一目標玩家的兩盤：對手 posterior 重疊平均 %.4f（中位數 %.4f）；不同玩家（同等級）%.4f（%.4f）；倍數 %.1f' % (same.mean(), np.median(same), diff.mean(), np.median(diff), same.mean() / diff.mean()))
print('對手 top-1 相同的比例：同人 %.3f；每位玩家盤數中位數 %d' % (s_top, int(np.median([len(v) for v in by.values()]))))

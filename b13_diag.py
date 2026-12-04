"""診斷：第一批 8,000 盤，認人很有把握（最像玩家機率 > 0.8）時，目標等級 − 對手已知等級的分布（看配對有多集中、個人差異有多大）。"""
import numpy as np, pandas as pd, re
import kg_rank as K
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
unit = lambda V: V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
rows = [pd.read_csv('rank-packed/kg_trunk_trainpl%s_games.csv' % n) for n in ('', '2', '3', '4', '5')]
meta = pd.concat(rows, ignore_index=True).drop_duplicates('key').set_index('key')
z = np.load('logs/b10_emb_trainref.npz', allow_pickle=True); ids = list(z['ids']); E = unit(z['emb'])
keep = np.array([k in meta.index for k in ids]); ids = [k for k, f in zip(ids, keep) if f]; E = E[keep]
pl = meta.loc[ids, 'player_id'].values; players = np.array(sorted(set(pl))); pi = {p: i for i, p in enumerate(players)}
P = np.zeros((len(players), E.shape[1])); np.add.at(P, [pi[p] for p in pl], E); P = unit(P)
prank = meta.groupby('player_id')['rank'].first().reindex(players).map(L.index).values
g8 = pd.read_csv('rank-packed/kg_train_games.csv'); E8 = unit(np.nan_to_num(np.load('logs/b10_emb_train8k_o.npz', allow_pickle=True)['emb']))
S = E8 @ P.T / 0.03; S -= S.max(1, keepdims=True); Q = np.exp(S); Q /= Q.sum(1, keepdims=True)
top, pt = Q.argmax(1), Q.max(1)
sg = K.load_training_sgf(g8['key']); hd = np.array([int(re.search(r'HD\[(\d+)\]', sg[k]).group(1)) if re.search(r'HD\[(\d+)\]', sg[k]) else 0 for k in g8['key']])
y = g8['rank'].map(L.index).values; o = prank[top]
for th in (0.5, 0.8, 0.95):
    m = (pt > th) & (hd == 0)
    d = y[m] - o[m]
    print('HD0、最像機率 > %.2f：%d 盤（%.0f%%）；目標 − 對手 等級差分布 %s' % (th, m.sum(), 100 * m.mean(), {int(k): round(float(v), 3) for k, v in zip(*np.unique(d, return_counts=True)) if abs(k) <= 4 and v / len(d) > 0.005} if m.any() else {}))
    if th == 0.8:
        print('   |差| ≤ 1 的比例 %.3f、= 0 的比例 %.3f' % ((abs(d) <= 1).mean(), (d == 0).mean()))
# 同一位對手（被認出 ≥ 3 次）面對的目標等級是否集中：組內標準差 vs 整體
m = pt > 0.8
df = pd.DataFrame({'opp': top[m], 'y': y[m], 'o': o[m]})
gg = df.groupby('opp')['y'].agg(['count', 'std']); gg = gg[gg['count'] >= 3]
print('被認出 ≥ 3 次的對手 %d 位：他們面對的目標等級，組內標準差中位數 %.2f（整體目標等級標準差 %.2f；同等級對手的目標等級標準差 %.2f）' % (
    len(gg), gg['std'].median(), y.std(), df.groupby('o')['y'].std().mean()))

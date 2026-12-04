"""C19（由 c14_build 複製；B23 設定 + HL96ENS）：每盤「對手辨識 → 目標等級機率」（B10 同一套）→ 和 HLALL 串接成 trunk_head_C14b<β>_{hm,t2}.npz（規則見 EXPERIMENTS.md C14）。"""
import re
import numpy as np, pandas as pd
import kg_rank as K
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
unit = lambda V: V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
TAU = 0.03; BETAS = (); GAMMA = 1.0
rows = []
for n in ('', '2', '3', '4', '5', '6', '7'):
    d = pd.read_csv('rank-packed/kg_trunk_trainpl%s_games.csv' % n); d['set'] = int(n or 1); rows.append(d)
meta = pd.concat(rows, ignore_index=True).drop_duplicates('key').set_index('key')
z = np.load('logs/b12_emb_trainref.npz', allow_pickle=True); ids = list(z['ids']); E = unit(np.nan_to_num(z['emb']))
m = meta.loc[ids]; ref = (m['set'].values <= 7) & (np.abs(E).sum(1) > 0)
players = np.array(sorted(m['player_id'][ref].unique())); pidx = {p: i for i, p in enumerate(players)}
pi = np.array([pidx.get(p, -1) for p in m['player_id']]); Pm = np.zeros((len(players), E.shape[1])); np.add.at(Pm, pi[ref], E[ref]); Pm = unit(Pm)
prank = m[ref].groupby('player_id')['rank'].first().reindex(players).map(L.index).values
cnt = pd.read_csv('rank-packed/meta.csv', usecols=['player_id'])['player_id'].value_counts().reindex(players).fillna(1).values.astype(float); LP = GAMMA * np.log(cnt)


def rank_post(V):
    V = unit(np.nan_to_num(V)); Q = np.zeros((len(V), 10))
    for s0 in range(0, len(V), 4000):
        S = V[s0:s0 + 4000] @ Pm.T / TAU + LP; S -= S.max(1, keepdims=True); P = np.exp(S); P /= P.sum(1, keepdims=True)
        for o in range(10): Q[s0:s0 + 4000, o] = P[:, prank == o].sum(1)
    return Q


hd_of = lambda sgfs: np.array([int(re.search(r'HD\[(\d+)\]', s).group(1)) if re.search(r'HD\[(\d+)\]', s) else 0 for s in sgfs])
bucket = lambda hd, tc: np.where(hd == 0, 0, np.where(hd == 1, np.where(tc == 'B', 1, 2), np.where(tc == 'B', 3, 4)))
g8 = pd.read_csv('rank-packed/kg_train_games.csv'); E8 = np.load('logs/b12_emb_train8k_o.npz', allow_pickle=True)['emb']; Q8 = rank_post(E8)
s8 = K.load_training_sgf(g8['key']); b8 = bucket(hd_of([s8[k] for k in g8['key']]), g8['color'].values); y8 = g8['rank'].map(L.index).values
C = np.ones((5, 10, 10))
for b, t, q in zip(b8, y8, Q8): C[b, t] += q
Pt_o = C / C.sum(1, keepdims=True); Pb = C.sum(2) / C.sum((1, 2))[:, None]


def post(name, sgfs, tcols):
    zz = np.load('logs/b12_emb_%s.npz' % name, allow_pickle=True); Q = rank_post(zz['emb']); b = bucket(hd_of(sgfs), np.asarray(tcols))
    e = np.log(np.einsum('no,nto->nt', Q, Pt_o[b]) + 1e-12) - np.log(Pb[b]); e -= e.max(1, keepdims=True); P = np.exp(e); P /= P.sum(1, keepdims=True)
    return list(zz['ids']), P


hm = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv'); sh = K.load_training_sgf(hm['key'])
ih, Ph = post('hm_o', [sh[k] for k in hm['key']], hm['color'].values); assert ih == list(hm['key'])
yh = hm['rank'].map(L.index).values
print('混合 holdout 單盤：對手辨識等級機率 argmax = 目標真實等級 %.3f（±1 級 %.3f）' % ((Ph.argmax(1) == yh).mean(), (abs(Ph.argmax(1) - yh) <= 1).mean()), flush=True)
tid, ts, tc = [], [], []
for split in ('public', 'private'):
    c = pd.read_csv(f'tests/player_identification_candidates2_{split}.csv', dtype=str, keep_default_na=False)
    tid += list(c['game_id']); ts += list(c['sgf_content']); tc += list(c['color'])
    q = pd.read_csv(f'tests/player_identification_test2_{split}.csv', dtype=str, keep_default_na=False)
    for _, r in q.iterrows():
        for i in range(1, int(r['num_games']) + 1):
            tid.append('%s#%d' % (r['question_id'], i)); ts.append(r['sgf_%d' % i]); tc.append(r['color_%d' % i])
it_, Pt = post('t2_o', ts, tc); assert it_ == tid
for suf, ids_, P in (('hm', ih, Ph), ('t2', it_, Pt)):
    zz = np.load('logs/trunk_head_HL96ENS_%s.npz' % suf, allow_pickle=True); D = dict(zip(zz['ids'], zz['emb']))
    H = np.stack([D[k] for k in ids_]).astype(np.float32); H = unit(H); U = unit(P)
    for bt in BETAS:
        np.savez('logs/trunk_head_C19b%g_%s.npz' % (bt, suf), ids=np.array(ids_, dtype=object), emb=np.concatenate([H, U * np.sqrt(bt)], 1))
    print('輸出 C14 %s：%d 盤' % (suf, len(ids_)), flush=True)
for suf, ids_, P in (('hm', ih, Ph), ('t2', it_, Pt)):
    np.savez('logs/trunk_head_RANKB23_%s.npz' % suf, ids=np.array(ids_, dtype=object), emb=unit(P).astype(np.float32))
print('輸出 RANKB23（每盤 B23 等級機率，正規化）')

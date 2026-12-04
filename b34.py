"""B34：B10 家族 × 固定 λ，嚴格移動量檢查（規則見 EXPERIMENTS.md B34）。"""
import json
import numpy as np, pandas as pd
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_oppmarg import raw
from kg_predict import load
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision, rank_score
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']; z_ = lambda n: np.zeros((n, 0))
EVS = ['B10', 'B20', 'B23', 'B24', 'B26', 'B27', 'B28', 'B32']; LAMS = (0.5, 0.75, 1.0, 1.25, 1.5)
ts, tc, os_, oc, tr, _ = raw(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
m3 = Fusion(use_cnn=False).fit(kg_features(ts, tc), z_(len(tr)), tr['rank'].map(L.index).values)
hts, htc, hos, hoc, hg, _ = raw(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'], ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
hy = hg['rank'].map(L.index).values; G3 = m3.game_logp(merged_feat(hts, htc, hos, hoc), z_(len(hy)))
groups = {}
for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])): groups.setdefault((p, c), []).append(i)
qs = questions(groups); Y = np.array([hy[i[0]] for _, _, i in qs]); P = np.array([p for p, _, _ in qs])
agg = lambda G: np.stack([G[i].mean(0) for _, _, i in qs]); M3 = agg(G3); p3h = expected_score_decision(M3 * 4)
def hhead(t):
    if t == 'B28': return (hhead('B23') + hhead('B26') + hhead('B27')) / 3
    z = np.load('logs/rank_head_%s_holdout.npz' % t, allow_pickle=True); d = dict(zip(z['ids'], z['logp'])); return np.stack([d[k] for k in hg['key']])
# 測試題（正式 kg3 14k）
parts = [load('logs/kg_train8k.npz', 'rank-packed/kg_train_games.csv'), load('logs/kg_holdout.npz', 'rank-packed/kg_holdout_games.csv'), load('logs/kg_holdout_ext.npz', 'rank-packed/kg_holdout_ext_games.csv')]
X = np.concatenate([p[0] for p in parts]); g = pd.concat([p[1] for p in parts], ignore_index=True)
fm = Fusion(use_cnn=False).fit(X, np.zeros((len(g), 0)), g['rank'].map(L.index).values)
t = np.load('logs/kg_rank_test.npz', allow_pickle=True); o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
oi = {k: i for i, k in enumerate(o['ids'])}; ii = [oi[k] for k in t['ids']]
tX = kg_features(t['sums'] + o['sums'][ii], t['cnts'] + o['cnts'][ii]); tX[:, -3:] = np.log1p(t['cnts']); tg = fm.game_logp(tX, np.zeros((len(t['ids']), 0)))
qid = np.array([i.split('#')[0] for i in t['ids']]); qlist = []
for split in ('public', 'private'): qlist += list(pd.read_csv(f'tests/rank_prediction_test_{split}.csv', usecols=['question_id'])['question_id'])
qidx = [np.where(qid == q)[0] for q in qlist]; pub = np.array([q.startswith('pub_') for q in qlist])
T3 = np.stack([tg[i].mean(0) for i in qidx]); p3t = expected_score_decision(T3 * 4)
def thead(tg_):
    if tg_ == 'B28': return (thead('B23') + thead('B26') + thead('B27')) / 3
    z = np.load('logs/rank_head_%s_test.npz' % tg_, allow_pickle=True); d = dict(zip(z['ids'], z['logp'])); return np.stack([d[k] for k in t['ids']])
up = np.unique(P); rb = np.random.default_rng(0); pix = {p: np.where(P == p)[0] for p in up}
BS = [np.concatenate([pix[p] for p in rb.choice(up, len(up))]) for _ in range(1000)]
MB = agg(hhead('B10')); sB = rank_score(expected_score_decision((M3 + MB) * 4), Y)
rows = []
for ev in EVS:
    MH = agg(hhead(ev)); TH = thead(ev); TQ = np.stack([TH[i].mean(0) for i in qidx])
    for lam in LAMS:
        ph = expected_score_decision((M3 + lam * MH) * 4); s = rank_score(ph, Y); d = s - sB
        lo, hi = np.percentile([d[b].mean() for b in BS], [2.5, 97.5])
        sig = [L[k] for k in range(10) if np.percentile([d[b][Y[b] == k].mean() for b in BS if (Y[b] == k).any()], 97.5) < 0]
        pt = expected_score_decision((T3 + lam * TQ) * 4)
        mh, mp, mq = (ph - p3h).mean(), (pt - p3t)[pub].mean(), (pt - p3t)[~pub].mean()
        mv = abs(mp - mh) <= 0.1 and abs(mq - mh) <= 0.1
        ok = mv and d.mean() >= 0.01 and lo > 0 and not sig
        rows.append(dict(ev=ev, lam=lam, score=float(s.mean()), gain=float(d.mean()), lo=float(lo), hi=float(hi), sig=','.join(sig), move_h=float(mh), move_pub=float(mp), move_priv=float(mq), move_ok=mv, ok=ok))
df = pd.DataFrame(rows); pd.set_option('display.width', 200)
print(df.round(4).to_string(index=False))
print('合格組合 %d 個' % df['ok'].sum())
if df['ok'].any():
    b = df[df['ok']].sort_values('score').iloc[-1]; print('→ 取 %s λ %g：holdout %.4f（比 kgB10 %+.4f，%+.4f～%+.4f）' % (b['ev'], b['lam'], b['score'], b['gain'], b['lo'], b['hi']))
df.to_csv('logs/b34.csv', index=False)

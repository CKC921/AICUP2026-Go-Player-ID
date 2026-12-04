"""B12：kg3 + λ·B12o + μ·B12t，λ、μ 一起依玩家兩半交叉驗證；基準 kg3 + 1.0·B10（規則見 EXPERIMENTS.md B12）。"""
import json
import numpy as np
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_oppmarg import raw
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision, rank_score
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
import sys
LAM = (0.5, 1.0, 1.5, 2.0, 3.0); MU = (0.0,)
TAG = sys.argv[1]
z_ = lambda n: np.zeros((n, 0))
ts, tc, os_, oc, tr, _ = raw(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
m3 = Fusion(use_cnn=False).fit(kg_features(ts, tc), z_(len(tr)), tr['rank'].map(L.index).values)
hts, htc, hos, hoc, hg, _ = raw(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                                ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
hy = hg['rank'].map(L.index).values; G3 = m3.game_logp(merged_feat(hts, htc, hos, hoc), z_(len(hy)))
G3t = m3.game_logp(kg_features(hts, htc), z_(len(hy)))      # B30：只用目標方
def head(t):
    z = np.load('logs/rank_head_%s_holdout.npz' % t, allow_pickle=True); H = dict(zip(z['ids'], z['logp'])); return np.stack([H[k] for k in hg['key']])
GB = head('B10'); GO = ((head('B23') + head('B26') + head('B27')) / 3 if TAG == 'B28' else head('B23' if TAG == 'B30' else TAG)) if TAG not in ('B17', 'B18') else (GB if TAG == 'B17' else (head('B10') + head('B12o') + head('B14')) / 3); GT = GB * 0
groups = {}
for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])): groups.setdefault((p, c), []).append(i)
qs = questions(groups); ns = np.array([n for _, n, _ in qs]); Y = np.array([hy[i[0]] for _, _, i in qs]); P = np.array([p for p, _, _ in qs])
agg = lambda G: np.stack([G[i].mean(0) for _, _, i in qs])
M3, MB, MO, MT = agg(G3), agg(GB), agg(GO), agg(GT)
M3t = agg(G3t) if TAG == 'B30' else M3
s3 = rank_score(expected_score_decision(M3 * 4), Y); sB = rank_score(expected_score_decision((M3 + MB) * 4), Y)
per = {(l, m): rank_score(expected_score_decision((M3t + l * MO + m * MT) * 4), Y) for l in LAM for m in MU}
up = np.unique(P); cvs = np.zeros(len(Y)); picks = []
for r in range(5):
    half = set(np.random.default_rng(1300 + r).choice(up, len(up) // 2, replace=False)); a = np.array([p in half for p in P])
    for A in (a, ~a):
        k = max(per, key=lambda k: per[k][A].mean()); picks.append(k); cvs[~A] += per[k][~A] / 5
rb = np.random.default_rng(0); pidx = {p: np.where(P == p)[0] for p in up}
B = [np.concatenate([pidx[p] for p in rb.choice(up, len(up))]) for _ in range(1000)]
d = cvs - sB; lo, hi = np.percentile([d[b].mean() for b in B], [2.5, 97.5])
sig = [L[k] for k in range(10) if np.percentile([d[b][Y[b] == k].mean() for b in B if (Y[b] == k).any()], 97.5) < 0]
ok = d.mean() >= 0.03 and not sig; okB = d.mean() >= 0.01 and lo > 0 and not sig
out = {'kg3': float(s3.mean()), 'kg3_B10': float(sB.mean()), 'cv': float(cvs.mean()), 'gain_vs_B10': float(d.mean()), 'gain_vs_kg3': float((cvs - s3).mean()),
       'ci': [float(lo), float(hi)], 'picks': [list(k) for k in picks], 'by_level': [float(d[Y == k].mean()) for k in range(10)], 'sig_bad': sig, 'pass': bool(ok), 'passB': bool(okB),
       'per': {'%g,%g' % k: float(v.mean()) for k, v in per.items()}}
print(TAG + '：kg3 %.4f；kg3+B10 %.4f；交叉驗證 %.4f（比 B10 %+.4f，%+.4f～%+.4f；比 kg3 %+.4f）挑到 %s' % (s3.mean(), sB.mean(), cvs.mean(), d.mean(), lo, hi, (cvs - s3).mean(), picks))
print('  各等級（比 B10）%s｜顯著退步 %s → %s' % (' '.join('%s %+.3f' % (L[k], x) for k, x in enumerate(out['by_level'])), '、'.join(sig) or '無', '建議上傳' if ok else ('需要 Public 驗證' if okB else '沒通過')))
print('  全體最佳 %s %.4f' % max(((k, v.mean()) for k, v in per.items()), key=lambda x: x[1]))
json.dump(out, open('logs/%s_cv.json' % TAG, 'w'), indent=1, ensure_ascii=False)

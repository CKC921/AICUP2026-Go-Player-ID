"""診斷：kg3+B10 在 holdout 題目上的混淆（真實 vs 預測）與各盤數準確率、偏差。"""
import numpy as np, pandas as pd
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_oppmarg import raw
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision, rank_score
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']; z_ = lambda n: np.zeros((n, 0))
ts, tc, os_, oc, tr, _ = raw(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
m3 = Fusion(use_cnn=False).fit(kg_features(ts, tc), z_(len(tr)), tr['rank'].map(L.index).values)
hts, htc, hos, hoc, hg, _ = raw(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'], ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
hy = hg['rank'].map(L.index).values; G3 = m3.game_logp(merged_feat(hts, htc, hos, hoc), z_(len(hy)))
zb = np.load('logs/rank_head_B10_holdout.npz', allow_pickle=True); HB = dict(zip(zb['ids'], zb['logp'])); GB = np.stack([HB[k] for k in hg['key']])
groups = {}
for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])): groups.setdefault((p, c), []).append(i)
qs = questions(groups); Y = np.array([hy[i[0]] for _, _, i in qs]); ns = np.array([n for _, n, _ in qs])
M = np.stack([(G3[i] + GB[i]).mean(0) for _, _, i in qs]); pr = expected_score_decision(M * 4)
cm = np.zeros((10, 10), int)
for a, b in zip(Y, pr): cm[a, b] += 1
print('混淆（列 = 真實，欄 = 預測）'); print(pd.DataFrame(cm, index=L, columns=L).to_string())
print('各盤數分數', {n: round(float(rank_score(pr[ns == n], Y[ns == n]).mean()), 3) for n in (5, 10, 15, 20)})
print('平均偏差（預測 − 真實）', round(float((pr - Y).mean()), 3), '｜完全對 %.3f、差 1 %.3f、差 ≥2 %.3f' % ((pr == Y).mean(), (abs(pr - Y) == 1).mean(), (abs(pr - Y) >= 2).mean()))

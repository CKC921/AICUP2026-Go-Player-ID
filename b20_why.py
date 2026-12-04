"""診斷：B20（λ 2）相對 kg3 的決策移動，依 kg3 預測等級分組，holdout vs 測試題（查移動量不一致的原因）。"""
import numpy as np, pandas as pd
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_oppmarg import raw
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']; z_ = lambda n: np.zeros((n, 0))
ts, tc, os_, oc, tr, _ = raw(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
m3 = Fusion(use_cnn=False).fit(kg_features(ts, tc), z_(len(tr)), tr['rank'].map(L.index).values)
hts, htc, hos, hoc, hg, _ = raw(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'], ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
G3 = m3.game_logp(merged_feat(hts, htc, hos, hoc), z_(len(hg)))
def H(t, keys):
    z = np.load('logs/rank_head_%s.npz' % t, allow_pickle=True); d = dict(zip(z['ids'], z['logp'])); return np.stack([d[k] for k in keys])
GB10, GB20 = H('B10_holdout', hg['key']), H('B20_holdout', hg['key'])
groups = {}
for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])): groups.setdefault((p, c), []).append(i)
qs = questions(groups); Y = np.array([hg['rank'].map(L.index).values[i[0]] for _, _, i in qs])
agg = lambda G: np.stack([G[i].mean(0) for _, _, i in qs])
M3, M10, M20 = agg(G3), agg(GB10), agg(GB20)
p3 = expected_score_decision(M3 * 4); p10 = expected_score_decision((M3 + M10) * 4); p20 = expected_score_decision((M3 + 2 * M20) * 4)
k3 = pd.read_csv('best_backup/submission_rank_kg3.csv'); b10 = pd.read_csv('submission_rank_kgB10.csv'); b20 = pd.read_csv('submission_rank_kgB20.csv')
t3, t10, t20 = (x['pred_rank'].map(L.index).values for x in (k3, b10, b20)); pub = k3.question_id.str.startswith('pub_').values
print('依 kg3 預測等級分組：題數 / (B20 − kg3) 平均移動 / (B10 − kg3)')
print('%-4s | %-26s | %-26s | %-26s' % ('', 'holdout', 'public', 'private'))
for k in range(10):
    cells = []
    for a3, a10, a20, w in ((p3, p10, p20, np.ones(len(p3), bool)), (t3, t10, t20, pub), (t3, t10, t20, ~pub)):
        s = w & (a3 == k); cells.append('%3d  %+.2f / %+.2f' % (s.sum(), (a20[s] - a3[s]).mean() if s.any() else 0, (a10[s] - a3[s]).mean() if s.any() else 0))
    print('%-4s | %-26s | %-26s | %-26s' % (L[k], *cells))
print('holdout：kg3 預測平均 %.2f（真實 %.2f）；測試 public %.2f、private %.2f' % (p3.mean(), Y.mean(), t3[pub].mean(), t3[~pub].mean()))

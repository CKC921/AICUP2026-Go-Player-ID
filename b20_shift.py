"""B10 上傳前檢查：預測等級平均相對 kg3 的移動量，holdout vs 測試題 public / private（EXPERIMENTS.md B10 事先寫定：相差 ≤ 0.1 級）。"""
import numpy as np, pandas as pd, json
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_oppmarg import raw
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']; lam = 2.0
z_ = lambda n: np.zeros((n, 0))
ts, tc, os_, oc, tr, _ = raw(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
m3 = Fusion(use_cnn=False).fit(kg_features(ts, tc), z_(len(tr)), tr['rank'].map(L.index).values)
hts, htc, hos, hoc, hg, _ = raw(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                                ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
G3 = m3.game_logp(merged_feat(hts, htc, hos, hoc), z_(len(hg)))
z = np.load('logs/rank_head_B20_holdout.npz', allow_pickle=True); H = dict(zip(z['ids'], z['logp'])); GH = np.stack([H[k] for k in hg['key']])
groups = {}
for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])): groups.setdefault((p, c), []).append(i)
qs = questions(groups)
M3 = np.stack([G3[i].mean(0) for _, _, i in qs]); MH = np.stack([GH[i].mean(0) for _, _, i in qs])
dh = (expected_score_decision((M3 + lam * MH) * 4) - expected_score_decision(M3 * 4)).mean()
k3 = pd.read_csv('best_backup/submission_rank_kg3.csv'); b = pd.read_csv('submission_rank_kgB20.csv')
d = b['pred_rank'].map(L.index) - k3['pred_rank'].map(L.index)
dp, dq = d[k3.question_id.str.startswith('pub_')].mean(), d[k3.question_id.str.startswith('priv_')].mean()
ok = abs(dp - dh) <= 0.1 and abs(dq - dh) <= 0.1
print('預測等級平均移動（B10 − kg3）：holdout %+.3f 級；public %+.3f；private %+.3f → %s' % (dh, dp, dq, '一致（≤ 0.1）' if ok else '不一致'))
json.dump({'holdout': float(dh), 'public': float(dp), 'private': float(dq), 'ok': bool(ok)}, open('logs/b20_shift.json', 'w'))

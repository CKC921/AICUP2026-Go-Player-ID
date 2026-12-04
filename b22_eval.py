"""B22：B20 證據 + 測試題對手偏弱校正（規則見 EXPERIMENTS.md B22）。"""
import json
import numpy as np, pandas as pd
from kg_fusion import Fusion, kg_features
from kg_predict import load
from kg_oppmarg import raw
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']; lam = 2.0; z_ = lambda n: np.zeros((n, 0)); R = np.arange(10)
post = lambda M: (lambda p: p / p.sum(1, keepdims=True))(np.exp(M - M.max(1, keepdims=True)))
def shift(e, D):      # e(t) → e(t + D)（沿等級軸線性內插）
    x = np.clip(R + D, 0, 9); lo = np.floor(x).astype(int); hi = np.minimum(lo + 1, 9); w = x - lo
    return e[:, lo] * (1 - w) + e[:, hi] * w
# holdout：δ_h（用 8k 校正的 kg3，同交叉驗證）
ts, tc, os_, oc, tr, _ = raw(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
m3 = Fusion(use_cnn=False).fit(kg_features(ts, tc), z_(len(tr)), tr['rank'].map(L.index).values)
hts, htc, hos, hoc, hg, _ = raw(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'], ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
G3 = m3.game_logp(merged_feat(hts, htc, hos, hoc), z_(len(hg)))
zh = np.load('logs/rank_head_B20_holdout.npz', allow_pickle=True); H = dict(zip(zh['ids'], zh['logp'])); GH = np.stack([H[k] for k in hg['key']])
d_h = float(((post(GH) - post(G3)) * R).sum(1).mean())
# 測試題：正式 kg3（14k）
parts = [load('logs/kg_train8k.npz', 'rank-packed/kg_train_games.csv'), load('logs/kg_holdout.npz', 'rank-packed/kg_holdout_games.csv'), load('logs/kg_holdout_ext.npz', 'rank-packed/kg_holdout_ext_games.csv')]
X = np.concatenate([p[0] for p in parts]); g = pd.concat([p[1] for p in parts], ignore_index=True)
fm = Fusion(use_cnn=False).fit(X, np.zeros((len(g), 0)), g['rank'].map(L.index).values)
t = np.load('logs/kg_rank_test.npz', allow_pickle=True); o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
oi = {k: i for i, k in enumerate(o['ids'])}; ii = [oi[k] for k in t['ids']]
tX = kg_features(t['sums'] + o['sums'][ii], t['cnts'] + o['cnts'][ii]); tX[:, -3:] = np.log1p(t['cnts'])
tg = fm.game_logp(tX, np.zeros((len(t['ids']), 0)))
zt = np.load('logs/rank_head_B20_test.npz', allow_pickle=True); T = dict(zip(zt['ids'], zt['logp'])); th = np.stack([T[k] for k in t['ids']])
qid = np.array([i.split('#')[0] for i in t['ids']]); spl = np.array([q.split('_')[0] for q in qid])
th2 = th.copy(); out = {'delta_h': d_h}
for s in ('pub', 'priv'):
    w = spl == s; d_s = float(((post(th[w]) - post(tg[w])) * R).sum(1).mean()); D = d_h - d_s
    th2[w] = shift(th[w], -D)      # 平移後 δ 接近 δ_h（e(t) → e(t − D)：證據往高移 D 級）
    d_s2 = float(((post(th2[w]) - post(tg[w])) * R).sum(1).mean())
    out[s] = {'delta': d_s, 'shift': D, 'delta_after': d_s2}
    print('%s：δ_h %+.3f、δ_s %+.3f → 平移 %+.3f 級；平移後 δ_s %+.3f' % (s, d_h, d_s, D, d_s2), flush=True)
rows = []
for split in ('public', 'private'):
    for q in pd.read_csv(f'tests/rank_prediction_test_{split}.csv', usecols=['question_id'])['question_id']:
        mm = tg[qid == q].mean(0, keepdims=True); mh = th2[qid == q].mean(0, keepdims=True)
        rows.append([q, L[expected_score_decision((mm + lam * mh) * 4)[0]]])
sub = pd.DataFrame(rows, columns=['question_id', 'pred_rank']); sub.to_csv('submission_rank_kgB22.csv', index=False)
k3 = pd.read_csv('best_backup/submission_rank_kg3.csv'); b10 = pd.read_csv('submission_rank_kgB10.csv')
d3 = sub['pred_rank'].map(L.index) - k3['pred_rank'].map(L.index); db = sub['pred_rank'].map(L.index) - b10['pred_rank'].map(L.index)
pub = k3.question_id.str.startswith('pub_')
out['move_pub'], out['move_priv'] = float(d3[pub].mean()), float(d3[~pub].mean())
print('預測等級平均移動（B22 − kg3）：public %+.3f、private %+.3f（holdout B20 +0.078）；和 kgB10 不同 %d / 800（往高 %d、往低 %d）' % (
    d3[pub].mean(), d3[~pub].mean(), (db != 0).sum(), (db > 0).sum(), (db < 0).sum()), flush=True)
json.dump(out, open('logs/b22_eval.json', 'w'), indent=1)

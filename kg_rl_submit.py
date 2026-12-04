"""競賽二：正式 kg3（14,000 盤校正、合併證據、es_t4）+ λ·等級 head 的測試題 log 機率。不上傳。
  python kg_rl_submit.py RL 0.2   → submission_rank_kgRL.csv
"""
import subprocess
import sys

import numpy as np
import pandas as pd

from kg_fusion import Fusion, kg_features
from kg_predict import load
from rank_v2 import expected_score_decision

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def main(tag, lam):
    lam = float(lam)
    parts = [load('logs/kg_train8k.npz', 'rank-packed/kg_train_games.csv'), load('logs/kg_holdout.npz', 'rank-packed/kg_holdout_games.csv'),
             load('logs/kg_holdout_ext.npz', 'rank-packed/kg_holdout_ext_games.csv')]
    X = np.concatenate([p[0] for p in parts]); g = pd.concat([p[1] for p in parts], ignore_index=True)
    y = g['rank'].map(L.index).values
    fm = Fusion(use_cnn=False).fit(X, np.zeros((len(y), 0)), y)
    t = np.load('logs/kg_rank_test.npz', allow_pickle=True); o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
    oi = {k: i for i, k in enumerate(o['ids'])}; ii = [oi[k] for k in t['ids']]
    tX = kg_features(t['sums'] + o['sums'][ii], t['cnts'] + o['cnts'][ii]); tX[:, -3:] = np.log1p(t['cnts'])
    tg = fm.game_logp(tX, np.zeros((len(t['ids']), 0)))
    h = np.load('logs/rank_head_%s_test.npz' % tag, allow_pickle=True); H = dict(zip(h['ids'], h['logp']))
    th = np.stack([H[k] for k in t['ids']]); assert np.isfinite(th).all(), '測試題 head 有缺值'
    qid = np.array([i.split('#')[0] for i in t['ids']]); rows, rows3 = [], []
    for split in ('public', 'private'):
        for q in pd.read_csv(f'tests/rank_prediction_test_{split}.csv', usecols=['question_id'])['question_id']:
            m = tg[qid == q].mean(0, keepdims=True); mh = th[qid == q].mean(0, keepdims=True)
            rows.append([q, L[expected_score_decision((m + lam * mh) * 4)[0]]]); rows3.append([q, L[expected_score_decision(m * 4)[0]]])
    out = 'submission_rank_kg%s.csv' % tag
    sub = pd.DataFrame(rows, columns=['question_id', 'pred_rank']); sub.to_csv(out, index=False)
    k3 = pd.read_csv('best_backup/submission_rank_kg3.csv'); re3 = pd.DataFrame(rows3, columns=['question_id', 'pred_rank'])
    print('重算 kg3 和正式 kg3 一致：%.4f' % (re3['pred_rank'] == k3['pred_rank']).mean(), flush=True)
    d = sub['pred_rank'].map(L.index) - k3['pred_rank'].map(L.index)
    print('%s 和 kg3 不同 %d / 800（往高 %d、往低 %d）；預測分布 %s' % (out, (d != 0).sum(), (d > 0).sum(), (d < 0).sum(),
          sub['pred_rank'].value_counts().reindex(L).fillna(0).astype(int).to_dict()), flush=True)
    print(subprocess.run([sys.executable, 'validate_submission.py', 'rank', out], capture_output=True, text=True).stdout, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:3])

"""競賽二：kg3 + 平衡解碼 → submission_rank_kg3_bal.csv（不上傳；Kai 用一次上傳驗證「測試題各等級題數相同」的假設）。
kg3 = 第一批 8,000 + holdout 6,000 盤只用目標落子訓練校正模型；測試用合併證據、手數只用目標；題目層級 log 機率平均。
平衡解碼：public、private 各自一池（Q10：全自動、兩池不混用），調各等級偏移量讓預測各等級題數相等，再取期望分數最高的等級。
  python kg3_bal.py
"""
import subprocess
import sys

import numpy as np
import pandas as pd

from kg_fusion import Fusion, kg_features
from kg_mismatch import balanced
from kg_predict import LEVELS, load
from rank_v2 import expected_score_decision


def main():
    parts = [load('logs/kg_train8k.npz', 'rank-packed/kg_train_games.csv'), load('logs/kg_holdout.npz', 'rank-packed/kg_holdout_games.csv'),
             load('logs/kg_holdout_ext.npz', 'rank-packed/kg_holdout_ext_games.csv')]
    X = np.concatenate([p[0] for p in parts]); y = pd.concat([p[1] for p in parts])['rank'].map(LEVELS.index).values
    fm = Fusion(use_cnn=False).fit(X, np.zeros((len(y), 0)), y)
    t = np.load('logs/kg_rank_test.npz', allow_pickle=True); o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
    oi = {k: i for i, k in enumerate(o['ids'])}; ii = [oi[k] for k in t['ids']]
    tX = kg_features(t['sums'] + o['sums'][ii], t['cnts'] + o['cnts'][ii]); tX[:, -3:] = np.log1p(t['cnts'])
    tg = fm.game_logp(tX, np.zeros((len(tX), 0)))
    qid = np.array([i.split('#')[0] for i in t['ids']])
    k3 = pd.read_csv('submission_rank_kg3.csv').set_index('question_id')['pred_rank']
    rows = []
    for split in ('public', 'private'):
        qq = list(pd.read_csv(f'tests/rank_prediction_test_{split}.csv', usecols=['question_id'])['question_id'])
        M = np.stack([tg[qid == q].mean(0) for q in qq])
        base = expected_score_decision(M * 4)
        assert all(LEVELS[b] == k3[q] for b, q in zip(base, qq)), 'kg3 重算和提交檔不一致'
        pb, b = balanced(M)
        print('%-8s 改 %d / %d 題（往高 %d、往低 %d）；偏移量 %s；平衡後分布 %s' % (
            split, (pb != base).sum(), len(qq), (pb > base).sum(), (pb < base).sum(), ' '.join('%+.2f' % x for x in b),
            np.bincount(pb, minlength=10).tolist()), flush=True)
        rows += [[q, LEVELS[p]] for q, p in zip(qq, pb)]
    sub = pd.DataFrame(rows, columns=['question_id', 'pred_rank'])
    sub.to_csv('submission_rank_kg3_bal.csv', index=False)
    v = subprocess.run([sys.executable, 'validate_submission.py', 'rank', 'submission_rank_kg3_bal.csv'], capture_output=True, text=True).stdout
    print(v, flush=True)
    open('logs/submission_rank_kg3_bal_validate.txt', 'w').write(v)


if __name__ == '__main__':
    main()

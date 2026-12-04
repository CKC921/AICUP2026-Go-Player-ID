"""競賽二：只用 KataGo 的正式提交檔（校正模型用所有可用的 KataGo 資料訓練）。

訓練資料：訓練玩家 8,000 盤（logs/kg_train8k.npz）+ holdout 4,000 盤 + holdout 補的 2,000 盤，只用目標玩家落子。
題目層級 bias：預設不加（holdout 交叉驗證：不加 0.587 > 加 0.572）；use_bias=yes 時以兩折折外機率學。
  python kg_predict.py [輸出檔]
"""
import sys

import numpy as np
import pandas as pd

from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from rank_calib import fit_question_bias
from rank_v2 import expected_score_decision

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def load(npz, games_csv):
    d = np.load(npz, allow_pickle=True)
    g = pd.read_csv(games_csv).set_index('key')
    keys = [k for k in d['ids'] if k in g.index]
    idx = {k: i for i, k in enumerate(d['ids'])}
    ii = [idx[k] for k in keys]
    return kg_features(d['sums'][ii], d['cnts'][ii]), g.loc[keys].reset_index()


def main(out='submission_rank_kg2.csv', rule='es_t4', use_bias='no', merged='no'):
    parts = [load('logs/kg_train8k.npz', 'rank-packed/kg_train_games.csv'),
             load('logs/kg_holdout.npz', 'rank-packed/kg_holdout_games.csv'),
             load('logs/kg_holdout_ext.npz', 'rank-packed/kg_holdout_ext_games.csv')]
    X = np.concatenate([p[0] for p in parts])
    g = pd.concat([p[1] for p in parts], ignore_index=True)
    y = g['rank'].map({r: i for i, r in enumerate(LEVELS)}).values
    z = np.zeros((len(y), 0))
    fm = Fusion(use_cnn=False).fit(X, z, y)
    # bias 用「折外」機率學：玩家分兩折，每盤的機率由沒看過這位玩家的模型算（避免在訓練資料上過度自信）
    players = g['player_id'].values
    up = np.unique(players)
    half = set(np.random.default_rng(0).choice(up, len(up) // 2, replace=False))
    fold = np.array([p in half for p in players])
    glp = np.zeros((len(y), 10))
    for f in (True, False):
        m_ = Fusion(use_cnn=False).fit(X[fold == f], z[fold == f], y[fold == f])
        glp[fold != f] = m_.game_logp(X[fold != f], z[fold != f])
    groups = {}
    for i, (p, c) in enumerate(zip(g['player_id'], g['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    M = np.stack([glp[i].mean(0) for _, _, i in qs])
    Y = np.array([y[i[0]] for _, _, i in qs])
    # 11/16 驗證：KataGo 校正模型資料夠多時，加 bias 反而變差（不加 0.587、±1.5 搜尋 0.572）→ 預設不加
    bias = fit_question_bias(M, Y, rule) if use_bias == 'yes' else np.zeros(10)
    print('校正模型訓練 %d 盤（%d 組）；bias 用 %d 題學：%s' % (
        len(y), len(groups), len(qs), ' '.join('%+.2f' % b for b in bias)))
    t = np.load('logs/kg_rank_test.npz', allow_pickle=True)
    ts, tc = t['sums'], t['cnts']
    if merged == 'yes':
        # 合併證據：對手落子的 log 機率加進同一份加總（holdout 驗證：0.539 → 0.617）
        o = np.load(__import__('os').environ.get('KG_OPP', 'logs/kg_rank_test_opp.npz'), allow_pickle=True)
        oi = {k: i for i, k in enumerate(o['ids'])}
        assert all(k in oi for k in t['ids']), '對手落子缺盤'
        ii = [oi[k] for k in t['ids']]
        tX = kg_features(ts + o['sums'][ii], tc + o['cnts'][ii])
        # 手數特徵（最後 3 維 log1p(cnts)）只用目標玩家：校正模型是在只有目標落子的資料上訓練的，
        # 手數翻倍會跑出它沒看過的範圍（holdout 驗證：手數也合併 0.554、手數只用目標 0.693、只用目標 0.591）
        tX[:, -3:] = np.log1p(tc)
        print('測試題使用合併證據（目標 + 對手落子；手數特徵只用目標）')
    else:
        tX = kg_features(ts, tc)
    tg = fm.game_logp(tX, np.zeros((len(t['ids']), 0)))
    qid = np.array([i.split('#')[0] for i in t['ids']])
    rows = []
    for split in ('public', 'private'):
        for q in pd.read_csv(f'tests/rank_prediction_test_{split}.csv', usecols=['question_id'])['question_id']:
            m = tg[qid == q].mean(0, keepdims=True) + bias
            rows.append([q, LEVELS[expected_score_decision(m * float(rule[4:]))[0]]])
    sub = pd.DataFrame(rows, columns=['question_id', 'pred_rank'])
    sub.to_csv(out, index=False)
    print('寫出 %s（%d 列）預測分布 %s' % (out, len(sub), sub['pred_rank'].value_counts().reindex(LEVELS).fillna(0).astype(int).to_dict()))


if __name__ == '__main__':
    # 例：python kg_predict.py submission_rank_kg3.csv es_t4 no yes
    main(*sys.argv[1:])

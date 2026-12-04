"""用第一 + 第二批訓練玩家（各每人 6 盤）重新學 LDA-32（先減黑白平均），輸出格式同 trunk_head（ids、emb）。
  python trunk_lda2.py   → logs/trunk_head_L2x_hm.npz、logs/trunk_head_L2x_t2.npz
評估：python trunk_eval.py L2x=logs/trunk_head_L2x_hm.npz
"""
import numpy as np
import pandas as pd

from trunk_id_check import Transform
from trunk_mixed_check import color_center, load_feats
from trunk_submit2 import test2_colors


def main():
    X, c, y = [], [], []
    for npz, csv in (('logs/kg_trunk_trainpl.npz', 'rank-packed/kg_trunk_trainpl_games.csv'),
                     ('logs/kg_trunk_trainpl2.npz', 'rank-packed/kg_trunk_trainpl2_games.csv')):
        T = load_feats(npz)
        g = pd.read_csv(csv); g = g[g['key'].isin(T)]
        X.append(np.stack([T[k] for k in g['key']])); c.append(g['color'].values); y.append(g['player_id'].values)
    X, c, y = np.concatenate(X), np.concatenate(c), np.concatenate(y)
    Xc, means = color_center(X, c)
    tf = Transform('lda', 32).fit(Xc, y)
    print('LDA-32：%d 盤、%d 人' % (len(y), len(set(y))), flush=True)
    hm = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv')
    t2c = test2_colors()
    for suf, npz, colmap in (('hm', 'logs/kg_trunk_holdout_mixed.npz', dict(zip(hm['key'], hm['color']))),
                             ('t2', 'logs/kg_trunk_test2pools.npz', t2c)):
        z = np.load(npz, allow_pickle=True)
        Hc, _ = color_center(z['feat'][:, :384].astype(np.float32), np.array([colmap[i] for i in z['ids']]), means)
        np.savez('logs/trunk_head_L2x_%s.npz' % suf, ids=z['ids'], emb=tf(Hc).astype(np.float32))
        print('輸出 logs/trunk_head_L2x_%s.npz（%d 盤）' % (suf, len(Hc)), flush=True)


if __name__ == '__main__':
    main()

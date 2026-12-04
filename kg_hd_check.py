"""競賽二：校正模型拿掉 HD≥2 的棋局（測試題沒有 HD≥2）重新訓練，和 kg3 比較（CPU）。
評估（holdout 分盤數，kg3 做法：目標訓練、合併測試、手數只用目標、es_t4）：
  A. 原本的 holdout 題目；B. holdout 先拿掉 HD≥2 的棋再組題（和測試題一致）
  python kg_hd_check.py
"""
import numpy as np
import pandas as pd

from kg_check_n import load
from kg_fusion import Fusion
from kg_fusion_n import questions
from rank_v2 import expected_score_decision, rank_score


def main():
    hd = dict(zip(*pd.read_csv('rank-packed/meta.csv', usecols=['key', 'hd']).values.T))
    Xt, _, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    keep = np.array([hd[k] < 2 for k in g['key']])
    print('校正資料 %d 盤，其中 HD≥2 %d 盤（%.1f%%）' % (len(y), (~keep).sum(), 100 * (~keep).mean()), flush=True)
    z_ = lambda n: np.zeros((n, 0))
    models = {'kg3（全部）': Fusion(use_cnn=False).fit(Xt, z_(len(y)), y),
              '拿掉 HD≥2': Fusion(use_cnn=False).fit(Xt[keep], z_(keep.sum()), y[keep])}
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    hh = np.array([hd[k] >= 2 for k in hg['key']])
    print('holdout %d 盤，其中 HD≥2 %d 盤' % (len(hy), hh.sum()), flush=True)
    for name, mask in (('A. 原本的 holdout 題目', np.ones(len(hy), bool)), ('B. holdout 拿掉 HD≥2 再組題', ~hh)):
        idx = np.where(mask)[0]
        groups = {}
        for i in idx:
            groups.setdefault((hg['player_id'][i], hg['color'][i]), []).append(i)
        qs = [q for q in questions(groups) if len(q[2])]
        ns = np.array([n for _, n, _ in qs]); Y = np.array([hy[i[0]] for _, _, i in qs])
        print('\n%s（%d 題）' % (name, len(qs)), flush=True)
        sc = {}
        for mn, m in models.items():
            glp = m.game_logp(hXm, z_(len(hy)))
            M = np.stack([glp[i].mean(0) for _, _, i in qs])
            sc[mn] = rank_score(expected_score_decision(M * 4), Y)
            print('  %-12s 5/10/15/20 盤 %s | 整體 %.4f' % (mn, ' '.join('%.4f' % sc[mn][ns == n].mean() for n in (5, 10, 15, 20)), sc[mn].mean()), flush=True)
        d = sc['拿掉 HD≥2'] - sc['kg3（全部）']
        print('  差距 %s | 整體 %+.4f' % (' '.join('%+.4f' % d[ns == n].mean() for n in (5, 10, 15, 20)), d.mean()), flush=True)


if __name__ == '__main__':
    main()

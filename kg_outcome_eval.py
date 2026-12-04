"""競賽二：勝負資訊（kg_outcome.py 的最後局面勝率）能不能幫棋力預測？（CPU，規則事先定好）

檢查：最後局面勝率接近 0 / 1（< 0.1 或 > 0.9）的比例；勝率、「勝負 × 對手強度」和真實等級的關係。
每盤勝負特徵 F = [目標勝率 w、領先目數（截 ±30）/ 10、w × 對手期望等級、(1 − w) × 對手期望等級]
  （對手期望等級 = kg3 校正模型套在對手落子上）
A. 加進 kg3 的校正模型：Fusion([Human SL 特徵, F])，第一批 8,000 盤訓練；holdout 用合併證據 + F，只評一次
B. late fusion：只用 F（+ 對手期望等級）的分類器，題目層級 kg3 + λ·B，λ 按玩家兩半交叉驗證
採用條件：整體 ≥ +0.01，5/10/15/20 盤與 10 個真實等級都沒有退步超過 0.01；A、B 都過取分數高的；都沒過就停
  python kg_outcome_eval.py   → logs/kg_outcome_eval.json
"""
import json

import numpy as np
import pandas as pd

from kg_check_n import load
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from rank_v2 import expected_score_decision, rank_score

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
z_ = lambda n: np.zeros((n, 0))
LAMBDAS = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)


def opp_er(m3, paths, keys):
    O = {}
    for p in paths:
        d = np.load(p, allow_pickle=True); O.update({k: (s, c) for k, s, c in zip(d['ids'], d['sums'], d['cnts'])})
    X = kg_features(np.stack([O[k][0] for k in keys]), np.stack([O[k][1] for k in keys]))
    return (np.exp(m3.game_logp(X, z_(len(X)))) * np.arange(10)).sum(1)


def feats(w, ld, oe):
    w = np.nan_to_num(w, nan=0.5); ld = np.clip(np.nan_to_num(ld), -30, 30) / 10
    return np.stack([w, ld, w * oe, (1 - w) * oe], 1).astype(np.float32)


def main():
    out = {}
    z = np.load('logs/kg_outcome.npz', allow_pickle=True)
    W, LD = dict(zip(z['ids'], z['win_t'])), dict(zip(z['ids'], z['lead_t']))
    allw = z['win_t'][np.isfinite(z['win_t'])]
    clear = float(((allw < 0.1) | (allw > 0.9)).mean())
    print('最後局面目標勝率：%d 盤；接近 0 或 1（< 0.1 或 > 0.9）的比例 %.3f；分位數 10/25/50/75/90%% = %s' % (
        len(allw), clear, ' '.join('%.2f' % x for x in np.percentile(allw, [10, 25, 50, 75, 90]))), flush=True)
    out['clear_fraction'] = clear
    Xt, _, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    m3 = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y)
    oe_tr = opp_er(m3, ['logs/kg_train8k_opp.npz'], g['key'])
    Ftr = feats(np.array([W.get(k, np.nan) for k in g['key']]), np.array([LD.get(k, np.nan) for k in g['key']]), oe_tr)
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    oe_h = opp_er(m3, ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'], hg['key'])
    Fh = feats(np.array([W.get(k, np.nan) for k in hg['key']]), np.array([LD.get(k, np.nan) for k in hg['key']]), oe_h)
    # 和等級的關係（第一批 + holdout）
    yy = np.r_[y, hy]; FF = np.r_[Ftr, Fh]
    print('\n各真實等級（D→6D）的平均：', flush=True)
    for j, name in enumerate(('目標勝率', '領先目數/10', '勝率 × 對手等級', '(1−勝率) × 對手等級')):
        print('  %-18s %s' % (name, ' '.join('%6.3f' % FF[yy == k, j].mean() for k in range(10))), flush=True)
    rk = lambda a: pd.Series(a).rank().values
    print('  Spearman（和真實等級）：' + '、'.join('%s %+.3f' % (n, np.corrcoef(rk(FF[:, j]), rk(yy))[0, 1]) for j, n in enumerate(('勝率', '領先', '勝×對手', '負×對手'))), flush=True)
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); qp = np.array([p for p, _, _ in qs]); Y = np.array([hy[i[0]] for _, _, i in qs])
    gm = lambda A: np.stack([A[i].mean(0) for _, _, i in qs])
    M3 = gm(m3.game_logp(hXm, z_(len(hy)))); s3 = rank_score(expected_score_decision(M3 * 4), Y)

    def report(name, d):
        pn = [float(d[ns == n].mean()) for n in (5, 10, 15, 20)]; lv = [float(d[Y == k].mean()) for k in range(10)]
        ok = d.mean() >= 0.01 and min(pn) >= -0.01 and min(lv) >= -0.01
        print('%s：整體 %+.4f｜5/10/15/20 盤 %s｜各等級 %s → %s' % (
            name, d.mean(), ' '.join('%+.4f' % x for x in pn), ' '.join('%+.3f' % x for x in lv), '通過' if ok else '沒通過'), flush=True)
        return {'gain': float(d.mean()), 'per_n': pn, 'per_level': lv, 'pass': bool(ok)}
    print('\nkg3（holdout）%.4f' % s3.mean(), flush=True)
    # A
    mA = Fusion(use_cnn=False).fit(np.concatenate([Xt, Ftr], 1), z_(len(y)), y)
    MA = gm(mA.game_logp(np.concatenate([hXm, Fh], 1), z_(len(hy))))
    out['A'] = report('A. 勝負特徵加進校正模型', rank_score(expected_score_decision(MA * 4), Y) - s3)
    # B
    mB = Fusion(use_cnn=False).fit(np.concatenate([Ftr, oe_tr[:, None]], 1), z_(len(y)), y)
    MB = gm(mB.game_logp(np.concatenate([Fh, oe_h[:, None]], 1), z_(len(hy))))
    per = {l: rank_score(expected_score_decision((M3 + l * MB) * 4), Y) for l in LAMBDAS}
    up = np.unique(qp); cvs = np.zeros(len(qs)); picks = []
    for rep in range(5):
        half = set(np.random.default_rng(1300 + rep).choice(up, len(up) // 2, replace=False))
        m = np.array([p in half for p in qp])
        for a in (m, ~m):
            l = max(LAMBDAS, key=lambda l: per[l][a].mean()); picks.append(l); cvs[~a] += per[l][~a] / 5
    print('B. late fusion 挑到的 λ：%s' % picks, flush=True)
    out['B'] = report('B. late fusion（交叉驗證）', cvs - s3)
    best = [k for k in ('A', 'B') if out[k]['pass']]
    out['adopt'] = max(best, key=lambda k: out[k]['gain']) if best else None
    print('\n結論：%s' % ('採用 ' + out['adopt'] if out['adopt'] else 'A、B 都沒通過 → 停，競賽二維持 kg3'), flush=True)
    json.dump(out, open('logs/kg_outcome_eval.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

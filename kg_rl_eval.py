"""競賽二 RL：kg3 + λ·RL（落子點輸入的等級 head）late fusion（規則見 EXPERIMENTS.md 11/22，看結果前寫定）。
  python kg_rl_eval.py RL   → logs/kg_rl_eval_RL.json（通過才寫 submission_rank_kgRL.csv）
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_oppmarg import raw
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision, rank_score

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
LAM = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
z_ = lambda n: np.zeros((n, 0))


def main(tag):
    ts, tc, os_, oc, tr, _ = raw(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    y = tr['rank'].map(L.index).values
    m3 = Fusion(use_cnn=False).fit(kg_features(ts, tc), z_(len(y)), y)
    hts, htc, hos, hoc, hg, _ = raw(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                                    ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    hy = hg['rank'].map(L.index).values; G3 = m3.game_logp(merged_feat(hts, htc, hos, hoc), z_(len(hy)))
    heads = {}
    for t in (tag, 'R1b'):
        z = np.load('logs/rank_head_%s_holdout.npz' % t, allow_pickle=True); H = dict(zip(z['ids'], z['logp']))
        heads[t] = np.stack([H[k] for k in hg['key']])
    assert np.isfinite(heads[tag]).all(), 'RL holdout 有缺值'
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups); ns = np.array([n for _, n, _ in qs]); Y = np.array([hy[i[0]] for _, _, i in qs]); P = np.array([p for p, _, _ in qs])
    agg = lambda G: np.stack([G[i].mean(0) for _, _, i in qs])
    M3 = agg(G3); s3 = rank_score(expected_score_decision(M3 * 4), Y)
    up = np.unique(P); out = {'kg3': float(s3.mean())}
    rb = np.random.default_rng(0); pidx = {p: np.where(P == p)[0] for p in up}
    B = [np.concatenate([pidx[p] for p in rb.choice(up, len(up))]) for _ in range(1000)]
    for t in (tag, 'R1b'):
        MH = agg(heads[t])
        alone = rank_score(expected_score_decision(MH * 4), Y)
        per = {l: rank_score(expected_score_decision((M3 + l * MH) * 4), Y) for l in LAM}
        cvs = np.zeros(len(Y)); picks = []
        for r in range(5):
            half = set(np.random.default_rng(1300 + r).choice(up, len(up) // 2, replace=False)); a = np.array([p in half for p in P])
            for A in (a, ~a):
                l = max(LAM, key=lambda l: per[l][A].mean()); picks.append(l); cvs[~A] += per[l][~A] / 5
        d = cvs - s3; lo, hi = np.percentile([d[b].mean() for b in B], [2.5, 97.5])
        sig = [L[k] for k in range(10) if np.percentile([d[b][Y[b] == k].mean() for b in B if (Y[b] == k).any()], 97.5) < 0]
        ok = d.mean() >= 0.03 and not sig
        out[t] = {'alone': float(alone.mean()), 'per': {str(l): float(v.mean()) for l, v in per.items()}, 'picks': picks, 'cv': float(cvs.mean()),
                  'gain': float(d.mean()), 'ci': [float(lo), float(hi)], 'by_n': [float(d[ns == n].mean()) for n in (5, 10, 15, 20)],
                  'by_level': [float(d[Y == k].mean()) for k in range(10)], 'sig_bad': sig, 'pass': bool(ok)}
        print('%s：單獨 %.4f｜kg3 + λ·%s：%s｜交叉驗證 %.4f（%+.4f，%+.4f～%+.4f），挑到 λ %s｜5/10/15/20 盤 %s' % (
            t, alone.mean(), t, ' '.join('λ%g %.4f' % (l, v.mean()) for l, v in per.items()), cvs.mean(), d.mean(), lo, hi, picks,
            ' '.join('%+.4f' % x for x in out[t]['by_n'])), flush=True)
        print('  各等級 %s｜顯著退步 %s → %s' % (' '.join('%s %+.3f' % (L[k], x) for k, x in enumerate(out[t]['by_level'])), '、'.join(sig) or '無',
                                            '通過' if ok else '沒通過'), flush=True)
    print('kg3 holdout %.4f' % s3.mean(), flush=True)
    json.dump(out, open('logs/kg_rl_eval_%s.json' % tag, 'w'), ensure_ascii=False, indent=1)
    if out[tag]['pass']:
        lam = max(LAM, key=lambda l: out[tag]['per'][str(l)])
        print('通過 → 產生 submission_rank_kg%s.csv（λ=%g，全體最佳）' % (tag, lam), flush=True)
        # 測試題：同 kg3 正式版（kg_predict4 的 kg3 test 流程）＋ λ·head
        import kg_rl_submit
        kg_rl_submit.main(tag, lam)


if __name__ == '__main__':
    main(sys.argv[1])

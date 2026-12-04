"""競賽一 C5：原測試集套用 HL64（規則見 EXPERIMENTS.md 11/22，看結果前寫定）。
模擬：holdout 執黑 ≥ 120 盤的 100 人；原本版每人 100 盤候選、較難版每人 20 盤候選；題目 5/10/15/20 盤 × 4 seed。
格點：指紋 + w_H·H2d64 + w_HL·HL64；基準 = TD_ORIG（指紋 + H2d64 × 2）。依玩家兩半交叉驗證（較難版）。
  python orig_eval3.py   → logs/orig_eval3.json
"""
import json

import numpy as np
import pandas as pd

import player_fp2 as F
from emb_cv import topk
from hl_embed import build_hl
from trunk_embed import build, unit

WH, WHL = (0, 2), (0, 1, 2, 4, 8, 16, 32)


def sims_for(g, ncand):
    players = sorted(g['player_id'].unique()); sims = []
    for seed in range(4):
        rng = np.random.default_rng(3000 + seed); cand, qs = {}, []
        for j, p in enumerate(players):
            ks = list(rng.permutation(g['key'][g['player_id'] == p]))
            cand[p] = ks[:ncand]; rest = ks[100:]          # 題目一律從第 101 盤之後取（兩版題目相同）
            n = (5, 10, 15, 20)[(j + seed) % 4]
            if len(rest) >= n:
                qs.append((p, n, rest[:n]))
        sims.append((cand, qs))
    return sims


def main():
    g = pd.read_csv('rank-packed/kg_origsim_games.csv')
    embed, _, _ = build()
    VH = dict(zip(g['key'], unit(embed(list(g['key']), list(g['color']), ['logs/trunk_moves_origsim']))))
    VL = dict(zip(g['key'], unit(build_hl('HL64')(list(g['key']), list(g['color']), ['logs/trunk_moves_origsim']))))
    ok = [k for k in g['key'] if np.isfinite(VH[k]).all() and np.isfinite(VL[k]).all()]
    g = g[g['key'].isin(set(ok))]
    print('原測試集型模擬：%d 人、%d 盤（H2d64 與 HL64 都有）' % (g['player_id'].nunique(), len(g)), flush=True)
    d = F.load(); gid = dict(zip(d['key'], d['moves']))
    F.ensure_patterns([gid[k] for k in g['key']], d['color'].tolist())
    cfg = F.parse_cfg('h20i:1,p5i:2,mi:12')
    u = lambda v: v / (np.linalg.norm(v) + 1e-9)
    out = {}
    for ver, nc in (('orig', 100), ('hard', 20)):
        sims = sims_for(g, nc)
        qplayer = np.concatenate([[p for p, _, _ in qs] for _, qs in sims]); qn = np.concatenate([[n for _, n, _ in qs] for _, qs in sims])
        mats = {'F': [], 'H': [], 'L': []}; truth = []
        for cand, qs in sims:
            c2 = {p: {'B': [gid[k] for k in ks], 'W': []} for p, ks in cand.items()}
            fams, pl, S, t = F.score_matrix(cfg, c2, [(p, n, {'B': [gid[k] for k in ks], 'W': []}) for p, n, ks in qs])
            mats['F'].append(S); truth.append(t)
            for name, V in (('H', VH), ('L', VL)):
                Pm = np.stack([u(np.mean([V[k] for k in cand[p]], 0)) for p in pl])
                mats[name].append(np.stack([Pm @ u(np.mean([V[k] for k in q], 0)) for _, _, q in qs]))
        per = {(wh, wl): np.concatenate([topk(mats['F'][j] + wh * mats['H'][j] + wl * mats['L'][j], truth[j]) for j in range(4)])
               for wh in WH for wl in WHL}
        top1 = {k: np.concatenate([np.argmax(mats['F'][j] + k[0] * mats['H'][j] + k[1] * mats['L'][j], 1) for j in range(4)]) for k in per}
        base = per[(2, 0)]
        up = np.unique(qplayer); cvs = []; picks = []
        for r in range(5):
            half = set(np.random.default_rng(1400 + r).choice(up, len(up) // 2, replace=False)); m = np.array([p in half for p in qplayer]); tot = 0
            for a in (m, ~m):
                b = max(per, key=lambda c: per[c][a].mean()); picks.append(b); tot += per[b][~a].sum()
            cvs.append(tot / len(qplayer))
        best = max(per, key=lambda c: per[c].mean())
        out[ver] = {'base': float(base.mean()), 'cv': float(np.mean(cvs)), 'gain': float(np.mean(cvs) - base.mean()), 'best': list(best),
                    'best_score': float(per[best].mean()), 'picks': [list(x) for x in picks],
                    'top1_change_best_vs_base': float((top1[best] != top1[(2, 0)]).mean()), 'per': {str(k): float(v.mean()) for k, v in per.items()}}
        print('[%s：每人 %d 盤候選] 基準（指紋 + H2d64×2）%.4f｜5/10/15/20 盤 %s' % (ver, nc, base.mean(), ' '.join('%.4f' % base[qn == n].mean() for n in (5, 10, 15, 20))), flush=True)
        print('  ' + '；'.join('w_H=%d w_HL=%s %.4f' % (k[0], k[1], v.mean()) for k, v in per.items()), flush=True)
        print('  交叉驗證 %.4f（%+.4f）；全體最佳 %s %.4f；挑到 %s；top_1 和基準不同 %.3f' % (
            np.mean(cvs), np.mean(cvs) - base.mean(), best, per[best].mean(), picks, out[ver]['top1_change_best_vs_base']), flush=True)
    hb = tuple(out['hard']['best'])
    out['orig']['score_at_hard_best'] = out['orig']['per'][str(hb)]
    ok = out['hard']['gain'] >= 0.006 and out['orig']['per'][str(hb)] >= out['orig']['base'] - 1e-9
    out['pass'] = bool(ok)
    print('→ 較難版交叉驗證增益 %+.4f；原本版在較難版最佳設定 %s 的分數 %.4f（基準 %.4f）→ %s' % (
        out['hard']['gain'], hb, out['orig']['per'][str(hb)], out['orig']['base'], '通過' if ok else '沒通過'), flush=True)
    json.dump(out, open('logs/orig_eval3.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

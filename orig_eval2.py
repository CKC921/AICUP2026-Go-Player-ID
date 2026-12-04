"""競賽一原測試集：在原測試集型模擬上再挑一次設定（Kai 11/20，CPU，規則事先定好）。

模擬同 orig_eval.py（holdout 執黑 ≥ 120 盤的 100 人、每人 100 盤候選、5/10/15/20 盤題 × 4 seed）。
家族：指紋（h20i:1,p5i:2,mi:12）、H2d64、L7607c-32、ArcFace（A3+A4+A6+A7+A8）；池內 CSLS（k10、α0.5）開 / 關。
格點：w_H ∈ {1,2,4,8}、w_L ∈ {0,1,2,4}、w_E ∈ {0,1,2,4,8,16}、CSLS ∈ {關, 開} 一起按玩家兩半交叉驗證挑。
基準 = TD_ORIG（指紋 + H2d64 × 2、沒有 CSLS）。交叉驗證增益 ≥ +0.004（總分 ≥ +0.002）→ 回報設定，提交檔另外做（需要原測試集 L / ArcFace 向量）
  python orig_eval2.py   → logs/orig_eval2.json
"""
import json

import numpy as np
import pandas as pd

import player_fp2 as F
from emb_cv import csls, load_set, topk
from trunk_embed import build, unit
from trunk_id_check import Transform
from trunk_mixed_check import color_center, load_feats

WH, WL, WE = (1, 2, 4, 8), (0, 1, 2, 4), (0, 1, 2, 4, 8, 16)


def main():
    embed, _, _ = build()
    g = pd.read_csv('rank-packed/kg_origsim_games.csv')
    E = unit(embed(list(g['key']), list(g['color']), ['logs/trunk_moves_origsim']))
    VH = {k: e for k, e in zip(g['key'], E) if np.isfinite(e).all()}
    g = g[g['key'].isin(VH)]
    # L7607c-32
    Tp = load_feats('logs/kg_trunk_trainpl.npz')
    trp = pd.read_csv('rank-packed/kg_trunk_trainpl_games.csv'); trp = trp[trp['key'].isin(Tp)]
    Xc, means = color_center(np.stack([Tp[k] for k in trp['key']]), trp['color'].values)
    tf = Transform('lda', 32).fit(Xc, trp['player_id'].values)
    To = load_feats('logs/kg_trunk_origsim.npz')
    VL = dict(zip(g['key'], unit(tf(color_center(np.stack([To[k] for k in g['key']]), g['color'].values, means)[0]))))
    k2e = load_set('A3+A4+A6+A7+A8'); VE = {k: k2e[k] for k in g['key']}
    players = sorted(g['player_id'].unique())
    sims = []
    for seed in range(4):
        rng = np.random.default_rng(3000 + seed)
        cand, qs = {}, []
        for j, p in enumerate(players):
            ks = list(rng.permutation(g['key'][g['player_id'] == p]))
            cand[p] = ks[:100]
            n = (5, 10, 15, 20)[(j + seed) % 4]
            if len(ks) >= 100 + n:
                qs.append((p, n, ks[100:100 + n]))
        sims.append((cand, qs))
    qplayer = np.concatenate([[p for p, _, _ in qs] for _, qs in sims])
    qn = np.concatenate([[n for _, n, _ in qs] for _, qs in sims])
    d = F.load(); gid = dict(zip(d['key'], d['moves']))
    F.ensure_patterns([gid[k] for k in g['key']], d['color'].tolist())
    cfg = F.parse_cfg('h20i:1,p5i:2,mi:12')
    u = lambda v: v / (np.linalg.norm(v) + 1e-9)
    mats = {'F': [], 'H': [], 'L': [], 'E': []}; truth = []
    for cand, qs in sims:
        c2 = {p: {'B': [gid[k] for k in ks], 'W': []} for p, ks in cand.items()}
        fams, pl, S, t = F.score_matrix(cfg, c2, [(p, n, {'B': [gid[k] for k in ks], 'W': []}) for p, n, ks in qs])
        C = np.stack([sum(w * f.score(c2[p]) for f, w in fams) for p in pl])
        mats['F'].append((S, C)); truth.append(t)
        for name, V in (('H', VH), ('L', VL), ('E', VE)):
            Pm = np.stack([u(np.mean([V[k] for k in cand[p]], 0)) for p in pl])
            mats[name].append((np.stack([Pm @ u(np.mean([V[k] for k in q], 0)) for _, _, q in qs]), Pm @ Pm.T))

    def score(wh, wl, we, cs):
        out = []
        for j in range(len(sims)):
            S = mats['F'][j][0] + wh * mats['H'][j][0] + wl * mats['L'][j][0] + we * mats['E'][j][0]
            if cs:
                C = mats['F'][j][1] + wh * mats['H'][j][1] + wl * mats['L'][j][1] + we * mats['E'][j][1]
                S = csls(S, C)
            out.append(topk(S, truth[j]))
        return np.concatenate(out)
    per = {(wh, wl, we, cs): score(wh, wl, we, cs) for wh in WH for wl in WL for we in WE for cs in (False, True)}
    base = per[(2, 0, 0, False)]
    print('基準 TD_ORIG（指紋 + H2d64 × 2）%.4f｜5/10/15/20 盤 %s' % (base.mean(), ' '.join('%.4f' % base[qn == n].mean() for n in (5, 10, 15, 20))), flush=True)
    for name, key in (('+ CSLS', (2, 0, 0, True)), ('+ L × 1', (2, 1, 0, False)), ('+ ArcFace × 4', (2, 0, 4, False)), ('+ ArcFace × 16', (2, 0, 16, False))):
        print('  %-14s %.4f（%+.4f）' % (name, per[key].mean(), per[key].mean() - base.mean()), flush=True)
    top = sorted(per, key=lambda k: -per[k].mean())[:5]
    print('全體最好的 5 組（w_H, w_L, w_E, CSLS）：' + '；'.join('%s %.4f' % (k, per[k].mean()) for k in top), flush=True)
    up = np.unique(qplayer); cvs = []
    for r in range(5):
        half = set(np.random.default_rng(1400 + r).choice(up, len(up) // 2, replace=False))
        m = np.array([p in half for p in qplayer]); tot = 0
        for a in (m, ~m):
            b = max(per, key=lambda c: per[c][a].mean()); tot += per[b][~a].sum()
        cvs.append(tot / len(qplayer))
    cv = float(np.mean(cvs)); gain = cv - base.mean(); best = top[0]
    ok = gain >= 0.004
    print('交叉驗證 %.4f（%+.4f，總分約 %+.4f）；全體最佳 %s → %s' % (cv, gain, gain / 2, best, '值得做提交檔' if ok else '不做（模擬已接近滿分，差距在雜訊內）'), flush=True)
    json.dump({'base': float(base.mean()), 'cv': cv, 'gain': gain, 'best': list(map(float, best)), 'pass': bool(ok)},
              open('logs/orig_eval2.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

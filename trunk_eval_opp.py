"""競賽一：對手家族（題目每盤的對手 vs 候選人每盤的對手，取最高餘弦再平均）加進 TD_H2d64 組合（Kai 11/20，規則事先定好）。

黑白混合模擬（和 trunk_eval.py 同一批題目）+ KataGo 過濾；TD_H2d64 的其他權重固定（w_r 0.8、H2d64 8、L7607c-32 1），
對手家族權重 w_o ∈ {0, 0.5, 1, 2, 4, 8} 按玩家兩半交叉驗證挑。比 TD_H2d64 ≥ +0.003 → 做 submission_player_TD_OPP.csv + validate（不上傳）
  python trunk_eval_opp.py
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

import player_fp2 as F
from d_check_mixed import kg_logp
from emb_cv import csls, load_set, topk
from trunk_eval import l7607c32
from trunk_mixed_check import make_sims

WO = (0, 0.5, 1, 2, 4, 8)
WR, WT, WL = 0.8, 8, 1


def main():
    g = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv')
    color = dict(zip(g['key'], g['color']))
    sims = make_sims(g)
    qplayer = np.concatenate([[p for p, _, _ in qs] for _, qs in sims])
    up = np.unique(qplayer)
    halves = [np.array([p in set(np.random.default_rng(1400 + r).choice(up, len(up) // 2, replace=False)) for p in qplayer]) for r in range(5)]
    unit = lambda v: v / (np.linalg.norm(v) + 1e-9)
    z = np.load('logs/trunk_head_H2d64_hm.npz', allow_pickle=True); VH = dict(zip(z['ids'], z['emb'].astype(np.float32)))
    VL = l7607c32(list(g['key']), list(g['color']))
    z = np.load('logs/oppemb_hm.npz', allow_pickle=True); VO = {k: v for k, v in zip(z['ids'], z['emb']) if np.isfinite(v).all()}

    def tmats(V):
        out = []
        for cand, qs in sims:
            players = sorted(cand)
            pv = lambda ks: unit(np.mean([V[k] for k in ks], 0))
            Pm = np.stack([pv(cand[p]) for p in players])
            out.append((np.stack([Pm @ pv(q) for _, _, q in qs]), Pm @ Pm.T))
        return out

    def omats():
        out = []
        for cand, qs in sims:
            players = sorted(cand)
            A, own = [], []
            for i, p in enumerate(players):
                for k in cand[p]:
                    if k in VO:
                        A.append(VO[k]); own.append(i)
            A = np.stack(A); own = np.array(own)

            def sc(ks):
                ks = [k for k in ks if k in VO]
                if not ks:
                    return np.zeros(len(players))
                S = np.stack([VO[k] for k in ks]) @ A.T
                best = np.full((len(ks), len(players)), -1.0)
                for j in range(len(ks)):
                    np.maximum.at(best[j], own, S[j])
                return best.mean(0)
            out.append((np.stack([sc(q) for _, _, q in qs]), np.stack([sc(cand[p]) for p in players])))
        return out
    TH, TL, TO = tmats(VH), tmats(VL), omats()
    d = F.load(); gid = dict(zip(d['key'], d['moves']))
    k2e = load_set('A3+A4+A6+A7+A8'); kg = kg_logp(g)
    hk = list(g['key'])
    for k in hk:
        F.EMB[gid[k]] = k2e[k]; F.RANKLP[gid[k]] = kg[k]
    F.ensure_patterns([gid[k] for k in hk], d['color'].tolist())
    to2 = lambda ks: {'B': [gid[k] for k in ks if color[k] == 'B'], 'W': [gid[k] for k in ks if color[k] == 'W']}

    def mats(cfg_text):
        cfg = F.parse_cfg(cfg_text); out = []
        for cand, qs in sims:
            c2 = {p: to2(ks) for p, ks in cand.items()}
            fams, players, S, truth = F.score_matrix(cfg, c2, [(p, n, to2(ks)) for p, n, ks in qs])
            out.append((S, np.stack([sum(w * f.score(c2[p]) for f, w in fams) for p in players]), truth))
        return out
    fp, em, rk = mats('h20i:1,p5i:2,mi:4'), mats('e:1'), mats('r5:1')
    truth = [t for _, _, t in fp]
    base = [(fp, 1), (em, 20), (rk, WR), (TH, WT), (TL, WL)]

    def run(parts):
        sc, t1 = [], []
        for j in range(len(sims)):
            S = sum(w * p[j][0] for p, w in parts); C = sum(w * p[j][1] for p, w in parts)
            Z = csls(S, C); sc.append(topk(Z, truth[j])); t1.append(Z.argmax(1))
        return np.concatenate(sc), np.concatenate(t1)
    s_o, _ = run([(TO, 1)])
    print('對手家族單獨：%.4f' % s_o.mean(), flush=True)
    per, top = {}, {}
    for w in WO:
        per[w], top[w] = run(base + ([(TO, w)] if w else []))
        print('  w_o=%-4g 全體 %.4f' % (w, per[w].mean()), flush=True)
    cvs = []
    for m in halves:
        tot = 0
        for a in (m, ~m):
            b = max(WO, key=lambda w: per[w][a].mean()); tot += per[b][~a].sum()
        cvs.append(tot / len(qplayer))
    cv = float(np.mean(cvs)); gain = cv - per[0].mean()
    bw = max(WO, key=lambda w: per[w].mean())
    chg = float((top[bw] != top[0]).mean())
    print('TD_H2d64 設定 %.4f → 加對手家族（交叉驗證）%.4f（%+.4f）；全體最佳 w_o=%g，模擬 top_1 和 TD_H2d64 不同 %.3f' % (
        per[0].mean(), cv, gain, bw, chg), flush=True)
    res = {'alone': float(s_o.mean()), 'base': float(per[0].mean()), 'cv': cv, 'gain': gain, 'best_w': bw, 'sim_change': chg}
    if gain >= 0.003 and bw > 0:
        out = 'submission_player_TD_OPP.csv'
        spec2 = 'h20i:1,p5i:2,mi:4,r5:%g,e:20,u:%g,t:%g,o:%g' % (WR, WT, WL, bw)
        F.main_predict('h20i:1,p5i:2,mi:12', out, spec2, 'logs/kg_test2pools_logp.npz', 'cslsc_k10_a0.5',
                       'runs-emb/ENS_A3_A4_A6_A7_A8/test2_emb.npz', 'logs/trunk_L7607c32_test2pools.npz', 'logs/trunk_head_H2d64_t2.npz',
                       'logs/oppemb_t2.npz')
        v = subprocess.run([sys.executable, 'validate_submission.py', 'player', out], capture_output=True, text=True).stdout
        print(v, flush=True); open('logs/submission_player_TD_OPP_validate.txt', 'w').write(v)
        a = pd.read_csv(out).merge(pd.read_csv('submission_player_TD_H2d64.csv'), on='question_id', suffixes=('', '_r'))
        for pre in ('pub_', 'priv_', 'pub2_', 'priv2_'):
            mm = a['question_id'].str.startswith(pre)
            print('  %-6s 和 TD_H2d64 top_1 不同 %.1f%%' % (pre, 100 * (a['top_1'][mm] != a['top_1_r'][mm]).mean()), flush=True)
        res['submission'] = out
    else:
        print('沒有比 TD_H2d64 多 +0.003 → 不做提交檔', flush=True)
    json.dump(res, open('logs/trunk_eval_opp.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

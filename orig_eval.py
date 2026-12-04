"""競賽一原測試集：主幹特徵 H2d64 能不能幫忙（Kai 11/20，規則事先定好）。

原測試集型模擬：holdout 玩家（H2d64 沒看過）裡執黑 ≥ 120 盤的 100 人（rank-packed/kg_origsim_games.csv）；
每人 100 盤執黑當候選，其餘 20 盤出 5/10/15/20 盤題（4 seed，盤數輪流）。池只有 100 人（測試題 400 人）→ 分數偏樂觀，只看相對增益。
基準 = 現行原測試集設定 h20i:1,p5i:2,mi:12（沒有 CSLS）；加 H2d64 家族（每盤向量平均 → 餘弦），權重 w ∈ {0,1,2,4,8,16,32} 按玩家兩半交叉驗證。
判斷：交叉驗證增益 / 2（原測試集占總分一半）≥ +0.002 → 原測試集改用新設定（test2 維持 TD_H2d64）→ submission_player_TD_ORIG.csv + validate（不上傳）
  python orig_eval.py
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

import player_fp2 as F
from emb_cv import topk
from trunk_embed import build, unit

WS = (0, 1, 2, 4, 8, 16, 32)


def main():
    embed, _, _ = build()
    g = pd.read_csv('rank-packed/kg_origsim_games.csv')
    E = unit(embed(list(g['key']), list(g['color']), ['logs/trunk_moves_origsim']))
    V = {k: e for k, e in zip(g['key'], E) if np.isfinite(e).all()}
    g = g[g['key'].isin(V)]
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
    print('原測試集型模擬：%d 人候選池、每 seed %d 題 × 4' % (len(players), len(sims[0][1])), flush=True)
    d = F.load(); gid = dict(zip(d['key'], d['moves']))
    F.ensure_patterns([gid[k] for k in g['key']], d['color'].tolist())
    cfg = F.parse_cfg('h20i:1,p5i:2,mi:12')
    u = lambda v: v / (np.linalg.norm(v) + 1e-9)
    FPm, Hm, truth = [], [], []
    for cand, qs in sims:
        c2 = {p: {'B': [gid[k] for k in ks], 'W': []} for p, ks in cand.items()}
        fams, pl, S, t = F.score_matrix(cfg, c2, [(p, n, {'B': [gid[k] for k in ks], 'W': []}) for p, n, ks in qs])
        Pm = np.stack([u(np.mean([V[k] for k in cand[p]], 0)) for p in pl])
        FPm.append(S); Hm.append(np.stack([Pm @ u(np.mean([V[k] for k in q], 0)) for _, _, q in qs])); truth.append(t)
    per = {w: np.concatenate([topk(FPm[j] + w * Hm[j], truth[j]) for j in range(len(sims))]) for w in WS}
    alone = np.concatenate([topk(Hm[j], truth[j]) for j in range(len(sims))])
    print('H2d64 單獨 %.4f｜指紋（現行）%.4f' % (alone.mean(), per[0].mean()), flush=True)
    for w in WS[1:]:
        print('  + H2d64 × %-3g %.4f（%+.4f）｜5/10/15/20 盤 %s' % (w, per[w].mean(), per[w].mean() - per[0].mean(),
              ' '.join('%.3f' % per[w][qn == n].mean() for n in (5, 10, 15, 20))), flush=True)
    up = np.unique(qplayer); cvs = []
    for r in range(5):
        half = set(np.random.default_rng(1400 + r).choice(up, len(up) // 2, replace=False))
        m = np.array([p in half for p in qplayer]); tot = 0
        for a in (m, ~m):
            b = max(WS, key=lambda w: per[w][a].mean()); tot += per[b][~a].sum()
        cvs.append(tot / len(qplayer))
    cv = float(np.mean(cvs)); gain = cv - per[0].mean(); bw = max(WS, key=lambda w: per[w].mean())
    ok = gain / 2 >= 0.002 and bw > 0
    print('交叉驗證 %.4f（%+.4f）→ 總分預估 %+.4f；全體最佳 w=%g → %s' % (cv, gain, gain / 2, bw, '做提交檔' if ok else '不做'), flush=True)
    res = {'alone': float(alone.mean()), 'base': float(per[0].mean()), 'cv': cv, 'gain': gain, 'best_w': bw, 'pass': bool(ok)}
    if ok:
        # 原測試集題目和候選的 H2d64 向量 + test2 兩池（trunk_head 輸出）合在一起
        ids, cols = [], []
        for split in ('public', 'private'):
            c = pd.read_csv(f'tests/player_identification_candidates_{split}.csv', dtype=str, keep_default_na=False)
            ids += list(c['game_id']); cols += list(c['color'])
            q = pd.read_csv(f'tests/player_identification_test_{split}.csv', dtype=str, keep_default_na=False)
            for _, r in q.iterrows():
                for i in range(1, int(r['num_games']) + 1):
                    ids.append('%s#%d' % (r['question_id'], i)); cols.append(r['color_%d' % i])
        Eo = embed(ids, cols, ['logs/trunk_moves_origtest'], mm='logs/trunk_moves_cache_orig.npy')
        import os; os.remove('logs/trunk_moves_cache_orig.npy')
        t2 = np.load('logs/trunk_head_H2d64_t2.npz', allow_pickle=True)
        okk = np.isfinite(Eo).all(1)
        np.savez('logs/trunk_h2d64_all.npz', ids=np.concatenate([np.array(ids, dtype=object)[okk], t2['ids']]),
                 emb=np.concatenate([unit(Eo[okk]), t2['emb']]))
        print('原測試集 H2d64 向量 %d / %d 盤' % (okk.sum(), len(ids)), flush=True)
        out = 'submission_player_TD_ORIG.csv'
        F.main_predict('h20i:1,p5i:2,mi:12,u:%g' % bw, out, 'h20i:1,p5i:2,mi:4,r5:0.8,e:20,u:8,t:1', 'logs/kg_test2pools_logp.npz',
                       'cslsc_k10_a0.5', 'runs-emb/ENS_A3_A4_A6_A7_A8/test2_emb.npz', 'logs/trunk_L7607c32_test2pools.npz',
                       'logs/trunk_h2d64_all.npz')
        v = subprocess.run([sys.executable, 'validate_submission.py', 'player', out], capture_output=True, text=True).stdout
        print(v, flush=True); open('logs/submission_player_TD_ORIG_validate.txt', 'w').write(v)
        a = pd.read_csv(out).merge(pd.read_csv('submission_player_TD_H2d64.csv'), on='question_id', suffixes=('', '_r'))
        for pre in ('pub_', 'priv_', 'pub2_', 'priv2_'):
            mm = a['question_id'].str.startswith(pre)
            print('  %-6s 和 TD_H2d64 top_1 不同 %.1f%%' % (pre, 100 * (a['top_1'][mm] != a['top_1_r'][mm]).mean()), flush=True)
        res['submission'] = out
    json.dump(res, open('logs/orig_eval.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

"""D（競賽一 test2 兩池用 KataGo Human SL 做棋力過濾）之前的驗證。全部用 CPU。

模擬 test2 型題目，玩家 = holdout（ArcFace、E4 CNN、KataGo 校正模型都沒看過）：
  候選池：400 位 holdout 玩家（20 盤的玩家隨機取 10 盤當候選、10 盤的玩家全部當候選）
  題目：20 盤的 200 位玩家，從其餘 10 盤出 1/2/3/5 盤題（每個 seed 每人 1 題、盤數輪流），4 個 seed
分數 = 指紋（h20i:1,p5i:2,mi:4）+ ArcFace（最佳組合，e:w）+ 棋力過濾 r5:w_r + 池內 CSLS
比較棋力來源：不過濾 / E4 CNN / KataGo（kg3 做法的校正模型、只用目標落子，和 D 要算的測試題一致）
棋力權重用交叉驗證（按玩家分兩半）挑。KataGo − CNN ≥ 0.02 → 建立 logs/d_go
  python d_check.py
"""
import json

import numpy as np
import pandas as pd

import player_fp2 as F
from emb_cv import load_set, topk
from kg_fusion import Fusion
from kg_predict5 import load_target

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
NORM = 'cslsc_k10_a0.5'
R_WEIGHTS = (0.1, 0.2, 0.4, 0.8, 1.2, 1.6, 2.4, 3.2)


def main():
    best = open('logs/emb_best.txt').read().split()
    ens = '+'.join(best)
    w_e = 20
    try:
        t = open('logs/emb_after_%s.txt' % best[-1]).read().split('\n', 1)[1]
        w_e = json.loads(t)[ens]['w']
    except Exception:
        pass
    print('ArcFace 組合 %s，e:%d' % (ens, w_e), flush=True)
    d = F.load()
    gid = dict(zip(d['key'], d['moves']))
    h = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])
    groups = {p: list(g['key']) for p, g in h.groupby('player_id')}
    color = dict(zip(h['key'], h['color']))
    # 棋力來源
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    vr = np.where(meta['player_id'].isin(valp).values)[0]
    cnn = dict(zip(meta['key'].values[vr], np.load('runs/E4_hd/val_logp.npy')))
    Xtr, ytr = load_target(['logs/kg_train8k.npz'], ['rank-packed/kg_train_games.csv'])
    fm = Fusion(use_cnn=False).fit(Xtr, np.zeros((len(ytr), 0)), ytr)
    hX, _ = load_target(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                        ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    hk = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])['key'].values
    kg = dict(zip(hk, fm.game_logp(hX, np.zeros((len(hX), 0)))))
    k2e = load_set(ens)
    for k in h['key']:
        F.EMB[gid[k]] = k2e[k]
    all_g = [gid[k] for k in h['key']]
    F.ensure_patterns(all_g, d['color'].tolist())
    # 模擬題
    sims = []
    for seed in range(4):
        rng = np.random.default_rng(1000 + seed)
        cand, qs = {}, []
        players20 = [p for p, ks in groups.items() if len(ks) >= 20]
        for j, (p, ks) in enumerate(sorted(groups.items())):
            ks = list(rng.permutation(ks))
            cg = ks[:10]
            cand[p] = {'B': [gid[k] for k in cg if color[k] == 'B'], 'W': [gid[k] for k in cg if color[k] == 'W']}
            if p in players20:
                n = (1, 2, 3, 5)[(players20.index(p) + seed) % 4]
                qk = ks[10:10 + n]
                qs.append((p, n, {'B': [gid[k] for k in qk if color[k] == 'B'], 'W': [gid[k] for k in qk if color[k] == 'W']}))
        sims.append((cand, qs))
    print('模擬：%d 個 seed × %d 題，候選池 %d 人' % (len(sims), len(sims[0][1]), len(sims[0][0])), flush=True)
    base_cfg = F.parse_cfg('h20i:1,p5i:2,mi:4,e:%d' % w_e)
    per = {}
    qplayer = np.concatenate([[p for p, _, _ in qs] for _, qs in sims])
    qn = np.concatenate([[n for _, n, _ in qs] for _, qs in sims])
    for src, table in (('不過濾', None), ('E4 CNN', cnn), ('KataGo Human SL', kg)):
        weights = (0,) if table is None else R_WEIGHTS
        for wr in weights:
            if table is not None:
                F.RANKLP.clear()
                for k in h['key']:
                    F.RANKLP[gid[k]] = table[k]
            cfg = base_cfg + ([('r', 5, False, wr)] if table is not None else [])
            sc = []
            for cand, qs in sims:
                fams, players, S, truth = F.score_matrix(cfg, cand, qs)
                sc.append(topk(F.normalize(S, NORM, fams, cand, players), truth))
            per[(src, wr)] = np.concatenate(sc)
    up = np.unique(qplayer)

    def cv(cands):
        out = []
        for rep in range(5):
            half = set(np.random.default_rng(1100 + rep).choice(up, len(up) // 2, replace=False))
            m = np.array([p in half for p in qplayer])
            tot = 0
            for a in (m, ~m):
                b = max(cands, key=lambda c: per[c][a].mean())
                tot += per[b][~a].sum()
            out.append(tot / len(qplayer))
        return float(np.mean(out))
    res = {}
    for src in ('不過濾', 'E4 CNN', 'KataGo Human SL'):
        cands = [c for c in per if c[0] == src]
        res[src] = cv(cands)
        bw = max(cands, key=lambda c: per[c].mean())
        print('%-16s 交叉驗證 %.4f | 1/2/3/5 盤（最佳 w_r=%s）%s' % (
            src, res[src], bw[1], ' '.join('%.3f' % per[bw][qn == n].mean() for n in (1, 2, 3, 5))), flush=True)
    gain = res['KataGo Human SL'] - res['E4 CNN']
    go = gain >= 0.02
    json.dump({'cv': res, 'kg_minus_cnn': gain, 'go': go}, open('logs/d_check.json', 'w'), ensure_ascii=False, indent=1)
    print('KataGo − CNN = %+.4f → %s' % (gain, '跑 D' if go else '跳過 D'), flush=True)
    if go:
        open('logs/d_go', 'w').write('%.4f\n' % gain)
    kg_w = max([c for c in per if c[0] == 'KataGo Human SL'], key=lambda c: per[c].mean())[1]
    return {'cv': res, 'kg_minus_cnn': gain, 'kg_best_w': kg_w, 'ens': ens, 'w_e': w_e}


if __name__ == '__main__':
    main()

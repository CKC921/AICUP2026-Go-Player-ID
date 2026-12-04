"""主幹特徵認人：第二輪 CPU 檢查（和 trunk_id_check.py 同一個 holdout 模擬：400 人候選池、200 人出題、4 seed）。

1. 單獨分數：ArcFace（A3+A4+A6+A7+A8）、主幹特徵 lda-16/32/48/64/96（各自有無 CSLS）
2. 疊在現行組合上：棋力過濾分別用 CNN（E4）和 KataGo（kg3 做法校正模型），
   過濾權重 w_r 和主幹特徵權重 w_t 一起用交叉驗證（按玩家分兩半，5 次）挑；權重範圍放寬到 64
3. 「轉換也用交叉驗證挑」的分數（5 個 lda 維度 × 權重一起挑），避免同一批 holdout 挑轉換的樂觀偏差
  python trunk_id_check2.py      → logs/trunk_id_check2.json、logs/pipe_trunk_id_check2.log
"""
import json
import os

import numpy as np
import pandas as pd

import player_fp2 as F
from emb_cv import csls, load_set, topk
from kg_fusion import Fusion
from kg_predict5 import load_target
from trunk_id_check import Transform

WT = (0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
WR = (0.1, 0.2, 0.4, 0.8, 1.2, 1.6, 2.4, 3.2)
DIMS = (16, 32, 48, 64, 96)


def main():
    tz = np.load(os.environ.get('TRUNK_NPZ', 'logs/kg_trunk.npz'), allow_pickle=True)
    T = dict(zip(tz['ids'], tz['feat'][:, :384].astype(np.float32)))
    tr = pd.read_csv('rank-packed/kg_train_games.csv'); tr = tr[tr['key'].isin(T)]
    Xtr = np.stack([T[k] for k in tr['key']]); ytr = tr['player_id'].values
    h = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])
    h = h[h['key'].isin(T)]
    groups = {p: list(g['key']) for p, g in h.groupby('player_id')}
    color = dict(zip(h['key'], h['color']))
    p20 = sorted(p for p, ks in groups.items() if len(ks) >= 20)
    sims = []
    for seed in range(4):
        rng = np.random.default_rng(1000 + seed)
        cand, qs = {}, []
        for p, ks in sorted(groups.items()):
            ks = list(rng.permutation(ks))
            cand[p] = ks[:10]
            if p in p20:
                n = (1, 2, 3, 5)[(p20.index(p) + seed) % 4]
                qs.append((p, n, ks[10:10 + n]))
        sims.append((cand, qs))
    qplayer = np.concatenate([[p for p, _, _ in qs] for _, qs in sims])
    qn = np.concatenate([[n for _, n, _ in qs] for _, qs in sims])
    up = np.unique(qplayer)
    halves = []
    for rep in range(5):
        half = set(np.random.default_rng(1200 + rep).choice(up, len(up) // 2, replace=False))
        halves.append(np.array([p in half for p in qplayer]))

    def cv(per, cands):
        out = []
        for m in halves:
            tot = 0
            for a in (m, ~m):
                b = max(cands, key=lambda c: per[c][a].mean())
                tot += per[b][~a].sum()
            out.append(tot / len(qplayer))
        return float(np.mean(out))

    def by_n(sc):
        return ' '.join('%.3f' % sc[qn == n].mean() for n in (1, 2, 3, 5))

    res = {'alone': {}}
    # 主幹特徵矩陣
    tmats = {}
    for dim in DIMS:
        tf = Transform('lda', dim).fit(Xtr, ytr)
        out = []
        for cand, qs in sims:
            players = sorted(cand)
            nv = lambda ks: (lambda v: v / (np.linalg.norm(v) + 1e-9))(tf(np.stack([T[k] for k in ks])).mean(0))
            Pm = np.stack([nv(cand[p]) for p in players])
            out.append((np.stack([Pm @ nv(q) for _, _, q in qs]), Pm @ Pm.T))
        tmats[dim] = out
    # 指紋 / ArcFace / 棋力過濾的分數矩陣（線性可加，分開算）
    d = F.load()
    gid = dict(zip(d['key'], d['moves']))
    ens = '+'.join(open('logs/emb_best.txt').read().split())
    k2e = load_set(ens)
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    vr = np.where(meta['player_id'].isin(valp).values)[0]
    cnn = dict(zip(meta['key'].values[vr], np.load('runs/E4_hd/val_logp.npy')))
    Xk, yk = load_target(['logs/kg_train8k.npz'], ['rank-packed/kg_train_games.csv'])
    fm = Fusion(use_cnn=False).fit(Xk, np.zeros((len(yk), 0)), yk)
    hX, _ = load_target(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                        ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    hk = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])['key'].values
    kg = dict(zip(hk, fm.game_logp(hX, np.zeros((len(hX), 0)))))
    for k in h['key']:
        F.EMB[gid[k]] = k2e[k]
    F.ensure_patterns([gid[k] for k in h['key']], d['color'].tolist())
    to2 = lambda ks: {'B': [gid[k] for k in ks if color[k] == 'B'], 'W': [gid[k] for k in ks if color[k] == 'W']}

    def mats(cfg_text, table=None):
        if table is not None:
            F.RANKLP.clear()
            for k in h['key']:
                F.RANKLP[gid[k]] = table[k]
        cfg = F.parse_cfg(cfg_text)
        out = []
        for cand, qs in sims:
            c2 = {p: to2(ks) for p, ks in cand.items()}
            q2 = [(p, n, to2(ks)) for p, n, ks in qs]
            fams, players, S, truth = F.score_matrix(cfg, c2, q2)
            C = np.stack([sum(w * f.score(c2[p]) for f, w in fams) for p in players])
            out.append((S, C, truth))
        return out
    fp = mats('h20i:1,p5i:2,mi:4')
    em = mats('e:1')
    rc = mats('r5:1', cnn)
    rk = mats('r5:1', kg)
    truth = [t for _, _, t in fp]

    def score(parts, use_csls=True):
        sc = []
        for j in range(len(sims)):
            S = sum(w * p[j][0] for p, w in parts); C = sum(w * p[j][1] for p, w in parts)
            sc.append(topk(csls(S, C) if use_csls else S, truth[j]))
        return np.concatenate(sc)
    tm = {dim: [(S, C, None) for S, C in tmats[dim]] for dim in DIMS}
    for name, parts in [('ArcFace %s' % ens, [(em, 1)]), ('指紋 h20i:1,p5i:2,mi:4', [(fp, 1)])] + \
                       [('主幹特徵 lda-%d' % dim, [(tm[dim], 1)]) for dim in DIMS]:
        a, b = score(parts, False), score(parts, True)
        res['alone'][name] = {'raw': float(a.mean()), 'csls': float(b.mean())}
        print('單獨 %-34s %.4f（CSLS %.4f）| 1/2/3/5 盤 %s' % (name, a.mean(), b.mean(), by_n(b)), flush=True)
    a = score([(em, 1), (tm[64], 1)])
    print('ArcFace + lda-64（各 1，CSLS）%.4f' % a.mean(), flush=True)
    for fname, rm in (('CNN', rc), ('KataGo', rk)):
        per = {}
        for wr in WR:
            for dim in DIMS:
                for wt in WT:
                    if wt == 0 and dim != DIMS[0]:
                        continue
                    per[(wr, dim, wt)] = score([(fp, 1), (em, 20), (rm, wr), (tm[dim], wt)])
        base = cv(per, [c for c in per if c[2] == 0])
        r = {'base_cv': base}
        print('\n過濾 %s：現行組合（w_r 交叉驗證）%.4f' % (fname, base), flush=True)
        for dim in DIMS:
            c = cv(per, [k for k in per if k[2] == 0 or k[1] == dim])
            bk = max([k for k in per if k[1] == dim], key=lambda k: per[k].mean())
            r['lda-%d' % dim] = {'cv': c, 'gain': c - base, 'best': list(bk)}
            print('  + lda-%-3d 交叉驗證 %.4f（%+.4f）| 全體最佳 w_r=%s w_t=%s %.4f | 1/2/3/5 盤 %s' % (
                dim, c, c - base, bk[0], bk[2], per[bk].mean(), by_n(per[bk])), flush=True)
        c = cv(per, list(per))
        r['dim_by_cv'] = {'cv': c, 'gain': c - base}
        print('  轉換維度也用交叉驗證挑：%.4f（%+.4f）' % (c, c - base), flush=True)
        res[fname] = r
    json.dump(res, open(os.environ.get('TRUNK_ID_OUT', 'logs/trunk_id_check2.json'), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

"""共用：H2d64 認人模型的嵌入函式與 7,607 位訓練玩家代表向量（rank_trainoverlap.py 同一套做法）。"""
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

from trunk_head import AttnHead, load_moves

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def build():
    torch.set_num_threads(4)
    a = json.load(open('runs-trunk/H2d64_256_args.json'))
    model = AttnHead(d=a.get('d', 256)).to(DEV)
    model.load_state_dict(torch.load('runs-trunk/H2d64_256_best.pth', map_location=DEV)); model.eval()
    feats, cols = [], []
    for n in ('', '2', '3', '4'):
        z = np.load('logs/kg_trunk_trainpl%s.npz' % n, allow_pickle=True)
        g = pd.read_csv('rank-packed/kg_trunk_trainpl%s_games.csv' % n).set_index('key')
        feats.append(z['feat'][:, :384].astype(np.float32)); cols.append(g.loc[list(z['ids']), 'color'].values)
    F_, C_ = np.concatenate(feats), np.concatenate(cols)
    cmean = {c: torch.from_numpy(F_[C_ == c].mean(0)) for c in 'BW'}
    sh = sorted(glob.glob('logs/trunk_moves_trainpl/shard_*.npz'))[:20]
    samp = np.concatenate([np.load(f, allow_pickle=True)['vecs'][::10] for f in sh]).astype(np.float32)
    msd = torch.from_numpy(samp.std(0) + 1e-6)

    @torch.no_grad()
    def embed(keys, colors, dirs, bs=256, mm=None):
        MV, MI = load_moves(dirs, keys, 0, mm)
        E = np.full((len(keys), 128), np.nan, np.float32)
        ok = [i for i, k in enumerate(keys) if k in MI and MI[k][1] > MI[k][0]]
        for s in range(0, len(ok), bs):
            rows = ok[s:s + bs]
            Lm = min(256, max(MI[keys[r]][1] - MI[keys[r]][0] for r in rows))
            x = torch.zeros(len(rows), Lm, 384); m = torch.zeros(len(rows), Lm, dtype=torch.bool)
            for j, r in enumerate(rows):
                p0, p1 = MI[keys[r]]
                sel = np.linspace(0, p1 - p0 - 1, Lm).astype(int) if p1 - p0 > Lm else np.arange(p1 - p0)
                x[j, :len(sel)] = (torch.from_numpy(MV[p0 + sel].astype(np.float32)) - cmean[colors[r]]) / msd
                m[j, :len(sel)] = True
            E[rows] = model(x.to(DEV), m.to(DEV)).float().cpu().numpy()
        return E
    cache = 'logs/trunk_reps_H2d64.npz'
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True); rp, R = z['players'], z['reps']
    else:
        tr = pd.concat([pd.read_csv('rank-packed/kg_trunk_trainpl_games.csv'), pd.read_csv('rank-packed/kg_trunk_trainpl2_games.csv')])
        Etr = embed(list(tr['key']), list(tr['color']), ['logs/trunk_moves_trainpl', 'logs/trunk_moves_trainpl2'],
                    mm='logs/trunk_moves_cache_reps.npy')
        os.remove('logs/trunk_moves_cache_reps.npy')
        ok = np.isfinite(Etr).all(1); tr = tr[ok].reset_index(drop=True); Etr = unit(Etr[ok])
        reps = tr.assign(i=np.arange(len(tr))).groupby('player_id')['i'].apply(list)
        rp = np.array(reps.index); R = unit(np.stack([Etr[ix].mean(0) for ix in reps.values]))
        np.savez(cache, players=rp, reps=R)
    return embed, rp, R

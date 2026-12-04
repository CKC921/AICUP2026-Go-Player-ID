"""共用：HL 系列（TRUNK_LOCAL，全域 + 落子點 768 維）認人模型的嵌入函式。
每色平均同 trunk_head 訓練（四批的每盤特徵 + 落子點每盤平均）；每手標準差用訓練分片抽樣（全域、落子點各自算）。
  from hl_embed import build_hl; embed = build_hl('HL64'); E = embed(keys, colors, ['logs/trunk_moves_origsim'])
驗證：python hl_embed.py → 混合 holdout 和 trunk_head 輸出比較（餘弦中位數）
"""
import glob
import json
import os

os.environ['TRUNK_LOCAL'] = '1'
import numpy as np
import pandas as pd
import torch

from trunk_head import AttnHead, load_moves_any, local_color_mean

DEV = 'cuda' if torch.cuda.is_available() and os.environ.get('HL_EMBED_CPU') != '1' else 'cpu'
SETS = [('logs/kg_trunk_trainpl%s.npz' % n, 'rank-packed/kg_trunk_trainpl%s_games.csv' % n) for n in ('', '2', '3', '4')]


def build_hl(tag='HL64', nsets=4):
    a = json.load(open('runs-trunk/%s_args.json' % tag))
    sets = SETS[:nsets] if nsets <= 4 else SETS + [('logs/kg_trunk_trainpl5.npz', 'rank-packed/kg_trunk_trainpl5_games.csv')]
    feats, rows = {}, []
    for npz, csv in sets:
        z = np.load(npz, allow_pickle=True); feats.update(zip(z['ids'], z['feat'][:, :384].astype(np.float32))); rows.append(pd.read_csv(csv))
    g = pd.concat(rows, ignore_index=True); g = g[g['key'].isin(feats)].drop_duplicates('key')
    X = np.stack([feats[k] for k in g['key']]); col = g['color'].values
    lm = local_color_mean([s for s, _ in sets], [c for _, c in sets])
    mmu = {c: torch.from_numpy(np.concatenate([X[col == c].mean(0), lm[c]])) for c in 'BW'}
    sd = []
    for d in ('logs/trunk_moves_trainpl', 'logs/trunk_moves_trainpl_loc'):
        sh = sorted(glob.glob(d + '/shard_*.npz'))[:20]
        sd.append(np.concatenate([np.load(f, allow_pickle=True)['vecs'][::10] for f in sh]).astype(np.float32).std(0))
    msd = torch.from_numpy(np.concatenate(sd) + 1e-6)
    model = AttnHead(din=768, d=a.get('d', 256)).to(DEV)
    model.load_state_dict(torch.load('runs-trunk/%s_best.pth' % tag, map_location=DEV)); model.eval()

    @torch.no_grad()
    def embed(keys, colors, dirs, bs=256, mm=None, chunk=0):
        if chunk and len(keys) > chunk:      # 分批（大量棋局時用 memmap 暫存，避免 RAM 不足）
            return np.concatenate([embed(keys[s:s + chunk], colors[s:s + chunk], dirs, bs, mm) for s in range(0, len(keys), chunk)])
        MV, MI = load_moves_any(dirs, keys, 0, mm)
        E = np.full((len(keys), 128), np.nan, np.float32)
        ok = [i for i, k in enumerate(keys) if k in MI and MI[k][1] > MI[k][0]]
        for s in range(0, len(ok), bs):
            rr = ok[s:s + bs]
            Lm = min(256, max(MI[keys[r]][1] - MI[keys[r]][0] for r in rr))
            x = torch.zeros(len(rr), Lm, 768); m = torch.zeros(len(rr), Lm, dtype=torch.bool)
            for j, r in enumerate(rr):
                p0, p1 = MI[keys[r]]
                sel = np.linspace(0, p1 - p0 - 1, Lm).astype(int) if p1 - p0 > Lm else np.arange(p1 - p0)
                x[j, :len(sel)] = (torch.from_numpy(MV[p0 + sel].astype(np.float32)) - mmu[colors[r]]) / msd
                m[j, :len(sel)] = True
            E[rr] = model(x.to(DEV), m.to(DEV)).float().cpu().numpy()
        if mm:
            del MV
            os.remove(mm)
        return E
    return embed


if __name__ == '__main__':
    hm = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv').iloc[:1500]
    E = build_hl('HL64')(list(hm['key']), list(hm['color']), ['logs/trunk_moves_holdout_mixed'])
    z = np.load('logs/trunk_head_HL64_hm.npz', allow_pickle=True); R = dict(zip(z['ids'], z['emb']))
    c = np.array([np.dot(e, R[k]) / (np.linalg.norm(e) * np.linalg.norm(R[k]) + 1e-9) for k, e in zip(hm['key'], E) if np.isfinite(e).all()])
    print('混合 holdout %d 盤：和 trunk_head 輸出的餘弦 中位數 %.4f、5%% 分位 %.4f、最小 %.4f' % (len(c), np.median(c), np.percentile(c, 5), c.min()))

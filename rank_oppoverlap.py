"""競賽二：對手是不是訓練資料裡的玩家？（單盤比對，只做檢查）
正對照 = 訓練玩家第 5 批單盤（目標那一方）；負對照 = holdout 玩家單盤；檢查 = holdout 對手、測試題對手。
比例估計 f = (最高−第二高 的平均 − 負對照) / (正對照 − 負對照)。
（以下為 rank_trainoverlap.py 的說明）

認人模型 = 競賽一的 H2d64（attention head，主幹特徵每手向量；runs-trunk/H2d64_256_best.pth，訓練用第 1–4 批）。
代表向量：7,607 位訓練玩家（排除 400 位 holdout）第 1、2 批的棋局（每人約 12 盤）→ 各盤向量平均、normalize。
題目向量：該題各盤向量平均、normalize；對所有代表向量取餘弦，記最高相似度與「最高 − 第二高」。
  測試題：競賽二 public / private 800 題
  負對照：holdout 玩家（不在代表向量裡）同樣 5/10/15/20 盤的題目
  正對照：訓練玩家第 5 批的棋局（H2d64 沒看過這些棋，但人在代表向量裡），同執色 5 盤一題 → 同人時的相似度與配對準確率
  python rank_trainoverlap.py   → logs/rank_trainoverlap.json
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

from kg_fusion_n import questions
from trunk_head import AttnHead, load_moves

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def main():
    torch.set_num_threads(4)
    a = json.load(open('runs-trunk/H2d64_256_args.json'))
    model = AttnHead(d=a.get('d', 256)).to(DEV)
    model.load_state_dict(torch.load('runs-trunk/H2d64_256_best.pth', map_location=DEV)); model.eval()
    # 正規化參數（和 trunk_head 訓練時一樣：每盤執色平均、每手向量標準差；用第 1–4 批重算）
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
    unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
    # 代表向量
    tr = pd.concat([pd.read_csv('rank-packed/kg_trunk_trainpl_games.csv'), pd.read_csv('rank-packed/kg_trunk_trainpl2_games.csv')])
    Etr = embed(list(tr['key']), list(tr['color']), ['logs/trunk_moves_trainpl', 'logs/trunk_moves_trainpl2'], mm='logs/trunk_moves_cache_overlap.npy')
    os.remove('logs/trunk_moves_cache_overlap.npy')
    okr = np.isfinite(Etr).all(1)
    tr = tr[okr].reset_index(drop=True); Etr = unit(Etr[okr])
    reps = tr.assign(i=np.arange(len(tr))).groupby('player_id')['i'].apply(list)
    rp = np.array(reps.index); R = unit(np.stack([Etr[ix].mean(0) for ix in reps.values]))
    print('代表向量：%d 位訓練玩家（%d 盤）' % (len(rp), len(tr)), flush=True)

    def score(Q):
        S = unit(Q) @ R.T
        o = np.sort(S, 1)
        return o[:, -1], o[:, -1] - o[:, -2], S.argmax(1)
    res = {}

    def single(keys, colors, dirs):
        E = embed(keys, colors, dirs)
        ok = np.isfinite(E).all(1)
        t1, gap, arg = score(E[ok])
        return t1, gap, arg, np.array(keys)[ok]
    b5 = pd.read_csv('rank-packed/kg_trunk_trainpl5_games.csv'); b5 = b5[b5['player_id'].isin(set(rp))]
    b5 = b5.iloc[np.random.default_rng(0).permutation(len(b5))[:3000]]
    p1, pg, parg, pk = single(list(b5['key']), list(b5['color']), ['logs/trunk_moves_trainpl5'])
    pacc = float((rp[parg] == b5.set_index('key').loc[pk, 'player_id'].values).mean())
    h = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')]).reset_index(drop=True)
    n1, ng, _, _ = single(list(h['key']), list(h['color']), ['logs/trunk_moves_holdout_mixed', 'logs/trunk_moves_holdout_rest'])
    o1, og, _, _ = single(list(h['key']), ['W' if c == 'B' else 'B' for c in h['color']], ['logs/trunk_moves_holdout_opp'])
    tk, tc = [], []
    for sp in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{sp}.csv', dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                tk.append('%s#%d' % (r['question_id'], i)); tc.append('W' if r['color_%d' % i] == 'B' else 'B')
    t1, tg, _, tkk = single(tk, tc, ['logs/trunk_moves_ranktest_opp'])
    tsp = np.array([k.startswith('pub_') for k in tkk])
    print('\n=== 單盤：最高相似度 / 最高 − 第二高（對 7,607 位訓練玩家代表向量）===', flush=True)
    f = lambda gx: (gx.mean() - ng.mean()) / max(pg.mean() - ng.mean(), 1e-9)
    for name, a1, ag in (('正對照（訓練玩家新棋）', p1, pg), ('負對照（holdout 玩家）', n1, ng), ('holdout 的對手', o1, og),
                         ('測試題的對手（全部）', t1, tg), ('測試題的對手 public', t1[tsp], tg[tsp]), ('測試題的對手 private', t1[~tsp], tg[~tsp])):
        print('  %-22s %6d 盤｜最高 %.3f｜最高 − 第二高 %.4f｜估計是訓練玩家的比例 %.2f' % (name, len(a1), a1.mean(), ag.mean(), f(ag)), flush=True)
        res[name] = {'n': int(len(a1)), 'top1': float(a1.mean()), 'gap': float(ag.mean()), 'frac': float(f(ag))}
    print('正對照單盤配對準確率（最像 = 本人）：%.3f' % pacc, flush=True)
    res['pos_acc'] = pacc
    json.dump(res, open('logs/rank_oppoverlap.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

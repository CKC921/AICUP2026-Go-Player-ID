"""競賽二：測試題的玩家是否也出現在訓練資料裡（同一位玩家、不同棋局）？只做檢查，不做提交檔。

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
    # 測試題
    tq = []
    for sp in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{sp}.csv', dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            tq.append((sp, int(r['num_games']), ['%s#%d' % (r['question_id'], i) for i in range(1, int(r['num_games']) + 1)], r['color_1']))
    keys = [k for _, _, ks, _ in tq for k in ks]; colors = [c for _, n, _, c in tq for _ in range(n)]
    Et = unit(embed(keys, colors, ['logs/trunk_moves_ranktest'])); pos = {k: i for i, k in enumerate(keys)}
    Qt = np.stack([Et[[pos[k] for k in ks]].mean(0) for _, _, ks, _ in tq])
    t1, gap, _ = score(Qt); tn = np.array([n for _, n, _, _ in tq]); tsp = np.array([s for s, _, _, _ in tq])
    # 負對照：holdout
    h = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')]).reset_index(drop=True)
    Eh = unit(embed(list(h['key']), list(h['color']), ['logs/trunk_moves_holdout_mixed', 'logs/trunk_moves_holdout_rest']))
    groups = {}
    for i, (p, c) in enumerate(zip(h['player_id'], h['color'])):
        groups.setdefault((p, c), []).append(i)
    hq = questions(groups)
    Qh = np.stack([Eh[i].mean(0) for _, _, i in hq]); hn = np.array([n for _, n, _ in hq])
    h1, hgap, _ = score(Qh)
    # 正對照：第 5 批（同執色 5 盤一題）
    b5 = pd.read_csv('rank-packed/kg_trunk_trainpl5_games.csv')
    b5 = b5[b5['player_id'].isin(set(rp))]
    pq = [(p, list(g['key'][:5]), c) for (p, c), g in b5.groupby(['player_id', 'color']) if len(g) >= 5]
    rng = np.random.default_rng(0); pq = [pq[i] for i in rng.permutation(len(pq))[:800]]
    k5 = [k for _, ks, _ in pq for k in ks]; c5 = [c for _, ks, c in pq for _ in ks]
    E5 = unit(embed(k5, c5, ['logs/trunk_moves_trainpl5'])); p5 = {k: i for i, k in enumerate(k5)}
    Qp = np.stack([E5[[p5[k] for k in ks]].mean(0) for _, ks, _ in pq])
    pp1, pgap, parg = score(Qp)
    pacc = float((rp[parg] == np.array([p for p, _, _ in pq])).mean())
    print('\n=== 最高相似度（題目 vs 7,607 位訓練玩家代表向量）===', flush=True)
    print('%-28s %6s %8s %8s %8s %10s' % ('', '題數', '平均', '中位數', '90% 分位', '最高−第二高'))
    show = lambda name, a, g_: print('%-28s %6d %8.3f %8.3f %8.3f %10.4f' % (name, len(a), a.mean(), np.median(a), np.percentile(a, 90), g_.mean()), flush=True)
    show('正對照（訓練玩家新棋，5 盤）', pp1, pgap)
    show('負對照（holdout，5 盤）', h1[hn == 5], hgap[hn == 5])
    show('測試題（5 盤）', t1[tn == 5], gap[tn == 5])
    for n in (10, 15, 20):
        show('負對照（holdout，%d 盤）' % n, h1[hn == n], hgap[hn == n])
        show('測試題（%d 盤）' % n, t1[tn == n], gap[tn == n])
    for sp in ('public', 'private'):
        show('測試題 %s（全部）' % sp, t1[tsp == sp], gap[tsp == sp])
    print('正對照的配對準確率（最像的訓練玩家 = 本人）：%.3f' % pacc, flush=True)
    # 混合比例估計（5 盤）：門檻 = 負對照的 95% 分位
    th = np.percentile(h1[hn == 5], 95)
    fpr = 0.05; tpr = float((pp1 >= th).mean()); rt = float((t1[tn == 5] >= th).mean())
    f = max(0.0, (rt - fpr) / max(tpr - fpr, 1e-6))
    prec = float((rp[parg] == np.array([p for p, _, _ in pq]))[pp1 >= th].mean()) if (pp1 >= th).any() else float('nan')
    print('門檻（負對照 95%% 分位）%.3f：正對照超過 %.3f、測試題（5 盤）超過 %.3f → 估計測試題來自訓練玩家的比例約 %.2f；超過門檻的正對照配對準確率 %.3f' % (
        th, tpr, rt, f, prec), flush=True)
    res = {'pos_top1_mean': float(pp1.mean()), 'neg5_top1_mean': float(h1[hn == 5].mean()), 'test5_top1_mean': float(t1[tn == 5].mean()),
           'pos_acc': pacc, 'threshold': float(th), 'tpr': tpr, 'test_rate': rt, 'est_fraction': f, 'precision_above': prec}
    json.dump(res, open('logs/rank_trainoverlap.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

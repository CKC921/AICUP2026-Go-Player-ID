"""競賽二：看每一手主幹向量、猜等級的 attention head（只用目標玩家落子；主幹特徵本來就只抽目標落子）。

訓練資料：(b) + 第二批訓練玩家（約 8.8 萬盤，已排除 400 位 holdout），每手向量先減該盤執色的平均、再標準化。
架構：同 trunk_head.AttnHead（投影 → attention + 平均 + 標準差 pooling），輸出 10 個等級的 logits。
挑 epoch：10% 驗證玩家，同一玩家同執色每 5 盤一題、log 機率平均 × 4 → 期望分數決策，用比賽計分（中 1、差一級 1/e）。
輸出（最佳 epoch）：logs/rank_head_<tag>_holdout.npz（holdout 6,000 盤每盤 log 機率）；
  有 logs/trunk_moves_ranktest 時另出 logs/rank_head_<tag>_test.npz（競賽二測試題）
  python trunk_rank_head.py --tag R1 --device cuda
  python trunk_rank_head.py --tag tinyR --device cpu --tiny
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from rank_v2 import expected_score_decision, rank_score
from trunk_head import LOCAL, AttnHead, load_moves, load_moves_any, local_color_mean

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
SETS = [('logs/kg_trunk_trainpl.npz', 'rank-packed/kg_trunk_trainpl_games.csv', 'logs/trunk_moves_trainpl'),
        ('logs/kg_trunk_trainpl2.npz', 'rank-packed/kg_trunk_trainpl2_games.csv', 'logs/trunk_moves_trainpl2')]


class RankHead(AttnHead):
    def __init__(self, d=256, p=0.1, din=384):
        super().__init__(din=din, d=d, dout=10, p=p)

    def forward(self, x, mask):
        h = self.proj(x)
        m = mask.float()[..., None]
        s = self.score(h).squeeze(-1).masked_fill(~mask, -1e4)
        a = torch.softmax(s, 1)[..., None]
        n = m.sum(1).clamp(min=1)
        mean = (h * m).sum(1) / n
        std = (((h - mean[:, None]) ** 2 * m).sum(1) / n).clamp(min=1e-6).sqrt()
        return self.out(torch.cat([(a * h).sum(1), mean, std], 1))      # logits（不 normalize）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--moves', type=int, default=96)
    ap.add_argument('--d', type=int, default=256)
    ap.add_argument('--ls', type=float, default=0.1, help='label smoothing')
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--memmap', action='store_true')
    ap.add_argument('--sets', type=int, default=2, help='用前幾批訓練玩家（2 = (b) + 第二批；3、4 = 加第三、四批）')
    ap.add_argument('--infer', action='store_true', help='不訓練：載入 runs-trunk/<tag>_best.pth 只輸出 log 機率（測試題抽完後用）')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    global SETS
    for n in range(3, args.sets + 1):
        if os.path.exists('logs/done_trunk_trainpl%d' % n):
            SETS = SETS + [('logs/kg_trunk_trainpl%d.npz' % n, 'rank-packed/kg_trunk_trainpl%d_games.csv' % n, 'logs/trunk_moves_trainpl%d' % n)]
    print('訓練資料：%d 批' % len(SETS), flush=True)
    dev = torch.device(args.device)
    os.makedirs('runs-trunk', exist_ok=True)
    feats, rows = {}, []
    for npz, csv, _ in SETS:
        z = np.load(npz, allow_pickle=True)
        feats.update(zip(z['ids'], z['feat'][:, :384].astype(np.float32)))
        rows.append(pd.read_csv(csv))
    g = pd.concat(rows, ignore_index=True)
    g = g[g['key'].isin(feats)].drop_duplicates('key').reset_index(drop=True)
    if os.environ.get('RANK_EXCLUDE'):          # 排除指定玩家（例如依玩家抽樣模擬題的玩家），避免評估時洩漏
        ex = set(pd.read_csv(os.environ['RANK_EXCLUDE'])['player_id'])
        g = g[~g['player_id'].isin(ex)].reset_index(drop=True)
        print('排除 %d 位玩家後剩 %d 盤' % (len(ex), len(g)), flush=True)
    if args.tiny:
        keep = sorted(g['player_id'].unique())[:int(os.environ.get('TINY_N', 1500))]
        g = g[g['player_id'].isin(keep)].reset_index(drop=True)
        args.epochs = min(args.epochs, 3)
    col = g['color'].values
    X = np.stack([feats[k] for k in g['key']])
    cmean = {c: torch.from_numpy(X[col == c].mean(0)) for c in 'BW'}
    if LOCAL:      # TRUNK_LOCAL=1：每手 768 維（全域 + 落子點），各自減黑白平均
        lm = local_color_mean([a for a, _, _ in SETS], [b for _, b, _ in SETS])
        cmean = {c: torch.cat([cmean[c], torch.from_numpy(lm[c])]) for c in 'BW'}
    MV, MI = load_moves_any([d for _, _, d in SETS], g['key'], 0, 'logs/trunk_moves_cache_%s.npy' % args.tag if args.memmap else None)
    keep = np.array([k in MI and MI[k][1] > MI[k][0] for k in g['key']])
    g, col = g[keep].reset_index(drop=True), col[keep]
    rng = np.random.default_rng(0)
    samp = MV[np.sort(rng.choice(len(MV), min(200000, len(MV)), replace=False))].astype(np.float32)
    msd = torch.from_numpy(samp.std(0) + 1e-6)
    y = g['rank'].map(LEVELS.index).values
    players = np.array(sorted(g['player_id'].unique()))
    valp = set(rng.choice(players, len(players) // 10, replace=False))
    isv = g['player_id'].isin(valp).values
    tr, va = np.where(~isv)[0], np.where(isv)[0]
    print('等級 head：訓練 %d 盤 / %d 人；驗證 %d 盤 / %d 人；每手向量 %d 手' % (
        len(tr), len(players) - len(valp), len(va), len(valp), len(MV)), flush=True)

    def batch_x(keys, colors, L, train):
        lens = [MI_[k][1] - MI_[k][0] for k in keys]
        Lm = max(1, min(max(lens), L))
        x = torch.zeros(len(keys), Lm, MV_.shape[1]); m = torch.zeros(len(keys), Lm, dtype=torch.bool)
        for i, k in enumerate(keys):
            a, b = MI_[k]
            n = b - a
            sel = np.sort(rng.choice(n, Lm, replace=False)) if n > Lm and train else \
                (np.linspace(0, n - 1, Lm).astype(int) if n > Lm else np.arange(n))
            v = (torch.from_numpy(MV_[a + sel].astype(np.float32)) - cmean[colors[i]]) / msd
            x[i, :len(sel)] = v; m[i, :len(sel)] = True
        return x.to(dev), m.to(dev)
    MV_, MI_ = MV, MI
    model = RankHead(d=args.d, din=MV.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = math.ceil(len(tr) / args.batch) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.1)
    keys = g['key'].values
    yt = torch.from_numpy(y)

    @torch.no_grad()
    def logp(kk, cc, bs=512):
        model.eval()
        out = [torch.log_softmax(model(*batch_x(kk[s:s + bs], cc[s:s + bs], 256, False)).float(), 1).cpu()
               for s in range(0, len(kk), bs)]
        model.train()
        return torch.cat(out).numpy()
    # 驗證題：同玩家同執色每 5 盤一題
    vq = []
    for (p, c), gi in pd.DataFrame({'p': g['player_id'].values[va], 'c': col[va], 'i': va}).groupby(['p', 'c'])['i']:
        gi = list(gi)
        vq += [gi[j:j + 5] for j in range(0, len(gi) - 4, 5)]
    best, best_ep, hist, t0 = -1, 0, [], time.time()
    for ep in range(0 if args.infer else args.epochs):
        perm = rng.permutation(len(tr)); ls = n = 0
        for s in range(0, len(tr), args.batch):
            idx = tr[perm[s:s + args.batch]]
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                out = model(*batch_x(keys[idx], col[idx], args.moves, True))
            loss = nn.functional.cross_entropy(out.float(), yt[idx].to(dev), label_smoothing=args.ls)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); ls += loss.item(); n += 1
        lp = logp(keys[va], col[va])
        pos = {r: i for i, r in enumerate(va)}
        g1 = rank_score(expected_score_decision(lp * 4), y[va]).mean()
        M = np.stack([lp[[pos[r] for r in q]].mean(0) for q in vq]); Y = np.array([y[q[0]] for q in vq])
        q5 = rank_score(expected_score_decision(M * 4), Y).mean()
        hist.append({'epoch': ep + 1, 'loss': ls / n, 'val_game': float(g1), 'val_q5': float(q5)})
        if q5 > best:
            best, best_ep = q5, ep + 1
            torch.save(model.state_dict(), f'runs-trunk/{args.tag}_best.pth')
        print('Epoch %d/%d loss %.3f | 驗證：單盤 %.4f、5 盤題 %.4f（最佳 %.4f @ %d）| %.1f 分' % (
            ep + 1, args.epochs, ls / n, g1, q5, best, best_ep, (time.time() - t0) / 60), flush=True)
    model.load_state_dict(torch.load(f'runs-trunk/{args.tag}_best.pth', map_location=dev))
    if not args.infer:
        pd.DataFrame(hist).to_csv(f'runs-trunk/{args.tag}_history.csv', index=False)
        json.dump({**vars(args), 'best_epoch': best_ep, 'best_val_q5': best}, open(f'runs-trunk/{args.tag}_args.json', 'w'), indent=1)
        print('用第 %d 個 epoch 的最佳模型（驗證 5 盤題 %.4f）' % (best_ep, best), flush=True)
    # 輸出：holdout 6,000 盤、競賽二測試題
    hold = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])
    outs = [('holdout', list(hold['key']), list(hold['color']), ['logs/trunk_moves_holdout_mixed', 'logs/trunk_moves_holdout_rest'])]
    if os.path.isdir('logs/trunk_moves_actsim') and os.path.exists('rank-packed/kg_actsim_games.csv'):
        ag = pd.read_csv('rank-packed/kg_actsim_games.csv')
        outs.append(('actsim', list(ag['key']), list(ag['color']), ['logs/trunk_moves_actsim']))
    if os.path.isdir('logs/trunk_moves_ranktest'):
        ids, cs = [], []
        for split in ('public', 'private'):
            t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
            for _, r in t.iterrows():
                for i in range(1, int(r['num_games']) + 1):
                    ids.append('%s#%d' % (r['question_id'], i)); cs.append(r['color_%d' % i])
        outs.append(('test', ids, cs, ['logs/trunk_moves_ranktest']))
    for suf, kk, cc, dirs in outs:
        MV_, MI_ = load_moves_any(dirs, kk)
        if len(MV_) == 0:
            print('跳過 %s（沒有每手向量）' % suf, flush=True); continue
        ok = [i for i, k in enumerate(kk) if k in MI_ and MI_[k][1] > MI_[k][0]]
        L = np.full((len(kk), 10), np.nan, np.float32)
        L[ok] = logp(np.array(kk)[ok], np.array(cc)[ok])
        out = os.environ.get('RANK_HEAD_OUT', 'logs') + '/rank_head_%s_%s.npz' % (args.tag, suf)
        np.savez(out, ids=np.array(kk, dtype=object), logp=L)
        print('輸出 %s（%d / %d 盤有每手向量）' % (out, len(ok), len(kk)), flush=True)
    if args.memmap:
        os.remove('logs/trunk_moves_cache_%s.npy' % args.tag)


if __name__ == '__main__':
    main()

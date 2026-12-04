"""競賽一：主幹特徵上的小型 ArcFace head（取代 / 搭配 LDA）。

資料：(b) 訓練玩家（7,607 人、45,448 盤、黑白都有；之後可加第二批），輸入一律先減黑、白各自的平均。
  mlp ：每盤平均 + 標準差（768 維）→ 標準化 → MLP（768→1024→128）→ normalize
  attn：每一手 384 維向量 → 投影 → attention pooling + 平均 + 標準差 pooling → 128 維 → normalize
訓練：ArcFace（s=30、m=0.2、margin 暖身 5 epoch）、AdamW、cosine lr、梯度裁剪 1.0。
  每個 epoch 用保留的 10% 玩家算「留一最近鄰是同一人」的準確率，存目前最佳的模型（塌縮或過擬合時也有最佳版本）。
輸出（最佳模型）：logs/trunk_head_<tag>_hm.npz（混合 holdout）、logs/trunk_head_<tag>_t2.npz（test2 兩池），欄位 ids、emb
  python trunk_head.py mlp  --tag H1 --device cuda
  python trunk_head.py attn --tag H2 --device cuda
  python trunk_head.py mlp  --tag tiny --device cpu --tiny     # 小規模測試
評估：python trunk_eval.py H1=logs/trunk_head_H1_hm.npz
"""
import argparse
import glob
import json
import math
import os, sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from emb_train import ArcFace

TRAIN_SETS = [('logs/kg_trunk_trainpl.npz', 'rank-packed/kg_trunk_trainpl_games.csv', 'logs/trunk_moves_trainpl')]
if os.path.exists('logs/done_trunk_trainpl2'):
    TRAIN_SETS.append(('logs/kg_trunk_trainpl2.npz', 'rank-packed/kg_trunk_trainpl2_games.csv', 'logs/trunk_moves_trainpl2'))
for _n in range(3, 20):
    if os.path.exists('logs/done_trunk_trainpl%d' % _n):
        TRAIN_SETS.append(('logs/kg_trunk_trainpl%d.npz' % _n, 'rank-packed/kg_trunk_trainpl%d_games.csv' % _n,
                           'logs/trunk_moves_trainpl%d' % _n))

if os.environ.get('TRUNK_MAXSETS'):     # 例：TRUNK_MAXSETS=4 只用前四批（和 H2d64 同資料）
    TRAIN_SETS = TRAIN_SETS[:int(os.environ['TRUNK_MAXSETS'])]

# TRUNK_NET=kata1：改讀 kata1 網路抽的主幹特徵（檔名 _k1，只有抽過的批次）
K1 = os.environ.get('TRUNK_NET') == 'kata1'
PSUF = os.environ.get('TRUNK_PSUF', '')      # 11/23 C13：例 _p6k → 讀另一個等級設定抽的向量（檔名 / 資料夾加這個後綴）
k1n = lambda p: p.replace('.npz', '_k1.npz') if K1 else (p.replace('.npz', PSUF + '.npz') if PSUF else p)
k1d = lambda d: d + '_k1' if K1 else d + PSUF
if K1 or PSUF:
    TRAIN_SETS = [(k1n(a), b, k1d(c)) for a, b, c in TRAIN_SETS if os.path.exists(k1n(a))]
if os.environ.get('TRUNK_LOCAL') == '1':      # 只用已經抽好落子點向量的批次
    TRAIN_SETS = [t for t in TRAIN_SETS if os.path.exists(t[0].replace('.npz', '_loc.npz'))]
if os.environ.get('TRUNK_PREV') == '1':       # 只用已經抽好「對手上一手位置」向量的批次
    TRAIN_SETS = [t for t in TRAIN_SETS if os.path.exists(t[0].replace('.npz', '_prv.npz'))]


def load_games(extra_sets=True):
    feats, rows = {}, []
    for npz, csv, _ in (TRAIN_SETS if extra_sets else TRAIN_SETS[:1]):
        z = np.load(npz, allow_pickle=True)
        feats.update(zip(z['ids'], z['feat'].astype(np.float32)))
        rows.append(pd.read_csv(csv))
    g = pd.concat(rows, ignore_index=True)
    g = g[g['key'].isin(feats)].drop_duplicates('key').reset_index(drop=True)
    return g, feats


def load_moves(dirs, keys, cap=0, memmap_path=None):
    """每手向量分片 → (vecs (M,384) float16, {key: (start, end)})。先算總手數再預先配置，記憶體高峰 = 資料本身。"""
    keys = set(keys)
    files = [f for d in dirs for f in sorted(glob.glob(os.path.join(d, 'shard_*.npz')))]
    plan, seen, total = [], set(), 0
    for f in files:
        z = np.load(f, allow_pickle=True)
        off = z['offsets']
        sel = []
        for i, k in enumerate(z['ids']):
            if k in keys and k not in seen:
                seen.add(k); sel.append((i, k)); total += min(off[i + 1] - off[i], cap) if cap else off[i + 1] - off[i]
        plan.append((f, sel))
    if memmap_path:      # 寫到磁碟上的 .npy，之後用 mmap 讀（RAM 只用到作業系統的快取，可回收）
        out = np.lib.format.open_memmap(memmap_path, mode='w+', dtype=np.float16, shape=(int(total), 384))
    else:
        out = np.empty((total, 384), np.float16)
    idx, n = {}, 0
    for f, sel in plan:
        if not sel:
            continue
        z = np.load(f, allow_pickle=True)
        off, v = z['offsets'], z['vecs']
        for i, k in sel:
            a, b = off[i], off[i + 1]
            rows = v[a:b] if not cap or b - a <= cap else v[a + np.linspace(0, b - a - 1, cap).astype(int)]
            out[n:n + len(rows)] = rows
            idx[k] = (n, n + len(rows))
            n += len(rows)
        del v
    if memmap_path:
        out.flush(); del out
        out = np.load(memmap_path, mmap_mode='r')
    return out, idx


LOCAL = os.environ.get('TRUNK_LOCAL') == '1'   # 1：每手輸入 = 全域平均（384）+ 落子點（384，*_loc 資料夾）= 768 維


PREV = os.environ.get('TRUNK_PREV') == '1'     # 1（且 LOCAL）：再串「對手上一手位置」的主幹向量（*_prv 資料夾）→ 1152 維


def load_moves_any(dirs, keys, cap=0, memmap_path=None):
    """LOCAL 時把全域平均和落子點（PREV 時再加對手上一手位置）每手向量依同一手對齊串接；否則同 load_moves。
    11/23：各部分依序讀進暫存、複製到合併陣列後立刻刪掉（磁碟峰值 = 合併陣列 + 一個部分）。"""
    if not LOCAL:
        return load_moves(dirs, keys, cap, memmap_path)
    sufs = ['', '_loc'] + (['_prv'] if PREV else [])
    W = 384 * len(sufs); out = idx = None; bad = set()
    for j, sf in enumerate(sufs):
        tmp = memmap_path and memmap_path.replace('.npy', '_p%d.npy' % j)
        M, I = load_moves([d + sf for d in dirs], keys, cap, tmp)
        if j == 0:
            total = sum(b - a for a, b in I.values())
            out = (np.lib.format.open_memmap(memmap_path, mode='w+', dtype=np.float16, shape=(int(total), W)) if memmap_path
                   else np.empty((total, W), np.float16))
            idx, n = {}, 0
            for k in I:      # 和舊版同順序（每手向量列的順序影響 msd 抽樣）
                a, b = I[k]; out[n:n + b - a, :384] = M[a:b]; idx[k] = (n, n + b - a); n += b - a
        else:
            for k, (p0, p1) in idx.items():
                if k not in I or I[k][1] - I[k][0] != p1 - p0:
                    bad.add(k); continue
                c, d = I[k]; out[p0:p1, 384 * j:384 * (j + 1)] = M[c:d]
        del M
        if tmp:
            os.remove(tmp)
    for k in bad:
        idx.pop(k, None)
    if memmap_path:
        out.flush(); del out
        out = np.load(memmap_path, mmap_mode='r')
    return out, idx


def local_color_mean(npz_paths, csvs, suf='_loc'):
    """落子點向量的每色平均（從 *_loc.npz 的每盤平均部分算；suf='_prv' 時用對手上一手位置）。"""
    X, C = [], []
    for npz, csv in zip(npz_paths, csvs):
        npz = npz.replace('_prv_x.npz', '.npz')
        if not os.path.exists(npz.replace('.npz', suf + '.npz')):
            continue
        z = np.load(npz.replace('.npz', suf + '.npz'), allow_pickle=True)
        col = pd.read_csv(csv).set_index('key')['color']
        keep = [i for i, k in enumerate(z['ids']) if k in col.index]
        X.append(z['feat'][keep, :384].astype(np.float32)); C.append(col.loc[z['ids'][keep]].values)
    X, C = np.concatenate(X), np.concatenate(C)
    return {c: X[C == c].mean(0) for c in 'BW'}


def cand_rows(sim, pool):
    """候選池微調用的額外類別：(key, player_id, color) 與每手向量資料夾。"""
    if sim is not None:
        from trunk_mixed_check import make_sims
        hm = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv')
        color = dict(zip(hm['key'], hm['color']))
        cand = make_sims(hm)[sim][0]
        rows = [(k, 'cand_%s' % p, color[k]) for p, ks in cand.items() for k in ks]
        return pd.DataFrame(rows, columns=['key', 'player_id', 'color']), k1d('logs/trunk_moves_holdout_mixed')
    c = pd.read_csv(f'tests/player_identification_candidates2_{pool}.csv', dtype=str, keep_default_na=False, usecols=['game_id', 'player_id', 'color'])
    return c.rename(columns={'game_id': 'key'}), k1d('logs/trunk_moves_test2pools')


class MLPHead(nn.Module):
    def __init__(self, din=768, hid=1024, dout=128, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(p), nn.Linear(hid, dout))

    def forward(self, x):
        return Fn.normalize(self.net(x), dim=1)


TX = int(os.environ.get('TRUNK_TX', 0))      # 11/23 C15：>0 時在每手投影後加幾層 TransformerEncoder（位置 = 整盤進度 0–63）


class AttnHead(nn.Module):
    def __init__(self, din=384, d=256, dout=128, p=0.1):   # d：head 大小（依資料量調整，用驗證玩家挑）
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(din, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d))
        self.score = nn.Linear(d, 1)
        self.out = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, dout))
        if TX:
            self.pos = nn.Embedding(64, d)
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=p, batch_first=True, norm_first=True, activation='gelu')
            self.enc = nn.TransformerEncoder(layer, TX, enable_nested_tensor=False)

    def forward(self, x, mask):           # x (B, L, din)，mask (B, L) True = 有這手
        h = self.proj(x)
        if TX:
            n = mask.sum(1, keepdim=True).clamp(min=1)
            ph = (torch.arange(h.shape[1], device=h.device)[None, :] * 64 // n).clamp(max=63)
            h = self.enc(h + self.pos(ph), src_key_padding_mask=~mask)
        m = mask.float()[..., None]
        s = self.score(h).squeeze(-1).masked_fill(~mask, -1e4)
        a = torch.softmax(s, 1)[..., None]
        n = m.sum(1).clamp(min=1)
        mean = (h * m).sum(1) / n
        std = (((h - mean[:, None]) ** 2 * m).sum(1) / n).clamp(min=1e-6).sqrt()
        return Fn.normalize(self.out(torch.cat([(a * h).sum(1), mean, std], 1)), dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['mlp', 'attn'])
    ap.add_argument('--tag', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--margin', type=float, default=0.2)
    ap.add_argument('--warmup', type=float, default=5)
    ap.add_argument('--moves', type=int, default=96, help='attn：訓練時每盤隨機取幾手')
    ap.add_argument('--cap', type=int, default=0, help='attn：讀入時每盤最多保留幾手（平均間隔），省記憶體')
    ap.add_argument('--memmap', action='store_true', help='attn：每手向量寫到磁碟 .npy 再用 mmap 讀（資料比 RAM 大時用）')
    ap.add_argument('--d', type=int, default=256, help='attn：head 大小')
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-extra', action='store_true', help='只用第一批 (b)，不用第二批')
    ap.add_argument('--cand-sim', type=int, default=None, help='候選池微調（模擬）：混合模擬第 S 個 seed 的候選棋局當額外類別')
    ap.add_argument('--cand-pool', default=None, choices=['public', 'private'], help='候選池微調（test2）：該池候選人當額外類別')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    os.makedirs('runs-trunk', exist_ok=True)
    g, feats = load_games(not args.no_extra)
    if args.tiny:
        keep = sorted(g['player_id'].unique())[:1500]
        g = g[g['player_id'].isin(keep)].reset_index(drop=True)
        args.epochs = min(args.epochs, 6)
    col = g['color'].values
    X = np.stack([feats[k] for k in g['key']])
    cmean = {c: X[col == c].mean(0) for c in 'BW'}           # 768 維（平均部分 + 標準差部分）
    Xc = X - np.stack([cmean[c] for c in col])
    mu, sd = Xc.mean(0), Xc.std(0) + 1e-6
    rng = np.random.default_rng(args.seed)
    players = np.array(sorted(g['player_id'].unique()))
    valp = set(rng.choice(players, int(len(players) * float(os.environ.get('TRUNK_VALFRAC', 0.1))), replace=False))   # 11/23 B13：可調驗證玩家比例（預設 10%）
    cdirs = []
    if args.cand_sim is not None or args.cand_pool:     # 候選人只進訓練（不進驗證玩家）；題目棋局完全不用
        cg, cdir = cand_rows(args.cand_sim, args.cand_pool)
        g = pd.concat([g, cg], ignore_index=True); col = g['color'].values; cdirs = [cdir]
        print('候選池微調：加入 %d 位候選人、%d 盤（%s）' % (cg['player_id'].nunique(), len(cg), cdir), flush=True)
    isv = g['player_id'].isin(valp).values
    tr, va = np.where(~isv)[0], np.where(isv)[0]
    uniq, y = np.unique(g['player_id'].values[tr], return_inverse=True)
    print('%s：訓練 %d 盤 / %d 人；驗證 %d 盤 / %d 人' % (args.mode, len(tr), len(uniq), len(va), len(valp)), flush=True)
    if args.mode == 'attn':
        dirs = [d for _, _, d in (TRAIN_SETS if not args.no_extra else TRAIN_SETS[:1])] + cdirs
        MV, MI = load_moves_any(dirs, g['key'], args.cap, 'logs/trunk_moves_cache_%s.npy' % args.tag if args.memmap else None)
        keep = np.array([k in MI for k in g['key']])
        tr, va = tr[keep[tr]], va[keep[va]]
        y = np.unique(g['player_id'].values[tr], return_inverse=True)[1]
        if LOCAL:
            sets = TRAIN_SETS if not args.no_extra else TRAIN_SETS[:1]
            lm = local_color_mean([a for a, _, _ in sets], [b for _, b, _ in sets])
            if PREV:
                lp = local_color_mean([a.replace('.npz', '_prv_x.npz') for a, _, _ in sets], [b for _, b, _ in sets], suf='_prv')
                mmu = (torch.from_numpy(np.concatenate([cmean['B'][:384], lm['B'], lp['B']])), torch.from_numpy(np.concatenate([cmean['W'][:384], lm['W'], lp['W']])))
            else:
                mmu = (torch.from_numpy(np.concatenate([cmean['B'][:384], lm['B']])), torch.from_numpy(np.concatenate([cmean['W'][:384], lm['W']])))
        else:
            mmu = torch.from_numpy(cmean['B'][:384]), torch.from_numpy(cmean['W'][:384])
        DIN = MV.shape[1]
        # 每手向量的標準化：先減該盤執色的平均，再用（中心化後）每手向量的整體標準差
        samp = MV[np.sort(rng.choice(len(MV), min(200000, len(MV)), replace=False))].astype(np.float32)
        msd = torch.from_numpy(samp.std(0) + 1e-6)
        print('每手向量 %d 手（%.1f GB）' % (len(MV), MV.nbytes / 1e9), flush=True)

        def batch_x(rows, L=None, train=True):
            B = len(rows)
            lens = [MI[g['key'][r]][1] - MI[g['key'][r]][0] for r in rows]
            Lm = min(max(lens), L or 10 ** 9)
            x = torch.zeros(B, Lm, DIN); m = torch.zeros(B, Lm, dtype=torch.bool)
            for i, r in enumerate(rows):
                a, b = MI[g['key'][r]]
                n = b - a
                sel = np.sort(rng.choice(n, Lm, replace=False)) if n > Lm and train else \
                    (np.linspace(0, n - 1, Lm).astype(int) if n > Lm else np.arange(n))
                v = torch.from_numpy(MV[a + sel].astype(np.float32))
                v = (v - (mmu[0] if col[r] == 'B' else mmu[1])) / msd
                x[i, :len(sel)] = v; m[i, :len(sel)] = True
            return x, m
        # ===== 快速路徑：原本的 fp16 每手向量（未標準化）排成固定形狀 [盤數, CAP, DIN]；GPU 放得下的放 GPU，其餘放 RAM =====
        assert args.cap and args.cap <= args.moves, '快速路徑需要 --cap ≤ --moves（每盤取全部已保留的手）'
        CAP = args.cap
        allrows = np.concatenate([tr, va])
        keys_ = g['key'].values
        ab = np.array([MI[keys_[r]] for r in allrows])
        LEN = ab[:, 1] - ab[:, 0]
        assert LEN.max() <= CAP
        qrng = np.random.default_rng(12345)        # 另用一個 rng，不動到訓練用的 rng
        per = CAP * DIN * 2
        free_gpu = torch.cuda.mem_get_info()[0] if dev.type == 'cuda' else 0
        NG = int(min(len(allrows), max(0, free_gpu - float(os.environ.get('FAST_GPU_RESERVE_GB', 4.0)) * 1e9) // per))   # 11/23：預設保留 4 GB（讓同時跑的抽取有空間）
        if os.environ.get('FAST_GPU_ROWS'): NG = min(NG, int(os.environ['FAST_GPU_ROWS']))
        NR = int(min(len(allrows) - NG, float(os.environ.get('FAST_RAM_GB', 4)) * 1e9 // per))   # RAM 放不下的部分 → 磁碟上的固定長度陣列
        ND = len(allrows) - NG - NR
        QG = torch.zeros((NG, CAP, DIN), dtype=torch.float16, device=dev)
        QC = torch.zeros((NR, CAP, DIN), dtype=torch.float16)
        DPATH = 'logs/fast_disk_%s.npy' % args.tag
        QD = np.lib.format.open_memmap(DPATH, mode='w+', dtype=np.float16, shape=(max(ND, 1), CAP, DIN)) if ND > 0 else None
        t_q = time.time()
        order = np.argsort(ab[:, 0])                  # 依磁碟位置依序讀
        for s0 in range(0, len(order), 4096):
            ii = order[s0:s0 + 4096]
            buf = np.zeros((len(ii), CAP, DIN), np.float16)
            for j, i in enumerate(ii):
                buf[j, :LEN[i]] = MV[ab[i, 0]:ab[i, 1]]
            bt = torch.from_numpy(buf)
            gi = ii < NG
            if gi.any(): QG[torch.from_numpy(ii[gi]).to(dev)] = bt[torch.from_numpy(gi)].to(dev)
            ci = (ii >= NG) & (ii < NG + NR)
            if ci.any(): QC[torch.from_numpy(ii[ci] - NG)] = bt[torch.from_numpy(ci)]
            di = ii >= NG + NR
            if di.any():
                for j in np.where(di)[0]: QD[ii[j] - NG - NR] = buf[j]
        if QD is not None: QD.flush()
        POS = np.full(len(g), -1, np.int64); POS[allrows] = np.arange(len(allrows))
        LEN_t = torch.from_numpy(LEN).to(dev)
        ISW = torch.from_numpy(np.array([col[r] != 'B' for r in allrows])).to(dev)
        MU2 = torch.stack([mmu[0], mmu[1]]).float().to(dev); SD = msd.float().to(dev)
        print('快速路徑：fp16 陣列 GPU %.1f GB + RAM %.1f GB + 磁碟 %.1f GB，排列 %.1f 分' % (NG * per / 1e9, NR * per / 1e9, ND * per / 1e9, (time.time() - t_q) / 60), flush=True)
        ar = torch.arange(CAP, device=dev)

        def batch_fast(rows):
            p = POS[np.asarray(rows)]
            pt = torch.from_numpy(p).to(dev)
            ln = LEN_t[pt]
            Lm = int(ln.max())
            raw = torch.empty((len(p), Lm, DIN), dtype=torch.float16, device=dev)
            gm = p < NG
            if gm.any(): raw[torch.from_numpy(gm).to(dev)] = QG[torch.from_numpy(p[gm]).to(dev), :Lm]
            cm = (p >= NG) & (p < NG + NR)
            if cm.any(): raw[torch.from_numpy(cm).to(dev)] = QC[torch.from_numpy(p[cm] - NG), :Lm].to(dev)
            dm = p >= NG + NR
            if dm.any():
                di_ = p[dm] - NG - NR; o = np.argsort(di_); blk = np.empty((len(di_), CAP, DIN), np.float16); blk[o] = QD[di_[o]]
                raw[torch.from_numpy(dm).to(dev)] = torch.from_numpy(blk[:, :Lm]).to(dev)
            m = ar[:Lm][None, :] < ln[:, None]
            x = (raw.float() - MU2[ISW[pt].long()][:, None, :]) / SD
            return x * m[..., None], m
        # 一致性檢查 1：隨機 2,048 盤，和原本 batch_x 比較
        chk = np.sort(qrng.choice(allrows, min(2048, len(allrows)), replace=False))
        num = den = 0.0
        for s0 in range(0, len(chk), 256):
            xo, mo = batch_x(chk[s0:s0 + 256], 256, train=False)
            xn, mn = batch_fast(chk[s0:s0 + 256])
            assert xo.shape[1] == xn.shape[1] and bool((mo == mn.cpu()).all())
            num += float(((xn.cpu() - xo) ** 2).sum()); den += float((xo ** 2).sum())
        relerr = (num / den) ** 0.5
        print('一致性 1：相對 RMS 誤差 %.2e' % relerr, flush=True)
        FASTCHK = {'relerr': relerr, 'gpu_rows': NG, 'ram_rows': NR, 'disk_rows': ND, 'rows': len(allrows)}
        if relerr >= 0.01:
            print('一致性 1 不通過 → 停止', flush=True); sys.exit(3)
        model = AttnHead(din=DIN, d=args.d).to(dev)
        fwd = lambda rows, train=True: model(*batch_fast(rows))
        fwd_old = lambda rows: model(*(t.to(dev) for t in batch_x(rows, 256, False)))
    else:
        Xs = torch.from_numpy(((Xc - mu) / sd).astype(np.float32))
        model = MLPHead().to(dev)
        fwd = lambda rows, train=True: model(Xs[rows].to(dev))
    head = ArcFace(128, len(np.unique(y)), m=args.margin).to(dev)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=0.01)
    steps_ep = math.ceil(len(tr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps_ep * args.epochs, pct_start=0.1)
    yt = torch.from_numpy(y)
    vplayers = g['player_id'].values[va]

    @torch.no_grad()
    def embed_rows(rows, bs=1024):
        model.eval()
        out = torch.cat([fwd(rows[s:s + bs], train=False).float().cpu() for s in range(0, len(rows), bs)])
        model.train()
        return out

    def val_acc():
        E = embed_rows(va)
        S = E @ E.T
        S.fill_diagonal_(-2)
        nn_ = S.argmax(1).numpy()
        return float((vplayers[nn_] == vplayers).mean())
    best, best_ep, hist, step, t0 = -1, 0, [], 0, time.time()
    for ep in range(args.epochs):
        perm = rng.permutation(len(tr))
        ls = acc = n = 0
        for s in range(0, len(tr), args.batch):
            idx = perm[s:s + args.batch]
            head.m = args.margin * min(1.0, step / max(1, args.warmup * steps_ep))
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                e = fwd(tr[idx])
            loss, a = head(e.float(), yt[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 1.0)
            opt.step(); sched.step(); step += 1
            ls += loss.item(); acc += a.item(); n += 1
        v = val_acc()
        hist.append({'epoch': ep + 1, 'loss': ls / n, 'acc': acc / n, 'val_nn': v, 'min': (time.time() - t0) / 60})
        if v > best:
            best, best_ep = v, ep + 1
            torch.save(model.state_dict(), f'runs-trunk/{args.tag}_best.pth')
        print('Epoch %d/%d loss %.3f 訓練準確率 %.3f | 驗證玩家留一最近鄰 %.4f（最佳 %.4f @ %d）| %.1f 分' % (
            ep + 1, args.epochs, ls / n, acc / n, v, best, best_ep, (time.time() - t0) / 60), flush=True)
    pd.DataFrame(hist).to_csv(f'runs-trunk/{args.tag}_history.csv', index=False)
    model.load_state_dict(torch.load(f'runs-trunk/{args.tag}_best.pth', map_location=dev))
    print('用第 %d 個 epoch 的最佳模型（驗證 %.4f）輸出向量' % (best_ep, best), flush=True)
    if dev.type == 'cuda': print('GPU 峰值記憶體 %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9), flush=True)
    if args.mode == 'attn':
        model.eval()
        with torch.no_grad():
            vv = va[:4096]
            Eo = torch.cat([fwd_old(vv[i:i + 256]).float().cpu() for i in range(0, len(vv), 256)])
            En = torch.cat([fwd(vv[i:i + 256], False).float().cpu() for i in range(0, len(vv), 256)])
        cs = (Fn.normalize(Eo, dim=1) * Fn.normalize(En, dim=1)).sum(1).numpy()
        FASTCHK['cos_median'] = float(np.median(cs)); FASTCHK['cos_p5'] = float(np.quantile(cs, 0.05))
        print('一致性 3：驗證棋局原本路徑 vs 快速路徑向量餘弦 中位數 %.5f、5%% 分位 %.5f' % (FASTCHK['cos_median'], FASTCHK['cos_p5']), flush=True)
        model.train()
    json.dump({**vars(args), 'best_epoch': best_ep, 'best_val_nn': best, 'fastchk': FASTCHK if args.mode == 'attn' else None}, open(f'runs-trunk/{args.tag}_args.json', 'w'), indent=1)
    if args.mode == 'attn':     # 先釋放快速路徑的大陣列（11/22 HL64f 在這之後 OOM）
        import gc
        del QG, QC; gc.collect(); torch.cuda.empty_cache()
        if QD is not None:
            del QD; os.remove(DPATH)
    # 輸出：混合 holdout、test2 兩池
    hm = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv')
    from trunk_submit2 import test2_colors
    t2c = test2_colors()
    for suf, npz, mdir, colmap in (('hm', k1n('logs/kg_trunk_holdout_mixed.npz'), k1d('logs/trunk_moves_holdout_mixed'), dict(zip(hm['key'], hm['color']))),
                                   ('t2', k1n('logs/kg_trunk_test2pools.npz'), k1d('logs/trunk_moves_test2pools'), t2c)):
        z = np.load(npz, allow_pickle=True)
        ids = list(z['ids'])
        c = np.array([colmap[i] for i in ids])
        Xo = z['feat'].astype(np.float32) - np.stack([cmean[x] for x in c])
        if args.mode == 'mlp':
            E = model.eval()(torch.from_numpy(((Xo - mu) / sd).astype(np.float32)).to(dev)).float().detach().cpu().numpy()
        else:
            MV2, MI2 = load_moves_any([mdir], ids)
            E = np.zeros((len(ids), 128), np.float32)
            model.eval()
            with torch.no_grad():
                ok = [i for i, k in enumerate(ids) if k in MI2 and MI2[k][1] > MI2[k][0]]
                for s in range(0, len(ok), 256):
                    rows = ok[s:s + 256]
                    L = min(256, max(MI2[ids[r]][1] - MI2[ids[r]][0] for r in rows))
                    x = torch.zeros(len(rows), L, DIN); m = torch.zeros(len(rows), L, dtype=torch.bool)
                    for j, r in enumerate(rows):
                        a, b = MI2[ids[r]]
                        sel = np.linspace(0, b - a - 1, L).astype(int) if b - a > L else np.arange(b - a)
                        v = (torch.from_numpy(MV2[a + sel].astype(np.float32)) - (mmu[0] if c[r] == 'B' else mmu[1])) / msd
                        x[j, :len(sel)] = v; m[j, :len(sel)] = True
                    E[rows] = model(x.to(dev), m.to(dev)).float().cpu().numpy()
        out = os.environ.get('TRUNK_HEAD_OUT', 'logs') + '/trunk_head_%s_%s.npz' % (args.tag, suf)
        np.savez(out, ids=np.array(ids, dtype=object), emb=E)
        print('輸出 %s（%d 盤）' % (out, len(ids)), flush=True)


if __name__ == '__main__':
    main()

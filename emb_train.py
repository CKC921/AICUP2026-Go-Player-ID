"""競賽一：學習式 embedding（每盤棋 → 256 維向量），ArcFace 分類式損失。

資料：seq-data/train_seq.npz（go_seq.py 產生）。
防洩漏：rank-packed/val_players.txt 的 801 位驗證玩家（含 KataGo 保留玩家）完全不進訓練；
       競賽一 test2 型模擬題只從這些人出題（player_fp2.py normval / sweepval）。

  python emb_train.py --tag A1 --device cuda --epochs 20             # 正式訓練（GPU）
  python emb_train.py --tag tiny --device cpu --tiny                  # CPU 小資料跑通流程
  python emb_train.py --tag A5 --seq seq-data/train_seq_full.npz --window 128 --max-pos 384   # 整盤視窗版
輸出 runs-emb/<tag>/：model.pth、history.csv、val_emb.npz（驗證玩家每盤棋的向量）
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEQ = 'seq-data/train_seq.npz'


class GameEncoder(nn.Module):
    def __init__(self, d=256, layers=4, heads=8, T=128, pat_buckets=65521, emb_dim=256):
        super().__init__()
        self.loc = nn.Embedding(363, d)
        self.pat = nn.Embedding(pat_buckets, d)
        self.role = nn.Embedding(2, d)          # 0 = 對手、1 = 目標玩家
        self.pos = nn.Embedding(T, d)
        self.color = nn.Embedding(2, d)          # 目標玩家 0 = 白、1 = 黑
        self.hd = nn.Embedding(3, d)             # 0 互先、1 讓先、2 讓子
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(2 * d, emb_dim)

    def forward(self, loc, pat, mover, color_b, hd, pos=None):
        B, T = loc.shape
        role = (mover == color_b[:, None].to(mover.dtype)).long()
        # pos：每一手的絕對手數（整盤視窗版用）；沒給就是 0..T-1
        pe = self.pos(torch.arange(T, device=loc.device))[None] if pos is None else self.pos(pos.long())
        x = self.loc(loc.long()) + self.pat(pat.long()) + self.role(role) + pe
        g = self.color(color_b.long()) + self.hd(hd.clamp(max=2).long())
        x = torch.cat([self.cls.expand(B, -1, -1) + g[:, None], x], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=loc.device), loc == 362], 1)
        h = self.norm(self.enc(x, src_key_padding_mask=pad))
        # CLS + 目標玩家著手的平均
        tmask = ((role == 1) & (loc != 362)).float()
        tmean = (h[:, 1:] * tmask[..., None]).sum(1) / tmask.sum(1, keepdim=True).clamp(min=1)
        return F.normalize(self.head(torch.cat([h[:, 0], tmean], 1)), dim=1)


class ArcFace(nn.Module):
    def __init__(self, emb_dim, n_classes, s=30.0, m=0.3):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_classes, emb_dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, emb, y):
        cos = emb @ F.normalize(self.W, dim=1).t()
        theta = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
        target = torch.cos(theta + self.m)
        onehot = F.one_hot(y, cos.shape[1]).bool()
        logits = torch.where(onehot, target, cos) * self.s
        return F.cross_entropy(logits, y), (cos.argmax(1) == y).float().mean()


def load_data(tiny=False, seq=SEQ):
    d = np.load(seq, allow_pickle=True)
    player, color = d['player'], d['color']
    valp = set(open('rank-packed/val_players.txt').read().split())
    is_val = np.isin(player, list(valp))
    tr = np.where(~is_val)[0]
    if tiny:
        keep = np.unique(player[tr])[:200]
        tr = tr[np.isin(player[tr], keep)][:20000]
    uniq, y = np.unique(player[tr], return_inverse=True)
    data = {k: torch.from_numpy(d[k]) for k in ('loc', 'pat', 'mover', 'hd')}
    data['color_b'] = torch.from_numpy(color == 'B')
    data['len'] = (data['loc'] != 362).sum(1).long()     # 用已讀進來的張量算，不要再讀一次 d['loc']
    return d, data, tr, y, len(uniq), np.where(is_val)[0]


def take(data, r, W=0, starts=None, rng=None):
    """取一批棋局的輸入。W=0：整段（前 T 手）。W>0：每盤取連續 W 手的視窗，
    starts 沒給就在 [0, 長度−W] 隨機取（訓練用）。回傳 (loc, pat, mover, color_b, hd, pos)。"""
    cb, hd = data['color_b'][r], data['hd'][r]
    if not W:
        return data['loc'][r], data['pat'][r], data['mover'][r], cb, hd, None
    if starts is None:
        hi = (data['len'][r] - W).clamp(min=0)
        starts = (torch.from_numpy(rng.random(len(r))) * (hi + 1).double()).long()
    pos = starts[:, None] + torch.arange(W)[None]
    g = lambda k: data[k][r[:, None], pos]     # 進階索引（gather 不支援 uint16）
    return g('loc'), g('pat'), g('mover'), cb, hd, pos


MIN_IN_RANGE = 16   # 固定範圍版：範圍內少於這麼多手的棋局不進訓練、推論給零向量


@torch.no_grad()
def embed(model, data, rows, device, batch=1024, W=0, stride=64, start=-1):
    """每盤棋 → 向量。W>0（整盤視窗版）：每隔 stride 手取一個 W 手視窗，同一盤的視窗向量平均後再 normalize。
    start≥0（固定範圍版，例如中後盤 128–255）：每盤只取 [start, start+W)，範圍內少於 MIN_IN_RANGE 手給零向量。"""
    model.eval()
    if start >= 0:
        out = torch.zeros(len(rows), 256)
        ok = np.where(data['len'][torch.from_numpy(rows)].numpy() >= start + MIN_IN_RANGE)[0]
        for s in range(0, len(ok), batch):
            j = ok[s:s + batch]
            r = torch.from_numpy(rows[j])
            x = take(data, r, W, starts=torch.full((len(r),), start, dtype=torch.long))
            out[torch.from_numpy(j)] = model(*(t.to(device) for t in x[:5]), pos=x[5].to(device)).float().cpu()
        model.train()
        return out.numpy()
    if not W:
        out = []
        for s in range(0, len(rows), batch):
            r = torch.from_numpy(rows[s:s + batch])
            x = take(data, r)
            out.append(model(*(t.to(device) for t in x[:5])).float().cpu())
        model.train()
        return torch.cat(out).numpy()
    # 展開成（棋局, 視窗起點）清單
    gi, st = [], []
    for j, r in enumerate(rows):
        L = int(data['len'][r])
        for s0 in range(0, max(L - W, 0) + 1, stride):
            gi.append(j); st.append(s0)
        if L > W and (L - W) % stride:
            gi.append(j); st.append(L - W)     # 最後一個視窗對齊結尾
    gi, st = np.array(gi), torch.tensor(st)
    acc = torch.zeros(len(rows), 256)
    for s in range(0, len(gi), batch):
        r = torch.from_numpy(rows[gi[s:s + batch]])
        x = take(data, r, W, starts=st[s:s + batch])
        e = model(*(t.to(device) for t in x[:5]), pos=x[5].to(device)).float().cpu()
        acc.index_add_(0, torch.from_numpy(gi[s:s + batch]), e)
    model.train()
    return F.normalize(acc, dim=1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--d', type=int, default=256)
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--margin', type=float, default=0.3)
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--max-steps', type=int, default=0, help='只跑幾步（測速度用）')
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--margin-warmup', type=float, default=0,
                    help='margin 在前幾個 epoch 從 0 線性增加到 --margin（11/17 A3 兩次塌縮後加入）')
    ap.add_argument('--clip', type=float, default=0, help='梯度裁切（>0 啟用）；11/17 A3 在學習率高點崩潰後加入')
    ap.add_argument('--collapse-check', type=float, default=0.05,
                    help='第 3 個 epoch 結束時訓練準確率低於這個值就判定崩潰、以錯誤結束')
    ap.add_argument('--seq', default=SEQ, help='序列資料檔（整盤版用 seq-data/train_seq_full.npz）')
    ap.add_argument('--window', type=int, default=0, help='>0：每盤隨機取連續 window 手（整盤視窗版）')
    ap.add_argument('--stride', type=int, default=64, help='推論時視窗間隔')
    ap.add_argument('--max-pos', type=int, default=128, help='位置編碼長度（整盤版設 384）')
    ap.add_argument('--best-on-collapse', action='store_true',
                    help='判定塌縮時不以錯誤結束，改用目前最佳 epoch 的模型輸出向量（11/18 起每個 epoch 都存最佳模型）')
    ap.add_argument('--start', type=int, default=-1,
                    help='≥0：固定範圍版，每盤只看 [start, start+window) 手（例如中後盤 --start 128 --window 128 --max-pos 256）')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = f'runs-emb/{args.tag}'
    os.makedirs(out, exist_ok=True)
    json.dump(vars(args), open(f'{out}/args.json', 'w'), indent=1)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    raw, data, tr, y, ncls, val_rows = load_data(args.tiny, args.seq)
    if args.start >= 0:
        keep = data['len'][torch.from_numpy(tr)].numpy() >= args.start + MIN_IN_RANGE
        print('固定範圍 %d–%d 手：訓練棋局範圍內 ≥%d 手的 %d / %d 盤' % (
            args.start, args.start + args.window - 1, MIN_IN_RANGE, keep.sum(), len(tr)), flush=True)
        tr, y = tr[keep], y[keep]
    print('訓練 %d 盤、%d 位玩家（類別）；驗證玩家的棋 %d 盤（不進訓練）' % (len(tr), ncls, len(val_rows)), flush=True)
    model = GameEncoder(d=args.d, layers=args.layers, T=args.max_pos).to(dev)
    head = ArcFace(256, ncls, m=args.margin).to(dev)
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=0.01)
    steps_ep = math.ceil(len(tr) / args.batch)
    total = steps_ep * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total, pct_start=0.05)
    yt = torch.from_numpy(y)
    hist, step, t0 = [], 0, time.time()
    for ep in range(args.epochs):
        rng = np.random.default_rng(args.seed * 1000 + ep)
        perm = rng.permutation(len(tr))
        ls = acc = n = 0
        for s in range(0, len(tr), args.batch):
            idx = perm[s:s + args.batch]
            if args.margin_warmup > 0:
                head.m = args.margin * min(1.0, step / (args.margin_warmup * steps_ep))
            r = torch.from_numpy(tr[idx])
            st = torch.full((len(r),), args.start, dtype=torch.long) if args.start >= 0 else None
            x = take(data, r, args.window, starts=st, rng=rng)
            batch = [t.to(dev, non_blocking=True) for t in x[:5]]
            pos = x[5].to(dev) if x[5] is not None else None
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                emb = model(*batch, pos=pos)
            loss, a = head(emb.float(), yt[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip > 0:
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), args.clip)
            opt.step()
            sched.step()
            step += 1
            ls += loss.item(); acc += a.item(); n += 1
            if step % 200 == 0 or (args.max_steps and step == args.max_steps):
                print('  ep%d step %d/%d loss %.3f acc %.3f  %.2f 秒/步' % (
                    ep + 1, step, total, ls / n, acc / n, (time.time() - t0) / step), flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        hist.append({'epoch': ep + 1, 'loss': ls / n, 'acc': acc / n, 'min': (time.time() - t0) / 60})
        print('Epoch %d/%d loss %.3f acc %.3f | %.1f 分' % (ep + 1, args.epochs, ls / n, acc / n, (time.time() - t0) / 60), flush=True)
        if args.max_steps and step >= args.max_steps:
            break
        # 每個 epoch 存目前最佳（以訓練準確率）的模型
        if acc / n >= max(h['acc'] for h in hist):
            torch.save(model.state_dict(), f'{out}/model_best.pth')
            best_ep = ep + 1
        if ep == 2 and args.collapse_check > 0 and acc / n < args.collapse_check and not args.tiny:
            raise SystemExit('判定崩潰：第 3 個 epoch 訓練準確率 %.3f < %.3f' % (acc / n, args.collapse_check))
        # 訓練中途塌縮（11/17 A5：第 7 epoch 0.123 → 第 11 epoch 0.005）：第 5 epoch 起準確率掉到最高值一半以下就停
        best_acc = max(h['acc'] for h in hist)
        if ep >= 4 and not args.tiny and acc / n < 0.5 * best_acc:
            if not args.best_on_collapse:
                raise SystemExit('判定中途塌縮：第 %d 個 epoch 準確率 %.3f < 最高 %.3f 的一半' % (ep + 1, acc / n, best_acc))
            print('判定中途塌縮：第 %d 個 epoch 準確率 %.3f < 最高 %.3f 的一半 → 改用第 %d 個 epoch 的最佳模型' % (
                ep + 1, acc / n, best_acc, best_ep), flush=True)
            model.load_state_dict(torch.load(f'{out}/model_best.pth', map_location=dev))
            json.dump({'collapsed_at': ep + 1, 'best_epoch': best_ep}, open(f'{out}/collapse.json', 'w'))
            break
    torch.save(model.state_dict(), f'{out}/model.pth')
    import pandas as pd
    pd.DataFrame(hist).to_csv(f'{out}/history.csv', index=False)
    t1 = time.time()
    rows = val_rows
    emb = embed(model, data, rows, dev, W=args.window, stride=args.stride, start=args.start)
    np.savez(f'{out}/val_emb.npz', key=raw['key'][rows], emb=emb.astype(np.float16))
    print('驗證玩家 %d 盤的向量已存（%.1f 分）' % (len(rows), (time.time() - t1) / 60))


if __name__ == '__main__':
    main()

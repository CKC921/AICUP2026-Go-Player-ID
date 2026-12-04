"""競賽二 v2：按玩家切驗證、模擬正式題目計分、可開關的改進項目。

需要先跑 pack_rank_features.py 產生 rank-packed/。

範例：
  # 快速比較（25% 訓練資料）
  python rank_v2.py --tag E1_base --frac 0.25
  python rank_v2.py --tag E2_color --frac 0.25 --color persp
  python rank_v2.py --tag E3_cos_ls --frac 0.25 --color persp --sched cosine --ls 0.2
  python rank_v2.py --tag E4_hd --frac 0.25 --color persp --sched cosine --ls 0.2 --hd
  # 只用已訓練好的模型預測測試集
  python rank_v2.py --tag E4_hd --predict-only ...（同樣的模型選項）

輸出在 runs/<tag>/：best.pth、history.csv、val_logp.npy、result.json、submission_rank.csv
"""
import argparse
import json
import math
import os
import re
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from network import GoRankResNet
from utils import SGFParseRankPrediction

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
PACK = './rank-packed'
ROW_BYTES = 22563
NBITS = 500 * 19 * 19
INV_E = 1 / math.e
DEVICE = torch.device('cuda')


# ---------------------------------------------------------------- 資料
class PackedBatches(Dataset):
    """每個 item 是一整個 batch：從 bit-packed 大陣列讀出指定列。"""

    def __init__(self, batches):
        self.batches = batches
        self.mm = None

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, i):
        if self.mm is None:  # 每個 worker 自己開 memmap
            self.mm = np.load(f'{PACK}/feats.npy', mmap_mode='r')
        idx = np.sort(self.batches[i])
        return torch.from_numpy(np.ascontiguousarray(self.mm[idx])), torch.from_numpy(idx)


def make_loader(indices, batch_size, shuffle, seed, workers=6):
    idx = np.array(indices)
    if shuffle:
        idx = np.random.default_rng(seed).permutation(idx)
    batches = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    return DataLoader(PackedBatches(batches), batch_size=None, shuffle=False,
                      num_workers=workers, pin_memory=True, prefetch_factor=4)


SHIFTS = None


def build_input(packed, color_b, hd, args):
    """packed: (B, 22563) uint8 on GPU；color_b: (B,) bool（目標玩家執黑）；hd: (B,) int。
    回傳 (B, C, 19, 19) 的模型輸入。"""
    global SHIFTS
    if SHIFTS is None:
        SHIFTS = torch.arange(7, -1, -1, device=DEVICE, dtype=torch.uint8)
    B = packed.shape[0]
    bits = (packed.unsqueeze(-1) >> SHIFTS) & 1
    x = bits.view(B, -1)[:, :NBITS].view(B, 500, 19, 19).float()
    planes = []
    if args.color == 'persp':
        # 改成「我方 / 對方」視角：目標玩家執白時，把每個盤面的黑白兩個平面對調
        x = x.view(B, 250, 2, 19, 19)
        x = torch.where(color_b.view(B, 1, 1, 1, 1), x, x.flip(2)).reshape(B, 500, 19, 19)
        planes.append(color_b.float())
    if args.hd:
        hd = hd.float()
        planes += [(hd == 1).float(), (hd >= 2).float(), hd.clamp(max=9) / 9]
    if planes:
        p = torch.stack(planes, 1).view(B, -1, 1, 1).expand(B, len(planes), 19, 19)
        x = torch.cat([x, p], 1)
    return x


def in_channels(args):
    return 500 + (1 if args.color == 'persp' else 0) + (3 if args.hd else 0)


# ---------------------------------------------------------------- 模擬題目與計分
def make_val_questions(meta, val_idx, per_cell=200, seed=0):
    """每個等級 × 每種盤數（5/10/15/20）各 per_cell 題；同一題同一位玩家、同一執色。"""
    path = f'{PACK}/val_questions_{per_cell}_{seed}.json'
    if os.path.exists(path):
        return json.load(open(path))
    rng = np.random.default_rng(seed)
    v = meta.loc[val_idx]
    groups = {k: g.index.values for k, g in v.groupby(['player_id', 'color'])}
    by_rank = {r: sorted(v.loc[v['rank'] == r, 'player_id'].unique()) for r in LEVELS}
    qs = []
    for ri, r in enumerate(LEVELS):
        for n in (5, 10, 15, 20):
            made = 0
            while made < per_cell:
                p = by_rank[r][rng.integers(len(by_rank[r]))]
                cols = [c for c in 'BW' if len(groups.get((p, c), [])) >= n]
                if not cols:
                    continue
                c = cols[rng.integers(len(cols))]
                g = rng.choice(groups[(p, c)], size=n, replace=False)
                qs.append({'rank': ri, 'n': n, 'idx': [int(i) for i in g]})
                made += 1
    json.dump(qs, open(path, 'w'))
    return qs


def rank_score(pred, true):
    d = np.abs(np.asarray(pred) - np.asarray(true))
    return np.where(d == 0, 1.0, np.where(d == 1, INV_E, 0.0))


def expected_score_decision(logp):
    """logp: (Q, 10) 合併後的 log 機率（會重新 normalize）。選期望分數最高的等級。"""
    p = np.exp(logp - logp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    es = p.copy()
    es[:, 1:] += INV_E * p[:, :-1]
    es[:, :-1] += INV_E * p[:, 1:]
    return es.argmax(1)


def evaluate_questions(game_logp, row_to_pos, qs):
    """game_logp: (G,10) 每盤的 log softmax；row_to_pos: meta 列號 -> game_logp 列號。"""
    true = np.array([q['rank'] for q in qs])
    ns = np.array([q['n'] for q in qs])
    mean_logp = np.stack([game_logp[[row_to_pos[i] for i in q['idx']]].mean(0) for q in qs])
    mean_prob = np.stack([np.exp(game_logp[[row_to_pos[i] for i in q['idx']]]).mean(0) for q in qs])
    res = {
        'prob_avg': float(rank_score(mean_prob.argmax(1), true).mean()),
        'logp_avg': float(rank_score(mean_logp.argmax(1), true).mean()),
    }
    # 期望分數決策：把 mean logp 乘上溫度 t 當成後驗分布，挑期望分數最高的等級
    for t in (1, 2, 4, 8):
        res['logp_es_t%d' % t] = float(rank_score(expected_score_decision(mean_logp * t), true).mean())
    res['logp_avg_by_n'] = {int(n): float(rank_score(mean_logp[ns == n].argmax(1), true[ns == n]).mean())
                            for n in (5, 10, 15, 20)}
    res['pred_dist_logp'] = np.bincount(mean_logp.argmax(1), minlength=10).tolist()
    return res


# ---------------------------------------------------------------- 訓練
def soft_targets(y, eps):
    """ordinal label smoothing：正解 1-eps，eps 平均分給相鄰的等級（邊界只有一個鄰居）。"""
    B = y.shape[0]
    t = torch.zeros(B, 10, device=y.device)
    t[torch.arange(B), y] = 1 - eps
    left = (y - 1).clamp(min=0)
    right = (y + 1).clamp(max=9)
    has_l = (y > 0).float()
    has_r = (y < 9).float()
    k = has_l + has_r
    t[torch.arange(B), left] += eps * has_l / k
    t[torch.arange(B), right] += eps * has_r / k
    return t


@torch.no_grad()
def infer_rows(model, rows, meta_t, args):
    model.eval()
    out = np.zeros((len(rows), 10), np.float32)
    pos = {r: i for i, r in enumerate(rows)}
    for packed, idx in make_loader(rows, 512, False, 0):
        packed = packed.to(DEVICE, non_blocking=True)
        idx_d = idx.to(DEVICE)
        x = build_input(packed, meta_t['color_b'][idx_d], meta_t['hd'][idx_d], args)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lo = model(x)
        lp = F.log_softmax(lo.float(), 1).cpu().numpy()
        out[[pos[int(i)] for i in idx]] = lp
    model.train()
    return out, pos


def train(args, meta, train_rows, val_rows, qs, outdir):
    torch.manual_seed(args.seed)
    meta_t = {'color_b': torch.tensor((meta['color'] == 'B').values, device=DEVICE),
              'hd': torch.tensor(meta['hd'].values, device=DEVICE),
              'y': torch.tensor(meta['rank_idx'].values, device=DEVICE)}
    model = GoRankResNet(in_channels=in_channels(args)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    total = steps_per_epoch * args.epochs
    warm = min(300, total // 20)

    def lr_at(step):
        if args.sched == 'const':
            return args.lr
        if step < warm:
            return args.lr * (step + 1) / warm
        return args.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    print('參數量 {:,} | 輸入通道 {} | 訓練 {:,} 盤 | 驗證 {:,} 盤 | 每 epoch {} 步'.format(
        sum(p.numel() for p in model.parameters()), in_channels(args), len(train_rows),
        len(val_rows), steps_per_epoch), flush=True)
    history, best, step = [], -1, 0
    for ep in range(args.epochs):
        t0 = time.time()
        loss_sum = correct = seen = 0
        for packed, idx in make_loader(train_rows, args.batch, True, args.seed * 1000 + ep):
            for g in opt.param_groups:
                g['lr'] = lr_at(step)
            packed = packed.to(DEVICE, non_blocking=True)
            idx_d = idx.to(DEVICE)
            y = meta_t['y'][idx_d]
            x = build_input(packed, meta_t['color_b'][idx_d], meta_t['hd'][idx_d], args)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lo = model(x)
            lo = lo.float()
            if args.ls > 0:
                loss = -(soft_targets(y, args.ls) * F.log_softmax(lo, 1)).sum(1).mean()
            else:
                loss = F.cross_entropy(lo, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            loss_sum += loss.item() * len(y)
            correct += (lo.argmax(1) == y).sum().item()
            seen += len(y)
            if step % 500 == 0:
                print('  ep%d step %d  loss %.4f  acc %.2f%%  lr %.2e  %.1f 分' % (
                    ep + 1, step, loss_sum / seen, 100 * correct / seen, lr_at(step),
                    (time.time() - t0) / 60), flush=True)
        rec = {'epoch': ep + 1, 'train_loss': loss_sum / seen, 'train_acc': correct / seen}
        if val_rows:
            vlp, vpos = infer_rows(model, val_rows, meta_t, args)
            yv = meta['rank_idx'].values[val_rows]
            rec['val_game_acc'] = float((vlp.argmax(1) == yv).mean())
            rec['val_game_nll'] = float(-vlp[np.arange(len(yv)), yv].mean())
            ev = evaluate_questions(vlp, vpos, qs)
            rec.update({k: v for k, v in ev.items() if not isinstance(v, (dict, list))})
            metric = ep if args.full else ev['logp_avg']  # 全資料：固定用最後一個 epoch
        else:
            metric = ep  # 全量訓練沒有驗證集：用最後一個 epoch
        history.append(rec)
        print('Epoch %d/%d  ' % (ep + 1, args.epochs) +
              '  '.join('%s %.4f' % (k, v) for k, v in rec.items() if k != 'epoch') +
              '  | %.1f 分' % ((time.time() - t0) / 60), flush=True)
        if metric > best:
            best = metric
            torch.save(model.state_dict(), f'{outdir}/best.pth')
            if val_rows:
                np.save(f'{outdir}/val_logp.npy', vlp)
                json.dump(ev, open(f'{outdir}/best_eval.json', 'w'), indent=1)
        pd.DataFrame(history).to_csv(f'{outdir}/history.csv', index=False)
    return history


# ---------------------------------------------------------------- 測試集預測
_parser = SGFParseRankPrediction()


def _feat(sgf):
    f, err = _parser.features_from_sgf_content(sgf)
    return None if err is not None else np.packbits(f.reshape(-1))


@torch.no_grad()
def predict_test(args, outdir, decision, bias=None, out_name='submission_rank.csv'):
    """bias：題目層級的 logit 偏移量（rank_calib.py 用驗證題學的），加在平均 log 機率上。"""
    model = GoRankResNet(in_channels=in_channels(args)).to(DEVICE)
    model.load_state_dict(torch.load(f'{outdir}/best.pth', map_location='cpu'))
    model.eval()
    rows, qlogp = [], []
    b = np.zeros(10) if bias is None else np.load(bias)
    with Pool(12) as pool:
        for split in ('public', 'private'):
            test = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str,
                               keep_default_na=False)
            for _, r in test.iterrows():
                n = int(r['num_games'])
                sgfs = [r['sgf_%d' % i] for i in range(1, n + 1)]
                cols = [r['color_%d' % i] for i in range(1, n + 1)]
                feats = pool.map(_feat, sgfs)
                ok = [i for i, f in enumerate(feats) if f is not None]
                packed = torch.from_numpy(np.stack([feats[i] for i in ok])).to(DEVICE)
                color_b = torch.tensor([cols[i] == 'B' for i in ok], device=DEVICE)
                hd = torch.tensor([int((re.search(r'HD\[(\d+)\]', sgfs[i]) or [0, 0])[1])
                                   for i in ok], device=DEVICE)
                x = build_input(packed, color_b, hd, args)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    lp = F.log_softmax(model(x).float(), 1).cpu().numpy()
                m = lp.mean(0, keepdims=True)
                qlogp.append(m[0])
                m = m + b
                if decision == 'argmax':
                    pred = int(m.argmax())
                else:  # es_t{t}
                    pred = int(expected_score_decision(m * float(decision.split('_t')[1]))[0])
                rows.append([r['question_id'], LEVELS[pred]])
            print('  %s 完成 %d 題' % (split, len(test)), flush=True)
    sub = pd.DataFrame(rows, columns=['question_id', 'pred_rank'])
    sub.to_csv(f'{outdir}/{out_name}', index=False)
    np.save(f'{outdir}/test_qlogp.npy', np.stack(qlogp))
    print('寫出 %s/%s（%d 列）預測分布 %s' % (
        outdir, out_name, len(sub), sub['pred_rank'].value_counts().reindex(LEVELS).fillna(0).astype(int).to_dict()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--frac', type=float, default=0.25, help='使用訓練玩家盤數的比例')
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--sched', choices=['const', 'cosine'], default='const')
    ap.add_argument('--ls', type=float, default=0.0, help='ordinal label smoothing 的 eps')
    ap.add_argument('--color', choices=['none', 'persp'], default='none')
    ap.add_argument('--hd', action='store_true')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--full', action='store_true', help='驗證玩家也拿來訓練（最終版）')
    ap.add_argument('--predict-only', action='store_true')
    ap.add_argument('--decision', default='argmax', help='argmax 或 es_t{溫度}，例如 es_t2')
    ap.add_argument('--bias', default=None, help='題目層級 bias 檔（rank_calib.py 產生）')
    ap.add_argument('--out', default='submission_rank.csv')
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True

    outdir = f'runs/{args.tag}'
    os.makedirs(outdir, exist_ok=True)
    if not args.predict_only:
        json.dump(vars(args), open(f'{outdir}/args.json', 'w'), indent=1)

    if not args.predict_only:
        meta = pd.read_csv(f'{PACK}/meta.csv')
        val_players = set(open(f'{PACK}/val_players.txt').read().split())
        is_val = meta['player_id'].isin(val_players).values
        val_rows = np.where(is_val)[0].tolist()
        tr = np.where(~is_val)[0]
        if args.frac < 1:
            tr = np.sort(np.random.default_rng(123).choice(tr, int(len(tr) * args.frac), replace=False))
        # KataGo 融合用的保留玩家：永遠不能進任何 CNN 的訓練資料（見 EXPERIMENTS.md）
        holdout = set(open(f'{PACK}/kg_holdout_players.txt').read().split())
        is_hold = meta['player_id'].isin(holdout).values
        if args.full:
            # 全資料：除了保留玩家以外全部拿來訓練；保留玩家的棋局當驗證（只看、不挑 epoch）
            tr = np.where(~is_hold)[0]
            val_rows = np.where(is_hold)[0].tolist()
            is_val = is_hold
        tr = tr[~is_hold[tr]]
        assert not is_hold[tr].any()
        print('訓練盤數 %d（已排除 KataGo 保留玩家 %d 位）' % (len(tr), len(holdout)), flush=True)
        qs = make_val_questions(meta, np.where(is_val)[0], seed=1 if args.full else 0)
        hist = train(args, meta, tr.tolist(), val_rows, qs, outdir)
        if val_rows:
            ev = json.load(open(f'{outdir}/best_eval.json'))
            print('最佳 epoch 的模擬題分數：', json.dumps(ev, ensure_ascii=False))
    predict_test(args, outdir, args.decision, args.bias, args.out)


if __name__ == '__main__':
    main()

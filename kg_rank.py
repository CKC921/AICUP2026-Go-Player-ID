"""KataGo Human SL 棋力訊號：對目標玩家的每一手，計算在各個 humanSLProfile 等級下的 log 機率。

外部資源（報告要揭露）：KataGo b18c384nbt-humanv0（KataGo Neural Network License），
KataGo python 程式碼（MIT，external/KataGo，commit d91ea85）。

  python kg_rank.py probe            # 300 盤驗證棋局：準確率、速度（20 個 profile）
  python kg_rank.py holdout          # 保留玩家 4,000 盤（融合模型用）→ logs/kg_holdout.npz
  python kg_rank.py ranktest         # 競賽二全部測試題 → logs/kg_rank_test.npz
  python kg_rank.py preaz_probe      # probe 300 盤改用 preaz_ profile → logs/kg_probe_preaz.npz
  python kg_rank.py holdout_opp_rest # holdout 其餘 5,000 盤的對手落子 → logs/kg_holdout_opp2.npz
  python kg_rank.py train8k_b        # 第二批訓練玩家 8,000 盤（目標）→ logs/kg_train8k_b.npz；train8k_b_opp（對手）
  python kg_rank.py test2pools       # 競賽一 test2 兩個池（候選 + 查詢）→ logs/kg_test2pools.npz
  python kg_rank.py train8k_opp      # 訓練玩家 8,000 盤的對手落子 → logs/kg_train8k_opp.npz
  python kg_rank.py holdout_ext      # holdout 200 組各補 10 盤（湊 20 盤，出 15/20 盤題）→ logs/kg_holdout_ext*.npz
  python kg_rank.py holdout_opp      # holdout 1,000 盤，只算「對手」的落子 → logs/kg_holdout_opp*.npz
  python kg_rank.py ranktest_opp     # 競賽二測試題的對手落子 → logs/kg_rank_test_opp.npz
  python kg_rank.py train8k          # 訓練玩家 8,000 盤（排除驗證/holdout 玩家），含每手明細 → logs/kg_train8k*.npz
"""
import datetime
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'external/KataGo/python'))
from katago.game.board import Board  # noqa: E402
from katago.game.features import Features  # noqa: E402
from katago.game.gamestate import GameState  # noqa: E402
from katago.game.sgfmetadata import SGFMetadata  # noqa: E402

from go_fix import parse_game  # noqa: E402

CKPT = 'external/models/b18c384nbt-humanv0.clean.ckpt'
# 正式執行用的 10 個 profile（11/16 用 300 盤驗證：最低要到 8k–12k，D/C 才分得開）
RUN_PROFILES = ['12k', '8k', '6k', '4k', '3k', '2k', '1k', '1d', '2d', '4d']
PROFILES = ['20k', '17k', '14k', '12k', '10k', '8k', '6k', '5k', '4k', '3k', '2k', '1k',
            '1d', '2d', '3d', '4d', '5d', '6d', '7d', '9d']
INV = {**{'%dd' % d: 10 - d for d in range(1, 10)}, **{'%dk' % k: 9 + k for k in range(1, 21)}}
PHASES = (50, 150)  # 開局 [0,50)、中盤 [50,150)、官子 [150, ...)
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']

_FEAT = None


CFG_JSON = 'external/models/b18c384nbt-humanv0.config.json'


def _features():
    """worker 只讀小小的設定檔（JSON），不讀整個 324 MB checkpoint。
    11/16：舊寫法每個 worker 讀整個 checkpoint，10 個 worker 多占約 4.6 GB。"""
    global _FEAT
    if _FEAT is None:
        import json
        if os.path.exists(CFG_JSON):
            cfg = json.load(open(CFG_JSON))
        else:
            cfg = torch.load(CKPT, map_location='cpu', weights_only=True)['config']
        _FEAT = Features(cfg, 19)
    return _FEAT


def game_inputs(args):
    """一盤棋 → 目標玩家每一手的 (bin 特徵, global 特徵, 實際落點的 policy 位置, 手數)。"""
    sgf, color = args
    feat = _features()
    hd, stones, moves = parse_game(sgf)
    rules = dict(GameState.RULES_JAPANESE)
    rules['whiteKomi'] = 6.5 if hd == 0 else 0.5
    gs = GameState(19, rules)
    for r, c in stones:
        gs.board.set_stone(Board.BLACK, gs.board.loc(c, r))
    if stones:
        gs.board.set_pla(Board.WHITE)
        gs.boards = [gs.board.copy()]
    target = Board.BLACK if color == 'B' else Board.WHITE
    bins, globs, pos, idxs = [], [], [], []
    for i, (c, mv) in enumerate(moves):
        pla = Board.BLACK if c == 'b' else Board.WHITE
        if gs.board.pla != pla:
            gs.board.set_pla(pla)
        loc = Board.PASS_LOC if mv is None else gs.board.loc(mv[1], mv[0])
        if pla == target:
            b, g = gs.get_input_features(feat)
            bins.append(b[0].astype(np.uint8))
            globs.append(g[0])
            pos.append(361 if mv is None else mv[0] * 19 + mv[1])
            idxs.append(i)
        try:
            gs.play(pla, loc)
        except Exception:
            break  # 非法著手（理論上修正後不會發生）：停在這裡
    if not bins:
        return None
    return np.stack(bins), np.stack(globs), np.array(pos), np.array(idxs)


PREAZ = False   # True：用 preaz_ 等級設定（KGS、gameDate 2016-09-01，AlphaZero 之前的人類棋風）


def meta_row(inv):
    m = SGFMetadata(inverseBRank=inv, inverseWRank=inv, bIsHuman=True, wIsHuman=True,
                    gameRatednessIsUnknown=True, tcIsUnknown=False, tcIsByoYomi=True,
                    mainTimeSeconds=1200, periodTimeSeconds=30, byoYomiPeriods=5,
                    source=SGFMetadata.SOURCE_KGS,
                    gameDate=datetime.date(2016, 9, 1) if PREAZ else datetime.date(2020, 3, 1))
    return m.get_metadata_row(nextPlayer='b', boardArea=361)


def load_kg(device='cuda', profiles=None):
    from katago.train.load_model import load_model
    model, _, _ = load_model(CKPT, use_swa=False, device=device, pos_len=19, verbose=False)
    model.eval()
    metas = torch.tensor(np.stack([meta_row(INV[p]) for p in (profiles or PROFILES)]), device=device)
    return model, metas


@torch.no_grad()
def score_positions(model, metas, bins, globs, pos, batch=48, amp=True, extra=False):
    """回傳 (N, P) 每個局面在每個 profile 下實際落子的 log 機率。
    extra=True 時另外回傳首選位置的 log 機率 (N, P) 與實際落子在 policy 中的名次 (N, P)（0 = 首選）。
    把 batch 個局面各複製 P 份（每份配一個 profile 的 metadata）一次算完。"""
    dev = metas.device
    P = len(metas)
    out = np.zeros((len(pos), P), np.float32)
    top = np.zeros((len(pos), P), np.float32)
    rnk = np.zeros((len(pos), P), np.int16)
    for s in range(0, len(pos), batch):
        b = torch.from_numpy(bins[s:s + batch]).to(dev).float()
        g = torch.from_numpy(globs[s:s + batch]).to(dev)
        p = torch.from_numpy(pos[s:s + batch]).to(dev)
        n = len(p)
        bb = b.repeat_interleave(P, 0)
        gg = g.repeat_interleave(P, 0)
        mm = metas.repeat(n, 1)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            o = model(bb, gg, input_meta=mm)
        logits = model.postprocess_output(o)[0][0][:, 0, :].float().view(n, P, -1)
        lsm = torch.log_softmax(logits, 2)
        lp = lsm.gather(2, p.view(n, 1, 1).expand(n, P, 1))[:, :, 0]
        out[s:s + n] = lp.cpu().numpy()
        if extra:
            top[s:s + n] = lsm.max(2).values.cpu().numpy()
            rnk[s:s + n] = (lsm > lp[:, :, None]).sum(2).clamp(max=32767).cpu().numpy()
    if extra:
        return out, top, rnk
    return out


def game_summary(lp, idxs):
    """(n_moves, P) → (P, 3) 各階段的 log 機率總和，以及各階段手數。"""
    ph = np.digitize(idxs, PHASES)
    sums = np.stack([lp[ph == k].sum(0) for k in range(3)], 1)
    cnt = np.array([(ph == k).sum() for k in range(3)])
    return sums, cnt


def probe():
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    rng = np.random.default_rng(7)
    rows = []
    for r in LEVELS:
        v = meta[(meta['rank'] == r) & meta['player_id'].isin(valp)]
        g = v.groupby(['player_id', 'color']).size()
        g = g[g >= 5].index.tolist()
        for k in rng.choice(len(g), size=6, replace=False):
            p, c = g[k]
            sel = v[(v.player_id == p) & (v.color == c)].sample(5, random_state=int(k))
            rows += [(key, p, r, c) for key in sel['key']]
    sel = pd.DataFrame(rows, columns=['key', 'player_id', 'rank', 'color'])
    # 取 SGF 原文
    sgf = {}
    for r in LEVELS:
        d = pd.read_csv(f'training/train_{r}.csv', usecols=['game_id', 'sgf_content'])
        d['key'] = r + '_' + d['game_id']
        sgf.update(d[d['key'].isin(set(sel['key']))].set_index('key')['sgf_content'].to_dict())
    sel['sgf'] = sel['key'].map(sgf)
    print('驗證盤數 %d（%d 位玩家）' % (len(sel), sel.player_id.nunique()), flush=True)

    t0 = time.time()
    with Pool(12) as pool:
        inputs = pool.map(game_inputs, list(zip(sel['sgf'], sel['color'])), chunksize=4)
    n_pos = sum(len(x[2]) for x in inputs if x is not None)
    t_feat = time.time() - t0
    print('特徵：%d 個局面，%.1f 秒（12 程序）→ %.0f 局面/秒' % (n_pos, t_feat, n_pos / t_feat), flush=True)

    model, metas = load_kg()
    # bf16 與 fp32 的差異（取 1 盤）
    x = inputs[0]
    a = score_positions(model, metas, *x[:3], amp=True)
    b = score_positions(model, metas, *x[:3], amp=False)
    # 批次合併寫法 vs 逐一 profile（正確性檢查）：取前 5 個局面、第 0 個 profile 單獨算
    with torch.no_grad():
        o = model(torch.from_numpy(x[0][:5]).cuda().float(), torch.from_numpy(x[1][:5]).cuda(),
                  input_meta=metas[:1].expand(5, -1))
        ref = torch.log_softmax(model.postprocess_output(o)[0][0][:, 0, :].float(), 1)
        ref = ref.gather(1, torch.from_numpy(x[2][:5]).cuda()[:, None])[:, 0].cpu().numpy()
    print('批次寫法 vs 單獨計算（fp32）最大差 %.5f' % np.abs(b[:5, 0] - ref).max(), flush=True)
    print('bf16 vs fp32 每手 log 機率平均絕對差 %.4f' % np.abs(a - b).mean(), flush=True)

    torch.cuda.synchronize()
    t0 = time.time()
    sums, cnts = [], []
    for gi, x in enumerate(inputs):
        if gi % 30 == 0:
            print('  GPU 進度 %d/%d 盤  %.0f 秒' % (gi, len(inputs), time.time() - t0), flush=True)
        lp = score_positions(model, metas, *x[:3])
        s, c = game_summary(lp, x[3])
        sums.append(s)
        cnts.append(c)
    torch.cuda.synchronize()
    t_gpu = time.time() - t0
    print('GPU：%d 局面 × %d profiles，%.1f 秒 → %.0f 局面·profile/秒' % (
        n_pos, len(PROFILES), t_gpu, n_pos * len(PROFILES) / t_gpu), flush=True)
    np.savez('logs/kg_probe.npz', sums=np.stack(sums), cnts=np.stack(cnts),
             rank=sel['rank'].values, player=sel['player_id'].values, color=sel['color'].values,
             key=sel['key'].values)
    print('存到 logs/kg_probe.npz')


def run_games(ids, sgfs, colors, out_path, profiles=RUN_PROFILES, save_every=500, per_move=False):
    """對一批棋局算 (G, P, 3) 各階段 log 機率總和。可中斷續跑：每 save_every 盤存一次 out_path。
    per_move=True 時另存每一手的明細到 out_path 去掉 .npz 加 _moves.npz：
      lp / top（float16, 總手數 × P）、rank（int16）、move_idx（int16，第幾手）、offsets（每盤在明細中的起點）。"""
    done, moves = {}, {}
    mpath = out_path[:-4] + '_moves.npz'
    if os.path.exists(out_path):
        d = np.load(out_path, allow_pickle=True)
        assert list(d['profiles']) == list(profiles)
        done = {i: (s, c) for i, s, c in zip(d['ids'], d['sums'], d['cnts'])}
        if per_move and os.path.exists(mpath):
            m = np.load(mpath, allow_pickle=True)
            off = m['offsets']
            for j, i in enumerate(m['ids']):
                a, b = off[j], off[j + 1]
                moves[i] = (m['lp'][a:b], m['top'][a:b], m['rank'][a:b], m['move_idx'][a:b])
            done = {i: v for i, v in done.items() if i in moves}
        print('續跑：已完成 %d 盤' % len(done), flush=True)
    todo = [k for k, i in enumerate(ids) if i not in done]
    model, metas = load_kg(profiles=profiles)
    P = len(profiles)

    def save():
        ks = [i for i in ids if i in done]
        np.savez(out_path + '.tmp.npz', ids=np.array(ks, dtype=object), profiles=np.array(profiles),
                 sums=np.stack([done[i][0] for i in ks]) if ks else np.zeros((0, P, 3)),
                 cnts=np.stack([done[i][1] for i in ks]) if ks else np.zeros((0, 3)))
        os.replace(out_path + '.tmp.npz', out_path)
        if per_move:
            off = np.cumsum([0] + [len(moves[i][0]) for i in ks])
            cat = lambda j, dt: (np.concatenate([moves[i][j] for i in ks]).astype(dt) if ks else np.zeros((0, P), dt))
            np.savez(mpath + '.tmp.npz', ids=np.array(ks, dtype=object), offsets=off,
                     lp=cat(0, np.float16), top=cat(1, np.float16), rank=cat(2, np.int16),
                     move_idx=np.concatenate([moves[i][3] for i in ks]).astype(np.int16) if ks else np.zeros(0, np.int16))
            os.replace(mpath + '.tmp.npz', mpath)

    t0 = time.time()

    def batches(pool, chunk=200):
        """雙緩衝：GPU 處理這一批時，CPU 只先準備下一批（記憶體上限約 2 批，不會越堆越多）。
        11/16 的教訓：pool.imap 會讓 CPU 一路往前算，特徵堆在記憶體 → OOM。"""
        parts = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
        nxt = pool.map_async(game_inputs, [(sgfs[k], colors[k]) for k in parts[0]], chunksize=4) if parts else None
        for j, part in enumerate(parts):
            res = nxt.get()
            nxt = (pool.map_async(game_inputs, [(sgfs[k], colors[k]) for k in parts[j + 1]], chunksize=4)
                   if j + 1 < len(parts) else None)
            yield from zip(part, res)

    with Pool(10, maxtasksperchild=500) as pool:   # worker 定期重開，避免任何慢性累積
        for n, (k, x) in enumerate(batches(pool), 1):
            if x is None:
                done[ids[k]] = (np.zeros((P, 3), np.float32), np.zeros(3, int))
                moves[ids[k]] = (np.zeros((0, P)), np.zeros((0, P)), np.zeros((0, P)), np.zeros(0))
            else:
                if per_move:
                    lp, top, rnk = score_positions(model, metas, *x[:3], extra=True)
                    moves[ids[k]] = (lp, top, rnk, x[3])
                else:
                    lp = score_positions(model, metas, *x[:3])
                done[ids[k]] = game_summary(lp, x[3])
            if n % save_every == 0 or n == len(todo):
                save()
                el = time.time() - t0
                print('  %d/%d 盤  %.1f 分  預估剩 %.1f 分' % (n, len(todo), el / 60,
                                                        el / n * (len(todo) - n) / 60), flush=True)
    save()
    print('完成 %s（%d 盤）' % (out_path, len(done)), flush=True)


def make_train_groups(per_rank=80, seed=2027):
    """訓練玩家（排除 801 位驗證玩家，其中含 400 位 holdout）抽「同一位玩家、同一執色」10 盤一組，
    每等級 per_rank 組、每人一組。存 rank-packed/kg_train_games.csv。"""
    path = 'rank-packed/kg_train_games.csv'
    if os.path.exists(path):
        return pd.read_csv(path)
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    hold = set(open('rank-packed/kg_holdout_players.txt').read().split())
    assert hold <= valp
    t = meta[~meta['player_id'].isin(valp)]
    rng = np.random.default_rng(seed)
    rows = []
    for r in LEVELS:
        g = t[t['rank'] == r].groupby(['player_id', 'color']).size()
        g = g[g >= 10]
        cand = list(g.index)
        rng.shuffle(cand)
        used, pick = set(), []
        for p, c in cand:
            if p not in used:
                pick.append((p, c)); used.add(p)
            if len(pick) == per_rank:
                break
        assert len(pick) == per_rank, (r, len(pick))
        for p, c in pick:
            sel = t[(t.player_id == p) & (t.color == c)].sample(10, random_state=int(rng.integers(1e9)))
            rows += [(k, p, r, c) for k in sel['key']]
    df = pd.DataFrame(rows, columns=['key', 'player_id', 'rank', 'color'])
    df.to_csv(path, index=False)
    return df


def load_training_sgf(keys):
    keys = set(keys)
    out = {}
    for r in LEVELS:
        d = pd.read_csv(f'training/train_{r}.csv', usecols=['game_id', 'sgf_content'])
        d['key'] = r + '_' + d['game_id']
        out.update(d[d['key'].isin(keys)].set_index('key')['sgf_content'].to_dict())
    return out


def main_holdout():
    h = pd.read_csv('rank-packed/kg_holdout_games.csv')
    sgf = load_training_sgf(h['key'])
    run_games(list(h['key']), [sgf[k] for k in h['key']], list(h['color']), 'logs/kg_holdout.npz')


def main_train8k():
    h = make_train_groups()
    sgf = load_training_sgf(h['key'])
    run_games(list(h['key']), [sgf[k] for k in h['key']], list(h['color']), 'logs/kg_train8k.npz', per_move=True)


def opp(c):
    """目標玩家的執色 → 對手的執色。color 欄位已是實際顏色（Q13 驗證），棋譜經 go_fix 對調後也是實際顏色。"""
    return 'W' if c == 'B' else 'B'


def main_holdout_opp(per_rank=10, seed=7):
    """holdout 每等級抽 per_rank 位玩家（每人全部 10 盤）→ 只算對手那一方的落子。"""
    path = 'rank-packed/kg_holdout_opp_games.csv'
    h = pd.read_csv('rank-packed/kg_holdout_games.csv')
    if os.path.exists(path):
        sel = pd.read_csv(path)
    else:
        rng = np.random.default_rng(seed)
        ps = []
        for r in LEVELS:
            pl = sorted(h.loc[h['rank'] == r, 'player_id'].unique())
            ps += list(rng.choice(pl, per_rank, replace=False))
        sel = h[h['player_id'].isin(ps)]
        sel.to_csv(path, index=False)
    sgf = load_training_sgf(sel['key'])
    run_games(list(sel['key']), [sgf[k] for k in sel['key']], [opp(c) for c in sel['color']],
              'logs/kg_holdout_opp.npz', per_move=True)


def main_holdout_ext(per_rank=20, seed=11):
    """holdout 玩家每等級抽 per_rank 組（同一位玩家、同一執色），各補 10 盤「還沒用過」的同執色棋局，
    湊成每組 20 盤 → 可出 15/20 盤模擬題。holdout 玩家沒進過任何 CNN 訓練。"""
    path = 'rank-packed/kg_holdout_ext_games.csv'
    if os.path.exists(path):
        sel = pd.read_csv(path)
    else:
        meta = pd.read_csv('rank-packed/meta.csv')
        h = pd.read_csv('rank-packed/kg_holdout_games.csv')
        rest = meta[~meta['key'].isin(set(h['key']))]
        rng = np.random.default_rng(seed)
        rows = []
        for r in LEVELS:
            g = h[h['rank'] == r].groupby(['player_id', 'color']).size().index.tolist()
            ok = [(p, c) for p, c in g if ((rest.player_id == p) & (rest.color == c)).sum() >= 10]
            for k in rng.choice(len(ok), per_rank, replace=False):
                p, c = ok[k]
                add = rest[(rest.player_id == p) & (rest.color == c)].sample(10, random_state=int(rng.integers(1e9)))
                rows += [(kk, p, r, c) for kk in add['key']]
        sel = pd.DataFrame(rows, columns=['key', 'player_id', 'rank', 'color'])
        sel.to_csv(path, index=False)
    sgf = load_training_sgf(sel['key'])
    run_games(list(sel['key']), [sgf[k] for k in sel['key']], list(sel['color']), 'logs/kg_holdout_ext.npz', per_move=True)


def main_rank_test_opp():
    ids, sgfs, colors = [], [], []
    for split in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i))
                sgfs.append(r['sgf_%d' % i])
                colors.append(opp(r['color_%d' % i]))
    run_games(ids, sgfs, colors, 'logs/kg_rank_test_opp.npz')


def main_test2pools():
    """競賽一 test2 兩個池（候選 + 查詢）的目標玩家落子 → logs/kg_test2pools.npz。
    id：候選用 game_id，查詢用 question_id#i（和 player_fp2 的 gid_names 一致）。"""
    ids, sgfs, colors = [], [], []
    for split in ('public', 'private'):
        c = pd.read_csv(f'tests/player_identification_candidates2_{split}.csv', dtype=str, keep_default_na=False)
        ids += list(c['game_id']); sgfs += list(c['sgf_content']); colors += list(c['color'])
        q = pd.read_csv(f'tests/player_identification_test2_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in q.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i)); sgfs.append(r['sgf_%d' % i]); colors.append(r['color_%d' % i])
    run_games(ids, sgfs, colors, 'logs/kg_test2pools.npz')


def main_holdout_mixed():
    """黑白混合 holdout 裡「另一色的新棋局」的目標落子（原本那一色已在 kg_holdout*.npz）→ logs/kg_holdout_mixed_new.npz。"""
    g = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv')
    g = g[g['new'] == 1]
    sgf = load_training_sgf(g['key'])
    run_games(list(g['key']), [sgf[k] for k in g['key']], list(g['color']), 'logs/kg_holdout_mixed_new.npz')


def main_actsim(opp=False):
    """競賽二依玩家抽樣模擬題（rank-packed/kg_actsim_games.csv）的目標 / 對手落子 → logs/kg_actsim(_opp).npz。"""
    g = pd.read_csv('rank-packed/kg_actsim_games.csv')
    sgf = load_training_sgf(g['key'])
    cols = [('W' if c == 'B' else 'B') if opp else c for c in g['color']]
    run_games(list(g['key']), [sgf[k] for k in g['key']], cols, 'logs/kg_actsim%s.npz' % ('_opp' if opp else ''))


def main_train8k_opp():
    h = pd.read_csv('rank-packed/kg_train_games.csv')
    sgf = load_training_sgf(h['key'])
    run_games(list(h['key']), [sgf[k] for k in h['key']], [opp(c) for c in h['color']], 'logs/kg_train8k_opp.npz')


def main_preaz_probe():
    """300 盤 probe 棋局（logs/kg_probe.npz 的同一批）改用 preaz_ 的 10 個 profile → logs/kg_probe_preaz.npz。"""
    global PREAZ
    PREAZ = True
    d = np.load('logs/kg_probe.npz', allow_pickle=True)
    keys, colors = list(d['key']), list(d['color'])
    sgf = load_training_sgf(keys)
    run_games(keys, [sgf[k] for k in keys], colors, 'logs/kg_probe_preaz.npz')


def main_holdout_opp_rest():
    """holdout（4,000 + 補的 2,000 盤）中還沒算對手落子的 → logs/kg_holdout_opp2.npz。"""
    h = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])
    done = set(np.load('logs/kg_holdout_opp.npz', allow_pickle=True)['ids'])
    h = h[~h['key'].isin(done)]
    sgf = load_training_sgf(h['key'])
    run_games(list(h['key']), [sgf[k] for k in h['key']], [opp(c) for c in h['color']], 'logs/kg_holdout_opp2.npz')


def make_train_groups_b(per_rank=80, seed=2028):
    """第二批訓練玩家：排除驗證玩家與第一批（kg_train_games.csv）的玩家。"""
    path = 'rank-packed/kg_train_b_games.csv'
    if os.path.exists(path):
        return pd.read_csv(path)
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    first = set(pd.read_csv('rank-packed/kg_train_games.csv')['player_id'])
    t = meta[~meta['player_id'].isin(valp | first)]
    rng = np.random.default_rng(seed)
    rows = []
    for r in LEVELS:
        g = t[t['rank'] == r].groupby(['player_id', 'color']).size()
        cand = list(g[g >= 10].index)
        rng.shuffle(cand)
        used, pick = set(), []
        for p, c in cand:
            if p not in used:
                pick.append((p, c)); used.add(p)
            if len(pick) == per_rank:
                break
        for p, c in pick:
            sel = t[(t.player_id == p) & (t.color == c)].sample(10, random_state=int(rng.integers(1e9)))
            rows += [(k, p, r, c) for k in sel['key']]
    df = pd.DataFrame(rows, columns=['key', 'player_id', 'rank', 'color'])
    df.to_csv(path, index=False)
    return df


def main_train8k_b(opp_side=False):
    h = make_train_groups_b()
    sgf = load_training_sgf(h['key'])
    cols = [opp(c) for c in h['color']] if opp_side else list(h['color'])
    run_games(list(h['key']), [sgf[k] for k in h['key']], cols,
              'logs/kg_train8k_b_opp.npz' if opp_side else 'logs/kg_train8k_b.npz')


def main_rank_test():
    ids, sgfs, colors = [], [], []
    for split in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i))
                sgfs.append(r['sgf_%d' % i])
                colors.append(r['color_%d' % i])
    run_games(ids, sgfs, colors, 'logs/kg_rank_test.npz')


if __name__ == '__main__':
    if sys.argv[1] == 'probe':
        probe()
    elif sys.argv[1] == 'holdout':
        main_holdout()
    elif sys.argv[1] == 'holdout_mixed':
        main_holdout_mixed()
    elif sys.argv[1] == 'actsim':
        main_actsim(False)
    elif sys.argv[1] == 'actsim_opp':
        main_actsim(True)
    elif sys.argv[1] == 'ranktest':
        main_rank_test()
    elif sys.argv[1] == 'train8k':
        main_train8k()
    elif sys.argv[1] == 'preaz_probe':
        main_preaz_probe()
    elif sys.argv[1] == 'holdout_opp_rest':
        main_holdout_opp_rest()
    elif sys.argv[1] == 'train8k_b':
        main_train8k_b()
    elif sys.argv[1] == 'train8k_b_opp':
        main_train8k_b(opp_side=True)
    elif sys.argv[1] == 'test2pools':
        main_test2pools()
    elif sys.argv[1] == 'train8k_opp':
        main_train8k_opp()
    elif sys.argv[1] == 'holdout_ext':
        main_holdout_ext()
    elif sys.argv[1] == 'holdout_opp':
        main_holdout_opp()
    elif sys.argv[1] == 'ranktest_opp':
        main_rank_test_opp()

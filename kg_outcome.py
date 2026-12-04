"""競賽二：用 KataGo 最強網路（kata1）評估每盤「最後一手之後」的局面 → 推估目標玩家這盤的勝率與領先目數。

SGF 沒有結果（RE 已移除）、大多以投子結束；最後局面的勝率應接近 0 或 1。讓子棋經 go_fix（補讓子石、黑白對調），color 是實際執色。
資料：第一批訓練 8,000 盤、holdout 6,000 盤、競賽二測試題 1 萬盤（id = question_id#i）。
  python kg_outcome.py   → logs/kg_outcome.npz（ids、win_t 目標勝率、lead_t 目標領先目數、n_moves）
"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

import kg_rank as K
from go_fix import parse_game
from kg_quality import load_model

OUT = 'logs/kg_outcome.npz'


def final_input(args):
    from katago.game.board import Board
    from katago.game.gamestate import GameState
    sgf, color = args
    try:
        feat = K._features()
        hd, stones, moves = parse_game(sgf)
        rules = dict(GameState.RULES_JAPANESE)
        rules['whiteKomi'] = 6.5 if hd == 0 else 0.5
        gs = GameState(19, rules)
        for r, c in stones:
            gs.board.set_stone(Board.BLACK, gs.board.loc(c, r))
        if stones:
            gs.board.set_pla(Board.WHITE)
            gs.boards = [gs.board.copy()]
        n = 0
        for c, mv in moves:
            pla = Board.BLACK if c == 'b' else Board.WHITE
            if gs.board.pla != pla:
                gs.board.set_pla(pla)
            gs.play(pla, Board.PASS_LOC if mv is None else gs.board.loc(mv[1], mv[0]))
            n += 1
        target = Board.BLACK if color == 'B' else Board.WHITE
        b, g = gs.get_input_features(feat)
        return b[0].astype(np.uint8), g[0], gs.board.pla == target, n
    except Exception:
        return None


@torch.no_grad()
def main():
    ids, sgfs, colors = [], [], []
    g = pd.concat([pd.read_csv('rank-packed/kg_train_games.csv'), pd.read_csv('rank-packed/kg_holdout_games.csv'),
                   pd.read_csv('rank-packed/kg_holdout_ext_games.csv')], ignore_index=True)
    sgf = K.load_training_sgf(g['key'])
    ids += list(g['key']); sgfs += [sgf[k] for k in g['key']]; colors += list(g['color'])
    for split in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i)); sgfs.append(r['sgf_%d' % i]); colors.append(r['color_%d' % i])
    print('共 %d 盤' % len(ids), flush=True)
    t0 = time.time()
    with Pool(int(os.environ.get('OUTCOME_PROCS', 4))) as pool:
        res = pool.map(final_input, list(zip(sgfs, colors)), chunksize=32)
    print('重播完成 %.1f 分；失敗 %d 盤' % ((time.time() - t0) / 60, sum(r is None for r in res)), flush=True)
    model = load_model()
    ok = [i for i, r in enumerate(res) if r is not None]
    win = np.full(len(ids), np.nan, np.float32); lead = np.full(len(ids), np.nan, np.float32); nmv = np.zeros(len(ids), np.int32)
    for s in range(0, len(ok), 256):
        ix = ok[s:s + 256]
        b = torch.from_numpy(np.stack([res[i][0] for i in ix])).cuda().float()
        gl = torch.from_numpy(np.stack([res[i][1] for i in ix])).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o = model(b, gl)
        out = model.postprocess_output(o)[0]
        w = torch.softmax(out[1].float(), 1)[:, 0].cpu().numpy()      # 輪到的一方勝率
        ld = out[10].float().cpu().numpy().reshape(-1)                 # 輪到的一方領先目數
        tgt = np.array([res[i][2] for i in ix])
        win[ix] = np.where(tgt, w, 1 - w); lead[ix] = np.where(tgt, ld, -ld)
        nmv[ix] = [res[i][3] for i in ix]
    np.savez(OUT, ids=np.array(ids, dtype=object), win_t=win, lead_t=lead, n_moves=nmv)
    print('完成 %s（%.1f 分）' % (OUT, (time.time() - t0) / 60), flush=True)


if __name__ == '__main__':
    main()

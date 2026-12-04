"""每盤棋 → 前 T 手的著手序列（給學習式 embedding 用）。棋譜先經過 go_fix。

每一手：落點（0..360，pass=361，沒有這手=362）、下這手的人（1=黑 0=白）、
落子前周圍 5×5 菱形棋形（相對於下這手的人：我方/對方/空/盤外，8 種對稱正規化後雜湊到 0..65520）。

  python go_seq.py            # 全部訓練資料 → seq-data/train_seq.npz（6 程序、低優先權）
  SEQ_T=384 SEQ_OUT=seq-data/train_seq_full.npz python go_seq.py   # 整盤版（前 384 手）
"""
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sgfmill import boards

from go_fix import parse_game
from go_patterns import OFF5, PERM5, _canon

T = 128
PAT_BUCKETS = 65521
PAD_LOC, PASS_LOC = 362, 361


def game_seq(sgf, T=T):
    hd, stones, moves = parse_game(sgf)
    loc = np.full(T, PAD_LOC, np.int16)
    pat = np.zeros(T, np.uint16)
    mover = np.zeros(T, np.int8)
    b = boards.Board(19)
    for r, c in stones:
        b.play(18 - r, c, 'b')
    for i, (c, mv) in enumerate(moves[:T]):
        mover[i] = c == 'b'
        if mv is None:
            loc[i] = PASS_LOC
            continue
        r, col = 18 - mv[0], mv[1]
        st = []
        for dr, dc in OFF5:
            rr, cc = r + dr, col + dc
            if 0 <= rr < 19 and 0 <= cc < 19:
                v = b.get(rr, cc)
                st.append(0 if v is None else (1 if v == c else 2))
            else:
                st.append(3)
        pat[i] = _canon(st, PERM5) % PAT_BUCKETS
        loc[i] = mv[0] * 19 + mv[1]
        try:
            b.play(r, col, c)
        except ValueError:
            break
    return loc, pat, mover, hd


def _job(s):
    return game_seq(s, int(os.environ.get('SEQ_T', T)))


def build(sgfs, procs=6):
    with Pool(procs) as pool:
        res = pool.map(_job, sgfs, chunksize=256)
    return (np.stack([r[0] for r in res]), np.stack([r[1] for r in res]),
            np.stack([r[2] for r in res]), np.array([r[3] for r in res], np.int8))


def main():
    os.makedirs('seq-data', exist_ok=True)
    t0 = time.time()
    df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob('training/train_*.csv'))], ignore_index=True)
    loc, pat, mover, hd = build(df['sgf_content'].tolist(), int(os.environ.get('SEQ_PROCS', 6)))
    np.savez(os.environ.get('SEQ_OUT', 'seq-data/train_seq.npz'), loc=loc, pat=pat, mover=mover, hd=hd,
             player=df['player_id'].values.astype(str), color=df['color'].values.astype(str),
             rank=df['rank'].values.astype(str), key=(df['rank'] + '_' + df['game_id']).values.astype(str))
    print('完成 %d 盤，%.1f 分' % (len(df), (time.time() - t0) / 60))


if __name__ == '__main__':
    main()

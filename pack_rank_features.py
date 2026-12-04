"""把官方 baseline 抽好的 webdataset 分片（rank-features/{train,val}/*.tar.gz）重新打包成
一個 bit-packed 的大陣列，方便按玩家切分、抽子集、隨機讀取。

輸出（rank-packed/）：
  feats.npy    (N, 22563) uint8，每列是一盤棋的 500×19×19 個 0/1 值用 np.packbits 壓成 bit
  meta.csv     第 i 列對應 feats 第 i 列：key, player_id, rank, rank_idx, color, hd, n_moves
  val_players.txt  驗證玩家名單（每個等級各 10% 的玩家，seed 42）

用法：python pack_rank_features.py
"""
import glob
import io
import os
import re
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import webdataset as wds

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
OUT = './rank-packed'
ROW_BYTES = (500 * 19 * 19 + 7) // 8  # 22563
SEED = 42
VAL_FRAC = 0.10


def pack_shard(path):
    keys, rows = [], []
    for s in wds.WebDataset(path, shardshuffle=False):
        feat = np.load(io.BytesIO(s['features.npy']))
        rows.append(np.packbits(feat.reshape(-1)))
        keys.append(s['__key__'])
    return keys, np.stack(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    # 1) 訓練 CSV 的 metadata：key = 等級_game_id（和分片的 __key__ 一樣）
    df = pd.concat([pd.read_csv(p) for p in sorted(glob.glob('training/train_*.csv'))],
                   ignore_index=True)
    df['key'] = df['rank'] + '_' + df['game_id']
    df['hd'] = df['sgf_content'].str.extract(r'HD\[(\d+)\]')[0].fillna(0).astype(int)
    df['n_moves'] = df['sgf_content'].str.count(r';[BW]\[')
    df['rank_idx'] = df['rank'].map({r: i for i, r in enumerate(LEVELS)})
    meta_by_key = df.set_index('key')[['player_id', 'rank', 'rank_idx', 'color', 'hd', 'n_moves']]
    del df

    # 2) 驗證玩家：每個等級各抽 10% 的玩家
    rng = np.random.default_rng(SEED)
    val_players = []
    for r in LEVELS:
        ps = np.array(sorted(meta_by_key.loc[meta_by_key['rank'] == r, 'player_id'].unique()))
        k = int(round(len(ps) * VAL_FRAC))
        val_players += list(rng.choice(ps, size=k, replace=False))
    with open(f'{OUT}/val_players.txt', 'w') as f:
        f.write('\n'.join(sorted(val_players)) + '\n')
    print('驗證玩家 %d 位' % len(val_players), flush=True)

    # 3) 平行解開分片、bit-pack、依序寫入大陣列
    shards = sorted(glob.glob('rank-features/val/*.tar.gz')) + \
             sorted(glob.glob('rank-features/train/*.tar.gz'))
    N = len(meta_by_key)
    mm = np.lib.format.open_memmap(f'{OUT}/feats.npy', mode='w+', dtype=np.uint8,
                                   shape=(N, ROW_BYTES))
    all_keys, pos = [], 0
    with Pool(12) as pool:
        for i, (keys, rows) in enumerate(pool.imap(pack_shard, shards, chunksize=1)):
            mm[pos:pos + len(rows)] = rows
            pos += len(rows)
            all_keys += keys
            if (i + 1) % 100 == 0:
                print('  %d/%d 分片  %d 盤  %.1f 分' % (i + 1, len(shards), pos,
                                                   (time.time() - t0) / 60), flush=True)
    mm.flush()
    assert pos == N, (pos, N)
    meta = meta_by_key.loc[all_keys].reset_index()
    meta.to_csv(f'{OUT}/meta.csv', index=False)
    print('完成：%d 盤，%.1f GB，%.1f 分' % (N, os.path.getsize(f'{OUT}/feats.npy') / 1e9,
                                       (time.time() - t0) / 60))


if __name__ == '__main__':
    main()

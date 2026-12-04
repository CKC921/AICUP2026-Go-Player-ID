"""用 rank_v2 訓練好的 CNN 替任意棋局估等級 log 機率（CPU 版，不占 GPU）。
  python rank_games_cpu.py E4_hd test2   → runs/E4_hd/test2_game_logp.npz（競賽一 test2 兩個池的全部棋局）
"""
import json
import re
import sys
import time
from argparse import Namespace
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import rank_v2
from network import GoRankResNet


def collect_test2():
    sgfs, colors, ids = [], [], []
    for split in ('public', 'private'):
        c = pd.read_csv(f'tests/player_identification_candidates2_{split}.csv', dtype=str, keep_default_na=False)
        for g, s, col in zip(c['game_id'], c['sgf_content'], c['color']):
            ids.append(g); sgfs.append(s); colors.append(col)
        q = pd.read_csv(f'tests/player_identification_test2_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in q.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i)); sgfs.append(r['sgf_%d' % i]); colors.append(r['color_%d' % i])
    return ids, sgfs, colors


def collect_ranktest():
    sgfs, colors, ids = [], [], []
    for split in ('public', 'private'):
        q = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in q.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i)); sgfs.append(r['sgf_%d' % i]); colors.append(r['color_%d' % i])
    return ids, sgfs, colors


def main(tag, what):
    a = json.load(open(f'runs/{tag}/args.json'))
    args = Namespace(**a)
    torch.set_num_threads(int(__import__('os').environ.get('OMP_NUM_THREADS', 12)))
    rank_v2.DEVICE = torch.device('cpu')
    rank_v2.SHIFTS = None
    model = GoRankResNet(in_channels=rank_v2.in_channels(args))
    model.load_state_dict(torch.load(f'runs/{tag}/best.pth', map_location='cpu'))
    model.eval()
    ids, sgfs, colors = collect_test2() if what == 'test2' else collect_ranktest()
    t0 = time.time()
    with Pool(int(__import__('os').environ.get('OMP_NUM_THREADS', 12))) as pool:
        feats = pool.map(rank_v2._feat, sgfs, chunksize=32)
    print('特徵 %d 盤 %.1f 分' % (len(feats), (time.time() - t0) / 60), flush=True)
    out = np.zeros((len(ids), 10), np.float32)
    B = 64
    with torch.no_grad():
        for s in range(0, len(ids), B):
            packed = torch.from_numpy(np.stack(feats[s:s + B]))
            cb = torch.tensor([c == 'B' for c in colors[s:s + B]])
            hd = torch.tensor([int((re.search(r'HD\[(\d+)\]', x) or [0, 0])[1]) for x in sgfs[s:s + B]])
            x = rank_v2.build_input(packed, cb, hd, args)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                lo = model(x)
            out[s:s + B] = F.log_softmax(lo.float(), 1).numpy()
            if (s // B) % 50 == 0:
                print('  %d/%d  %.1f 分' % (s, len(ids), (time.time() - t0) / 60), flush=True)
    np.savez(f'runs/{tag}/{what}_game_logp.npz', ids=np.array(ids, dtype=object), logp=out)
    print('完成 %.1f 分' % ((time.time() - t0) / 60))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

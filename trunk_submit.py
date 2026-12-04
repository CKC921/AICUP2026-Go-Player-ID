"""競賽一：在目前組合上疊主幹特徵（lda-32），產生提交檔 + validate（不上傳）。

LDA 只用第一批 8,000 盤（800 位訓練玩家）學，和 trunk_id_check2.py 的模擬一致；
權重（w_r、w_t）取 trunk_id_check2 在 holdout 模擬上 lda-32 的全體最佳值。
  python trunk_submit.py cnn   # 棋力過濾 = E4 CNN（目前上傳版的過濾）→ submission_player_T.csv
  python trunk_submit.py d     # 棋力過濾 = KataGo（D，需要 logs/kg_test2pools_logp.npz）→ submission_player_DT.csv
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

import player_fp2 as F
from trunk_id_check import Transform

DIM = 32
EMB = 'runs-emb/ENS_A3_A4_A6_A7_A8/test2_emb.npz'


def lda_npz():
    out = 'logs/trunk_lda%d_test2pools.npz' % DIM
    tz = np.load('logs/kg_trunk.npz', allow_pickle=True)
    T = dict(zip(tz['ids'], tz['feat'][:, :384].astype(np.float32)))
    tr = pd.read_csv('rank-packed/kg_train_games.csv'); tr = tr[tr['key'].isin(T)]
    tf = Transform('lda', DIM).fit(np.stack([T[k] for k in tr['key']]), tr['player_id'].values)
    t2 = np.load('logs/kg_trunk_test2pools.npz', allow_pickle=True)
    X = t2['feat'][:, :384].astype(np.float32)
    zero = (np.abs(X).sum(1) == 0).sum()
    np.savez(out, ids=t2['ids'], emb=tf(X).astype(np.float32))
    print('test2 兩池主幹特徵 %d 盤（其中全零 %d 盤）→ %s' % (len(X), zero, out), flush=True)
    return out


def main(kind):
    res = json.load(open('logs/trunk_id_check2.json'))
    wr, _, wt = res['CNN' if kind == 'cnn' else 'KataGo']['lda-%d' % DIM]['best']
    rank_npz = 'runs/E4_hd/test2_game_logp.npz' if kind == 'cnn' else 'logs/kg_test2pools_logp.npz'
    out = 'submission_player_T.csv' if kind == 'cnn' else 'submission_player_DT.csv'
    spec2 = 'h20i:1,p5i:2,mi:4,r5:%g,e:20,t:%g' % (wr, wt)
    print('test2 設定：%s（棋力 %s）' % (spec2, rank_npz), flush=True)
    F.main_predict('h20i:1,p5i:2,mi:12', out, spec2, rank_npz, 'cslsc_k10_a0.5', EMB, lda_npz())
    v = subprocess.run([sys.executable, 'validate_submission.py', 'player', out], capture_output=True, text=True).stdout
    print(v, flush=True)
    open('logs/%s_validate.txt' % out[:-4], 'w').write(v)
    a = pd.read_csv(out).merge(pd.read_csv('submission_player_ENS_A3_A4_A6_A7_A8.csv'), on='question_id', suffixes=('', '_old'))
    for pre in ('pub_', 'priv_', 'pub2_', 'priv2_'):   # 'pub_' 不會比對到 'pub2_'
        m = a['question_id'].str.startswith(pre)
        print('  %-6s 和目前上傳版 top_1 不同：%d / %d' % (pre, (a['top_1'][m] != a['top_1_old'][m]).sum(), m.sum()), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])

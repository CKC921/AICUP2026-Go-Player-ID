"""競賽一：主幹特徵第二版提交檔（黑白混合模擬通過後）。不上傳。

轉換 = L7607c-32：(b) 訓練玩家 45,448 盤（7,607 人，黑白都有）學 LDA-32，學之前黑、白各自減掉平均；
測試題每盤依自己的執色減掉對應平均後轉換。比對 = 合併（玩家向量 = 所有棋局向量平均）。
權重 = trunk_mixed_check 在黑白混合模擬上 L7607c-32-合併 的全體最佳（w_r、w_t）。
  python trunk_submit2.py   → submission_player_T2.csv + validate；另印模擬與測試題 top_1 變動比例
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

import player_fp2 as F
from trunk_id_check import Transform
from trunk_mixed_check import color_center, load_feats

KEY = 'L7607c-32-合併'
EMB = 'runs-emb/ENS_A3_A4_A6_A7_A8/test2_emb.npz'
OUT = 'submission_player_T2.csv'


def test2_colors():
    col = {}
    for split in ('public', 'private'):
        c = pd.read_csv(f'tests/player_identification_candidates2_{split}.csv', dtype=str, keep_default_na=False)
        col.update(zip(c['game_id'], c['color']))
        q = pd.read_csv(f'tests/player_identification_test2_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in q.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                col['%s#%d' % (r['question_id'], i)] = r['color_%d' % i]
    return col


def main():
    res = json.load(open('logs/trunk_mixed_check.json'))
    wr, wt = res[KEY]['best']
    Tp = load_feats('logs/kg_trunk_trainpl.npz')
    trp = pd.read_csv('rank-packed/kg_trunk_trainpl_games.csv'); trp = trp[trp['key'].isin(Tp)]
    Xp = np.stack([Tp[k] for k in trp['key']]); cp = trp['color'].values
    Xc, means = color_center(Xp, cp)
    tf = Transform('lda', 32).fit(Xc, trp['player_id'].values)
    t2 = np.load('logs/kg_trunk_test2pools.npz', allow_pickle=True)
    col = test2_colors()
    c2 = np.array([col[i] for i in t2['ids']])
    X2, _ = color_center(t2['feat'][:, :384].astype(np.float32), c2, means)
    Z = tf(X2)
    isb = c2 == 'B'
    w = Z[isb].mean(0) - Z[~isb].mean(0)
    print('test2 兩池 %d 盤（黑 %d、白 %d）；轉換後黑白平均差的長度 %.3f（每盤向量長度 %.2f）' % (
        len(Z), isb.sum(), (~isb).sum(), np.linalg.norm(w), np.linalg.norm(Z, axis=1).mean()), flush=True)
    npz = 'logs/trunk_L7607c32_test2pools.npz'
    np.savez(npz, ids=t2['ids'], emb=Z.astype(np.float32))
    spec2 = 'h20i:1,p5i:2,mi:4,r5:%g,e:20,t:%g' % (wr, wt)
    print('test2 設定：%s' % spec2, flush=True)
    F.main_predict('h20i:1,p5i:2,mi:12', OUT, spec2, 'runs/E4_hd/test2_game_logp.npz', 'cslsc_k10_a0.5', EMB, npz)
    v = subprocess.run([sys.executable, 'validate_submission.py', 'player', OUT], capture_output=True, text=True).stdout
    print(v, flush=True)
    open('logs/%s_validate.txt' % OUT[:-4], 'w').write(v)
    a = pd.read_csv(OUT).merge(pd.read_csv('submission_player_ENS_A3_A4_A6_A7_A8.csv'), on='question_id', suffixes=('', '_old'))
    for pre in ('pub_', 'priv_', 'pub2_', 'priv2_'):
        m = a['question_id'].str.startswith(pre)
        print('  %-6s 和目前上傳版 top_1 不同：%d / %d（%.0f%%）' % (
            pre, (a['top_1'][m] != a['top_1_old'][m]).sum(), m.sum(), 100 * (a['top_1'][m] != a['top_1_old'][m]).mean()), flush=True)


if __name__ == '__main__':
    main()

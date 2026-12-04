"""競賽一 C5 通過後：原測試集也改用 HL64（設定取 orig_eval3 較難版全體最佳），test2 = TD_HL64W。不上傳。
  python orig_hl_submit.py → submission_player_TD_HL64WO.csv
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

import player_fp2 as F
from hl_embed import build_hl
from trunk_embed import unit


def main():
    r = json.load(open('logs/orig_eval3.json')); wh, wl = r['hard']['best']
    assert wh == 0, '設定含 H2d64，需要另外合併 H2d64 向量'
    ids, cols = [], []
    for split in ('public', 'private'):
        c = pd.read_csv(f'tests/player_identification_candidates_{split}.csv', dtype=str, keep_default_na=False, usecols=['game_id', 'color'])
        ids += list(c['game_id']); cols += list(c['color'])
        q = pd.read_csv(f'tests/player_identification_test_{split}.csv', dtype=str, keep_default_na=False)
        for _, row in q.iterrows():
            for i in range(1, int(row['num_games']) + 1):
                ids.append('%s#%d' % (row['question_id'], i)); cols.append(row['color_%d' % i])
    E = build_hl('HL64')(ids, cols, ['logs/trunk_moves_origtest'], mm='logs/trunk_moves_cache_origHL.npy', chunk=20000)
    ok = np.isfinite(E).all(1)
    print('原測試集 HL64 向量 %d / %d 盤' % (ok.sum(), len(ids)), flush=True)
    t2 = np.load('logs/trunk_head_HL64_t2.npz', allow_pickle=True)
    np.savez('logs/trunk_hl64_all.npz', ids=np.concatenate([np.array(ids, dtype=object)[ok], t2['ids']]), emb=np.concatenate([unit(E[ok]), t2['emb']]))
    out = 'submission_player_TD_HL64WO.csv'
    F.main_predict('h20i:1,p5i:2,mi:12,u:%g' % wl, out, 'h20i:1,p5i:2,mi:4,r5:1.6,e:20,u:32', 'logs/kg_test2pools_logp.npz',
                   'cslsc_k10_a0.5', 'runs-emb/ENS_A3_A4_A6_A7_A8/test2_emb.npz', None, 'logs/trunk_hl64_all.npz')
    v = subprocess.run([sys.executable, 'validate_submission.py', 'player', out], capture_output=True, text=True).stdout
    print(v, flush=True); open('logs/submission_player_TD_HL64WO_validate.txt', 'w').write(v)
    for ref in ('submission_player_TD_HL64W.csv', 'best_backup/submission_player_TD_ORIG.csv'):
        a = pd.read_csv(out).merge(pd.read_csv(ref), on='question_id', suffixes=('', '_r'))
        for pre in ('pub_', 'priv_', 'pub2_', 'priv2_'):
            k = a['question_id'].str.startswith(pre)
            print('  %-6s 和 %s top_1 不同 %.3f' % (pre, ref.split('/')[-1], (a['top_1'][k] != a['top_1_r'][k]).mean()), flush=True)
    print('模擬 top_1 變動（最佳 vs 基準）：原本版 %.3f、較難版 %.3f' % (r['orig']['top1_change_best_vs_base'], r['hard']['top1_change_best_vs_base']), flush=True)


if __name__ == '__main__':
    main()

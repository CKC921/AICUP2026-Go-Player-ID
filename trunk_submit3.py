"""競賽一：主幹特徵 head（+ L7607c-32）提交檔。權重取 trunk_eval 的全體最佳。不上傳。
  python trunk_submit3.py H1 submission_player_T3.csv
"""
import json
import subprocess
import sys

import pandas as pd

import player_fp2 as F

EMB = 'runs-emb/ENS_A3_A4_A6_A7_A8/test2_emb.npz'
L_T2 = 'logs/trunk_L7607c32_test2pools.npz'


def main(tag, out):
    res = json.load(open('logs/trunk_eval_%s.json' % tag))
    key = '%s+L7607c-32' % tag
    if res[key]['cv'] < res[tag]['cv']:
        key = tag
    wr, wt, w0 = res[key]['best']
    spec2 = 'h20i:1,p5i:2,mi:4,r5:%g,e:20,u:%g' % (wr, wt) + (',t:%g' % w0 if w0 else '')
    print('採用 %s（交叉驗證 %.4f、比 T2 %+.4f；模擬 top_1 和 T2 不同 %.3f）；test2 設定 %s' % (
        key, res[key]['cv'], res[key]['gain_vs_T2'], res[key].get('sim_top1_change_vs_T2', float('nan')), spec2), flush=True)
    F.main_predict('h20i:1,p5i:2,mi:12', out, spec2, 'runs/E4_hd/test2_game_logp.npz', 'cslsc_k10_a0.5', EMB,
                   L_T2 if w0 else None, 'logs/trunk_head_%s_t2.npz' % tag)
    v = subprocess.run([sys.executable, 'validate_submission.py', 'player', out], capture_output=True, text=True).stdout
    print(v, flush=True)
    open('logs/%s_validate.txt' % out[:-4], 'w').write(v)
    a = pd.read_csv(out).merge(pd.read_csv('submission_player_T2.csv'), on='question_id', suffixes=('', '_t2'))
    for pre in ('pub_', 'priv_', 'pub2_', 'priv2_'):
        m = a['question_id'].str.startswith(pre)
        print('  %-6s 和 T2（目前上傳版）top_1 不同：%d / %d（%.1f%%）' % (
            pre, (a['top_1'][m] != a['top_1_t2'][m]).sum(), m.sum(), 100 * (a['top_1'][m] != a['top_1_t2'][m]).mean()), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

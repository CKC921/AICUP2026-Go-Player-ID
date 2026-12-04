"""競賽一目標版本：主幹特徵 head + L7607c-32 + KataGo 棋力過濾（D）。權重取 TRUNK_EVAL_KG 評估的全體最佳。不上傳。
需要 logs/kg_test2pools_logp.npz（d_final_mixed.py 產生：test2 兩池每盤的 KataGo 等級 log 機率）。
  python trunk_submit4.py H2b logs/trunk_eval_H2b_H1b_kg.json submission_player_TD_H2b.csv
"""
import json
import subprocess
import sys

import pandas as pd

import player_fp2 as F

EMB = __import__('os').environ.get('TRUNK_SUBMIT_EMB', 'runs-emb/ENS_A3_A4_A6_A7_A8/test2_emb.npz')
L_T2 = 'logs/trunk_L7607c32_test2pools.npz'
KG = 'logs/kg_test2pools_logp.npz'


def main(tag, ev, out):
    res = json.load(open(ev))
    key = '%s+L7607c-32' % tag
    wr, wt, w0 = res[key]['best']
    spec2 = 'h20i:1,p5i:2,mi:4,r5:%g,e:20,u:%g' % (wr, wt) + (',t:%g' % w0 if w0 else '')
    print('目標版本 %s + KataGo 過濾（混合模擬交叉驗證 %.4f；模擬 top_1 和 T2 設定不同 %.3f）；test2 設定 %s' % (
        key, res[key]['cv'], res[key].get('sim_top1_change_vs_T2', float('nan')), spec2), flush=True)
    F.main_predict('h20i:1,p5i:2,mi:12', out, spec2, KG, 'cslsc_k10_a0.5', EMB, L_T2 if w0 else None,
                   'logs/trunk_head_%s_t2.npz' % tag)
    v = subprocess.run([sys.executable, 'validate_submission.py', 'player', out], capture_output=True, text=True).stdout
    print(v, flush=True)
    open('logs/%s_validate.txt' % out[:-4], 'w').write(v)
    for ref in ('submission_player_T2.csv', 'submission_player_T_H2b.csv'):
        a = pd.read_csv(out).merge(pd.read_csv(ref), on='question_id', suffixes=('', '_r'))
        for pre in ('pub2_', 'priv2_'):
            m = a['question_id'].str.startswith(pre)
            print('  %-6s 和 %s top_1 不同：%d / %d（%.1f%%）' % (
                pre, ref, (a['top_1'][m] != a['top_1_r'][m]).sum(), m.sum(), 100 * (a['top_1'][m] != a['top_1_r'][m]).mean()), flush=True)
        o = a[~a['question_id'].str.contains('2_')]
        print('  原測試集和 %s top_1 不同：%d / %d' % (ref, (o['top_1'] != o['top_1_r']).sum(), len(o)), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])

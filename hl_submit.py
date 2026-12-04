"""競賽一：test2 換成某個 head 的最佳組合（可不加 L），原測試集列沿用 TD_ORIG。不上傳。
  python hl_submit.py <head_t2.npz> <eval_json> <key> <out.csv>
  例：python hl_submit.py logs/trunk_head_HL64_t2.npz logs/trunk_eval_H2d64_HL64_kg.json HL64 submission_player_TD_HL64.csv
"""
import json
import subprocess
import sys

import pandas as pd

import player_fp2 as F
from trunk_submit4 import EMB, KG, L_T2


def main(head, ev, key, out):
    wr, wt, w0 = json.load(open(ev))[key]['best']
    spec2 = 'h20i:1,p5i:2,mi:4,r5:%g,e:20,u:%g' % (wr, wt) + (',t:%g' % w0 if w0 else '')
    print('test2 設定 %s（%s）' % (spec2, key), flush=True)
    raw = out.replace('.csv', '_raw.csv')
    F.main_predict('h20i:1,p5i:2,mi:12', raw, spec2, KG, 'cslsc_k10_a0.5', EMB, L_T2 if w0 else None, head)
    new, orig = pd.read_csv(raw), pd.read_csv(__import__('os').environ.get('HL_ORIG_SRC', 'best_backup/submission_player_TD_ORIG.csv'))  # 原測試集列的來源
    is2 = new['question_id'].str.contains('2_').values
    o = orig.set_index('question_id')
    fin = pd.concat([new[is2], o.loc[new['question_id'][~is2]].reset_index()]).set_index('question_id').loc[new['question_id']].reset_index()
    fin.to_csv(out, index=False)
    v = subprocess.run([sys.executable, 'validate_submission.py', 'player', out], capture_output=True, text=True).stdout
    print(v, flush=True); open('logs/%s_validate.txt' % out[:-4], 'w').write(v)
    m = fin.merge(orig, on='question_id', suffixes=('', '_r'))
    for pre in ('pub2_', 'priv2_', 'pub_', 'priv_'):
        k = m['question_id'].str.startswith(pre)
        print('  %-6s 和 TD_ORIG top_1 不同：%d / %d（%.1f%%）' % (pre, (m['top_1'][k] != m['top_1_r'][k]).sum(), k.sum(),
                                                         100 * (m['top_1'][k] != m['top_1_r'][k]).mean()), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:5])

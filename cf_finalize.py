"""競賽一候選池微調的提交檔（不上傳）：test2 public 題用 public 池 head、private 題用 private 池 head（絕不混用），
權重取混合模擬評估的全體最佳；原測試集列沿用 TD_ORIG。
  python cf_finalize.py <tag> <pub_tag> <priv_tag> <eval_json> <out.csv>
"""
import subprocess
import sys

import numpy as np
import pandas as pd

import trunk_submit4 as S


def main(tag, pub, priv, ev, out):
    a = np.load('logs/trunk_head_%s_t2.npz' % pub, allow_pickle=True); b = np.load('logs/trunk_head_%s_t2.npz' % priv, allow_pickle=True)
    ea, eb = dict(zip(a['ids'], a['emb'])), dict(zip(b['ids'], b['emb']))
    ids = list(a['ids'])
    E = np.stack([ea[k] if k.startswith('pub2_') else eb[k] for k in ids])
    assert all(k.startswith('pub2_') or k.startswith('priv2_') for k in ids)
    np.savez('logs/trunk_head_%s_t2.npz' % tag, ids=np.array(ids, dtype=object), emb=E)
    tmp = out.replace('.csv', '_raw.csv')
    S.main(tag, ev, tmp)
    new, orig = pd.read_csv(tmp), pd.read_csv('submission_player_TD_ORIG.csv')
    is2 = new['question_id'].str.contains('2_')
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
    main(*sys.argv[1:6])

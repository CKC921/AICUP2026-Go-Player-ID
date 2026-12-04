"""把多個主幹特徵 head 的每盤向量組合起來（各自 normalize 後串接、除以 √k → 餘弦 = 各 head 餘弦的平均）。
  python head_ens.py HENS H2d_384 HS1 HS2 HS3   → logs/trunk_head_HENS_{hm,t2}.npz
"""
import sys

import numpy as np


def main(out, tags):
    """tags 可寫成「名稱:權重」（例如 H2d64:1 K1:0.5）→ 餘弦 = 各 head 餘弦的加權平均。"""
    ws = [float(t.split(':')[1]) if ':' in t else 1.0 for t in tags]
    tags = [t.split(':')[0] for t in tags]
    for suf in ('hm', 't2'):
        ids, parts = None, []
        for t in tags:
            z = np.load('logs/trunk_head_%s_%s.npz' % (t, suf), allow_pickle=True)
            if ids is None:
                ids = z['ids']
            assert (z['ids'] == ids).all(), (t, suf)
            e = z['emb'].astype(np.float32)
            parts.append(np.sqrt(ws[len(parts)]) * e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9))
        np.savez('logs/trunk_head_%s_%s.npz' % (out, suf), ids=ids, emb=np.concatenate(parts, 1) / np.sqrt(sum(ws)))
        print('輸出 logs/trunk_head_%s_%s.npz（%d 個 head）' % (out, suf, len(tags)), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])

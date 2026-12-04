"""多個 head 的向量集成：各自 L2 正規化後串接、除以 √k（相似度 = 各模型餘弦平均）。用法：ens_concat.py 輸出名 tag1 tag2 ..."""
import sys
import numpy as np
out, tags = sys.argv[1], sys.argv[2:]
for suf in ('hm', 't2'):
    zs = [np.load('logs/trunk_head_%s_%s.npz' % (t, suf), allow_pickle=True) for t in tags]
    ids = list(zs[0]['ids']); parts = []
    for z in zs:
        d = dict(zip(z['ids'], z['emb'])); V = np.stack([d[k] for k in ids]).astype(np.float32)
        parts.append(V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9))
    E = np.concatenate(parts, 1) / np.sqrt(len(parts))
    np.savez('logs/trunk_head_%s_%s.npz' % (out, suf), ids=np.array(ids, dtype=object), emb=E)
    print('%s_%s：%d 盤 × %d 維' % (out, suf, *E.shape))

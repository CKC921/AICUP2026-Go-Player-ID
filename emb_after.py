"""每訓練完一個 ArcFace 新模型就執行（CPU）：交叉驗證比較「目前最佳組合」與「最佳組合 + 新模型」，
進步 > 0.002 就更新最佳組合（logs/emb_best.txt）並產生提交檔。
  python emb_after.py A6
"""
import json
import os
import sys

import emb_cv
import emb_ens

BEST = 'logs/emb_best.txt'


def main(tag):
    best = open(BEST).read().split() if os.path.exists(BEST) else ['A3', 'A4']
    b, n = '+'.join(best), '+'.join(best + [tag])
    res = emb_cv.main([b, tag, n])
    gain = res[n]['cv'] - res[b]['cv']
    keep = gain > 0.002
    msg = '%s：最佳組合 %s 交叉驗證 %.4f；%s 單獨 %.4f；%s %.4f（%+.4f）→ %s' % (
        tag, b, res[b]['cv'], tag, res[tag]['cv'], n, res[n]['cv'], gain, '加入組合' if keep else '不加入')
    print(msg, flush=True)
    open(f'logs/emb_after_{tag}.txt', 'w').write(msg + '\n' + json.dumps(res, ensure_ascii=False, indent=1))
    if keep:
        open(BEST, 'w').write(' '.join(best + [tag]) + '\n')
        emb_ens.main(best + [tag])


if __name__ == '__main__':
    main(sys.argv[1])

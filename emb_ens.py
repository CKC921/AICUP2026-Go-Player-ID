"""多個 ArcFace 模型的 embedding 組合（串接後除以 √k → cosine = 各模型相似度的平均）。全部用 CPU。

  python emb_ens.py A1 A2 A3
→ runs-emb/ENS_A1_A2_A3/{val_emb,test2_emb}.npz、logs/arcface_eval_ENS_….json、
  submission_player_ENS_A1_A2_A3.csv（test2 = P6 設定 + 最佳權重 e + 池內 CSLS；原測試集同 P6/P7/P8）
"""
import os
import subprocess
import sys

import numpy as np

import emb_eval as E
import player_fp2 as F


def concat(tags, name, key):
    arrs, ids = [], None
    for t in tags:
        z = np.load(f'runs-emb/{t}/{name}', allow_pickle=True)
        if ids is None:
            ids = z[key]
        else:
            assert (z[key] == ids).all(), (t, name)
        arrs.append(z['emb'].astype(np.float32))
    return ids, np.concatenate(arrs, 1) / np.sqrt(len(tags))


def main(tags):
    ens = 'ENS_' + '_'.join(tags)
    os.makedirs(f'runs-emb/{ens}', exist_ok=True)
    for t in tags:
        if not os.path.exists(f'runs-emb/{t}/test2_emb.npz'):
            E.embed_test2(t)
    k, e = concat(tags, 'val_emb.npz', 'key')
    np.savez(f'runs-emb/{ens}/val_emb.npz', key=k, emb=e.astype(np.float16))
    i, e = concat(tags, 'test2_emb.npz', 'ids')
    np.savez(f'runs-emb/{ens}/test2_emb.npz', ids=i, emb=e.astype(np.float16))
    os.environ['EMB_WEIGHTS'] = '4,8,12,16,20'
    E.WEIGHTS = (4.0, 8.0, 12.0, 16.0, 20.0)
    gain, best = E.evaluate(ens)
    w = best.split('e:')[1]
    out = f'submission_player_{ens}.csv'
    F.main_predict('h20i:1,p5i:2,mi:12', out, '%s,e:%s' % (E.BASE, w),
                   'runs/E4_hd/test2_game_logp.npz', E.NORM, f'runs-emb/{ens}/test2_emb.npz')
    r = subprocess.run([sys.executable, 'validate_submission.py', 'player', out], capture_output=True, text=True)
    print(r.stdout)
    open(f'logs/{out[:-4]}_validate.txt', 'w').write(r.stdout)


if __name__ == '__main__':
    main(sys.argv[1:])

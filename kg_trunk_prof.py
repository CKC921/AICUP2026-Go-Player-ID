"""C13：用另一個 Human SL 等級設定（預設 6k）抽全域 + 落子點（= kg_trunk_both，輸出檔名加 _p<設定>）。
  TRUNK_PROFILE=6k python kg_trunk_prof.py holdout_mixed test2pools trainpl trainpl2 trainpl3 trainpl4 trainpl5
  TRUNK_PROFILE=6k python kg_trunk_prof.py verify
"""
import os, sys
import numpy as np, pandas as pd
import kg_trunk_both as KB
import kg_trunk_prev as KP
PROF = os.environ.get('TRUNK_PROFILE', '6k'); SUF = '_p' + PROF
KB.KT.PROFILE = PROF


def main(name):
    ids, sgfs, colors, npz, mdir = KP.group(name)
    KB.run_both(ids, sgfs, colors, npz.replace('.npz', SUF + '.npz'), mdir + SUF)
    if name.startswith('trainpl'):
        open('logs/done_trunk_%s%s' % (name, SUF), 'w').write('ok\n')


def verify(nn=300):
    import shutil, trunk_head as TH
    g = pd.read_csv('rank-packed/kg_trunk_trainpl5_games.csv').iloc[:nn]; sgf = KB.K.load_training_sgf(g['key']); keys = list(g['key'])
    for f in ('logs/verify_prof%s.npz' % SUF, 'logs/verify_prof%s_loc.npz' % SUF):
        os.path.exists(f) and os.remove(f)
    shutil.rmtree('logs/verify_prof_mv', ignore_errors=True); shutil.rmtree('logs/verify_prof_mv_loc', ignore_errors=True)
    KB.run_both(keys, [sgf[k] for k in keys], list(g['color']), 'logs/verify_prof%s.npz' % SUF, 'logs/verify_prof_mv')
    res = {}
    for sf in ('', '_loc'):
        A, IA = TH.load_moves(['logs/trunk_moves_trainpl5' + sf], keys); B, IB = TH.load_moves(['logs/verify_prof_mv' + sf], keys)
        bad = sum(1 for k in keys if k in IA and (k not in IB or IB[k][1] - IB[k][0] != IA[k][1] - IA[k][0]))
        cs = []
        for k in keys[:100]:
            if k in IA and k in IB:
                a = A[IA[k][0]:IA[k][1]].astype(np.float32).ravel(); b = B[IB[k][0]:IB[k][1]].astype(np.float32).ravel()
                cs.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
        res[sf or '_g'] = (bad, float(np.median(cs)), float(np.abs(B).max()))
    print('verify %s：%s（手數不符、和 2k 版餘弦中位數、最大值）' % (PROF, res), flush=True)
    ok = all(v[0] == 0 and v[2] > 0 for v in res.values())
    print('verify →', '通過' if ok else '不通過', flush=True); sys.exit(0 if ok else 3)


if __name__ == '__main__':
    if sys.argv[1] == 'verify': verify()
    for n in sys.argv[1:]:
        if n != 'verify': main(n)

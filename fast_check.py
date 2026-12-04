"""快速路徑一致性條件 2、3（EXPERIMENTS.md「工程：HL 訓練改成記憶體內…」）：HL64f vs HL64。通過寫 logs/fast_ok。"""
import json, os
import numpy as np, pandas as pd
a = pd.read_csv('runs-trunk/HL64_history.csv'); b = pd.read_csv('runs-trunk/HL64f_history.csv')
ja = json.load(open('runs-trunk/HL64_args.json')); jb = json.load(open('runs-trunk/HL64f_args.json'))
d_best = jb['best_val_nn'] - ja['best_val_nn']
d10 = float(np.abs(a['val_nn'].values[:10] - b['val_nn'].values[:10]).mean())
fc = jb['fastchk']
ok = fc['relerr'] < 0.01 and abs(d_best) <= 0.005 and d10 <= 0.005 and fc['cos_median'] >= 0.999
r = {'relerr': fc['relerr'], 'best_HL64': ja['best_val_nn'], 'best_HL64f': jb['best_val_nn'], 'd_best': d_best, 'mean_abs_d10': d10,
     'cos_median': fc['cos_median'], 'min_HL64': float(a['min'].iloc[-1]), 'min_HL64f': float(b['min'].iloc[-1]), 'pass': bool(ok)}
json.dump(r, open('logs/fast_check.json', 'w'), indent=1)
print('fast_check：相對誤差 %.1e、最佳驗證 %.4f vs %.4f（差 %+.4f）、前 10 epoch 平均差 %.4f、餘弦中位數 %.5f、訓練 %.0f 分 vs %.0f 分 → %s' % (
    fc['relerr'], jb['best_val_nn'], ja['best_val_nn'], d_best, d10, fc['cos_median'], r['min_HL64f'], r['min_HL64'], '通過' if ok else '不通過'))
if ok: open('logs/fast_ok', 'w').write('ok\n')

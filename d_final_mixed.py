"""D 跑完後（CPU）：和 d_final.py 相同，但 KataGo 過濾權重改用黑白混合模擬（d_check_mixed）選。產生 submission_player_D.csv。
  python d_final.py
1. d_check（holdout 玩家模擬 test2 型）→ KataGo 過濾的最佳權重、KataGo − CNN 差距
2. kg3 做法的校正模型（第一批 8,000 + holdout 6,000，只用目標落子）→ test2 兩池每盤的等級 log 機率
3. 原測試集不變；test2 = 指紋 + ArcFace 組合 + KataGo 過濾 + 池內 CSLS → 格式檢查
"""
import json
import subprocess
import sys

import numpy as np

import d_check_mixed as d_check
import player_fp2 as F
from kg_fusion import Fusion, kg_features
from kg_predict5 import load_target


def main():
    r = d_check.main()
    w, ens, w_e = r['kg_best_w'], r['ens'], r['w_e']
    print('KataGo 過濾權重 r5:%s；ArcFace %s e:%d；KataGo − CNN = %+.4f' % (w, ens, w_e, r['kg_minus_cnn']), flush=True)
    X, y = load_target(['logs/kg_train8k.npz', 'logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                       ['rank-packed/kg_train_games.csv', 'rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    fm = Fusion(use_cnn=False).fit(X, np.zeros((len(y), 0)), y)
    t = np.load('logs/kg_test2pools.npz', allow_pickle=True)
    lp = fm.game_logp(kg_features(t['sums'], t['cnts']), np.zeros((len(t['ids']), 0)))
    np.savez('logs/kg_test2pools_logp.npz', ids=t['ids'], logp=lp)
    print('test2 兩池 KataGo 等級 log 機率：%d 盤（校正模型 %d 盤）' % (len(lp), len(y)), flush=True)
    tags = ens.split('+')
    emb = 'runs-emb/ENS_%s/test2_emb.npz' % '_'.join(tags)
    out = 'submission_player_D.csv'
    F.main_predict('h20i:1,p5i:2,mi:12', out, 'h20i:1,p5i:2,mi:4,r5:%s,e:%d' % (w, w_e),
                   'logs/kg_test2pools_logp.npz', 'cslsc_k10_a0.5', emb)
    v = subprocess.run([sys.executable, 'validate_submission.py', 'player', out], capture_output=True, text=True).stdout
    print(v)
    open('logs/submission_player_D_validate.txt', 'w').write(v)
    json.dump({**r, 'out': out}, open('logs/d_final_mixed.json', 'w'), ensure_ascii=False, indent=1, default=str)


if __name__ == '__main__':
    main()

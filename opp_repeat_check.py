"""競賽一：同一位玩家是不是常常遇到同一個對手？（CPU/GPU 小量，只檢查；規則事先定好）

holdout 玩家每盤的「對手那一方」→ H2d64 嵌入。比較對手和對手之間的餘弦：
  同一位玩家的不同棋局（同人配對） vs 同等級、不同玩家的棋局（對照，排除配對機制讓對手棋力接近的影響）
看尾端：門檻 = 對照的 99.5% 分位（對照超過 0.5%）；同人配對超過門檻的比例 ≥ 2%（4 倍）→ 現象存在
  python opp_repeat_check.py   → logs/opp_repeat_check.json
"""
import json

import numpy as np
import pandas as pd

from trunk_embed import build, unit


def main():
    embed, _, _ = build()
    h = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')]).reset_index(drop=True)
    E = unit(embed(list(h['key']), ['W' if c == 'B' else 'B' for c in h['color']], ['logs/trunk_moves_holdout_opp']))
    ok = np.isfinite(E).all(1); h = h[ok].reset_index(drop=True); E = E[ok]
    S = E @ E.T
    pl = h['player_id'].values; rk = h['rank'].values
    iu = np.triu_indices(len(h), 1)
    same = pl[iu[0]] == pl[iu[1]]
    samerank = (rk[iu[0]] == rk[iu[1]]) & ~same
    s = S[iu]
    a, b = s[same], s[samerank]
    th = np.percentile(b, 99.5); th9 = np.percentile(b, 99.9)
    ra, rb = float((a > th).mean()), float((b > th).mean())
    ra9, rb9 = float((a > th9).mean()), float((b > th9).mean())
    exists = ra >= 0.02
    print('同人配對 %d 組；同等級不同人配對 %d 組' % (len(a), len(b)), flush=True)
    print('平均餘弦：同人 %.4f、同等級不同人 %.4f' % (a.mean(), b.mean()), flush=True)
    print('門檻 99.5%% 分位 %.3f：同人超過 %.4f（對照 %.4f，%.1f 倍）' % (th, ra, rb, ra / max(rb, 1e-9)), flush=True)
    print('門檻 99.9%% 分位 %.3f：同人超過 %.4f（對照 %.4f，%.1f 倍）' % (th9, ra9, rb9, ra9 / max(rb9, 1e-9)), flush=True)
    # 每位玩家：有沒有至少一組非常像的對手配對
    per = pd.DataFrame({'p': pl[iu[0]][same], 's': a}).groupby('p')['s'].max()
    print('每位玩家「最像的一組對手配對」超過 99.9%% 門檻的玩家比例 %.3f' % (per > th9).mean(), flush=True)
    print('判斷：%s' % ('現象存在（同人尾端比例 ≥ 2%）' if exists else '現象不存在（同人尾端比例 < 2%）'), flush=True)
    json.dump({'same_mean': float(a.mean()), 'samerank_mean': float(b.mean()), 'th995': float(th), 'same_tail': ra, 'ctrl_tail': rb,
               'th999': float(th9), 'same_tail999': ra9, 'ctrl_tail999': rb9, 'exists': bool(exists)},
              open('logs/opp_repeat_check.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

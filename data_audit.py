"""資料盤點（只讀資料、不訓練模型）：欄位、SGF 屬性、落子以外的簡單統計，和等級 / 玩家的關聯。
  python data_audit.py     → logs/data_audit.json、logs/pipe_data_audit.log
"""
import glob
import json
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
PROP = re.compile(r'(?:^|[;\]\s(])([A-Z]{1,2})\[([^\]]*)\]')
MOVE = re.compile(r';([BW])\[([a-z]{0,2})\]')


def game_stats(s):
    props = Counter()
    root_vals = {}
    for k, v in PROP.findall(s):
        props[k] += 1
        if k not in ('B', 'W') and k not in root_vals:
            root_vals[k] = v
    mv = MOVE.findall(s)
    n = len(mv)
    passes = [i for i, (_, x) in enumerate(mv) if x in ('', 'tt')]
    two_pass_end = n >= 2 and mv[-1][1] in ('', 'tt') and mv[-2][1] in ('', 'tt')
    alt_ok = all(mv[i][0] != mv[i + 1][0] for i in range(n - 1))
    return props, root_vals, {'n_moves': n, 'n_pass': len(passes), 'end_two_pass': int(two_pass_end),
                              'last_B': int(n > 0 and mv[-1][0] == 'B'), 'alternating': int(alt_ok),
                              'first_B': int(n > 0 and mv[0][0] == 'B')}


def summarize(name, sgfs, out):
    pc, rv, rows = Counter(), defaultdict(Counter), []
    for s in sgfs:
        props, root, st = game_stats(s)
        pc.update(props.keys())
        for k, v in root.items():
            rv[k][v] += 1
        rows.append(st)
    df = pd.DataFrame(rows)
    n = len(sgfs)
    print('\n=== %s：%d 盤 ===' % (name, n), flush=True)
    for k, c in pc.most_common():
        common = ', '.join('%s（%.1f%%）' % (v if v else '空', 100 * x / n) for v, x in rv[k].most_common(4)) if k in rv else '（落子）'
        print('  屬性 %-3s 出現在 %6.2f%% 的棋局 | 常見值：%s' % (k, 100 * c / n, common), flush=True)
    print('  手數 平均 %.1f（中位 %d、最少 %d、最多 %d）| 有 pass 的棋局 %.1f%% | 以連續兩次 pass 結束 %.1f%% | 黑白交替 %.2f%% | 第一手是 B %.2f%%' % (
        df['n_moves'].mean(), df['n_moves'].median(), df['n_moves'].min(), df['n_moves'].max(),
        100 * (df['n_pass'] > 0).mean(), 100 * df['end_two_pass'].mean(), 100 * df['alternating'].mean(), 100 * df['first_B'].mean()), flush=True)
    out[name] = {'n': n, 'props': {k: c / n for k, c in pc.items()},
                 'root_values': {k: dict(v.most_common(10)) for k, v in rv.items()},
                 'stats': df.describe().to_dict()}
    return df


def assoc(df, feats):
    """和等級的關聯（各等級平均、Spearman）；玩家內一致性（玩家間變異占比 η²，和打亂玩家標籤的對照）。"""
    rng = np.random.default_rng(0)
    y = df['rank'].map(LEVELS.index).values
    res = {}
    print('\n=== 落子以外的統計：和等級的關聯、玩家內一致性（訓練資料 100 萬盤）===', flush=True)
    print('%-14s | %-62s | %8s | %-22s' % ('統計', '各等級平均（D → 6D）', 'Spearman', '玩家間變異占比 η²（打亂）'), flush=True)
    for f in feats:
        x = df[f].values.astype(float)
        means = [x[y == i].mean() for i in range(10)]
        rk = lambda a: pd.Series(a).rank().values
        sp = np.corrcoef(rk(x), rk(y))[0, 1]

        def eta2(lab):
            gm = pd.Series(x).groupby(lab).transform('mean').values
            return ((gm - x.mean()) ** 2).sum() / (((x - x.mean()) ** 2).sum() + 1e-12)
        e = eta2(df['player_id'].values)
        # 對照：同一等級內打亂玩家標籤（保留等級效果）
        lab = df['player_id'].values.copy()
        for i in range(10):
            m = y == i
            lab[m] = rng.permutation(lab[m])
        e0 = eta2(lab)
        er = eta2(y)
        res[f] = {'level_means': means, 'spearman': float(sp), 'eta2_player': float(e), 'eta2_shuffled': float(e0), 'eta2_rank': float(er)}
        print('%-14s | %s | %+8.3f | %.3f（%.3f）；等級本身 %.3f' % (
            f, ' '.join('%5.2f' % m if abs(m) < 100 else '%5.0f' % m for m in means), sp, e, e0, er), flush=True)
    return res


def main():
    out = {'columns': {}}
    print('=== 欄位 ===')
    for p in sorted(glob.glob('training/train_*.csv'))[:1] + sorted(glob.glob('tests/*.csv')):
        cols = list(pd.read_csv(p, nrows=1).columns)
        short = cols if len(cols) <= 8 else cols[:4] + ['…（共 %d 欄）' % len(cols)]
        out['columns'][p] = cols
        print('  %-62s %s' % (p, short))
    # 訓練資料（全部）
    tr = []
    for r in LEVELS:
        d = pd.read_csv(f'training/train_{r}.csv')
        tr.append(d)
    tr = pd.concat(tr, ignore_index=True)
    df = summarize('訓練資料（全部 10 檔）', tr['sgf_content'].tolist(), out)
    df['player_id'] = tr['player_id'].values; df['rank'] = tr['rank'].values
    df['color_B'] = (tr['color'].values == 'B').astype(int)
    df['HD'] = tr['sgf_content'].str.extract(r'HD\[(\d+)\]')[0].fillna(0).astype(int).values
    df['HD_ge2'] = (df['HD'] >= 2).astype(int)
    df['HD_1'] = (df['HD'] == 1).astype(int)
    df['gid_num'] = tr['game_id'].str.extract(r'(\d+)')[0].astype(float).values
    # 目標玩家下的最後一手（= 目標玩家可能是投降的一方？只是代理）
    df['target_last'] = ((df['last_B'] == 1) == (df['color_B'] == 1)).astype(int)
    df['has_pass'] = (df['n_pass'] > 0).astype(int)
    out['assoc'] = assoc(df, ['n_moves', 'has_pass', 'end_two_pass', 'target_last', 'HD', 'HD_1', 'HD_ge2', 'color_B', 'gid_num'])
    # 測試資料
    sg = defaultdict(list)
    for p in sorted(glob.glob('tests/*.csv')):
        t = pd.read_csv(p, dtype=str, keep_default_na=False)
        cols = [c for c in t.columns if c.startswith('sgf')]
        name = 'rank 題目' if 'rank_prediction' in p else ('player test2 候選' if 'candidates2' in p else 'player 原測試集候選' if 'candidates' in p else
                                                          'player test2 題目' if 'test2' in p else 'player 原測試集題目')
        for c in cols:
            sg[name] += [s for s in t[c] if s]
    tdf = {}
    for name, s in sg.items():
        tdf[name] = summarize(name, s, out)
    # 測試資料的 HD 分布（和訓練比）
    print('\n=== HD 分布 ===')
    print('  訓練 %s' % {k: '%.1f%%' % (100 * v) for k, v in df['HD'].value_counts(normalize=True).sort_index().items()})
    for name, s in sg.items():
        hd = pd.Series(s).str.extract(r'HD\[(\d+)\]')[0].fillna(0).astype(int)
        print('  %s %s' % (name, {k: '%.1f%%' % (100 * v) for k, v in hd.value_counts(normalize=True).sort_index().items()}))
    json.dump(out, open('logs/data_audit.json', 'w'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()

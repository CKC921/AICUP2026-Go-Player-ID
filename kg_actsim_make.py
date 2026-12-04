"""競賽二「依玩家抽樣」模擬題（Kai 11/20）：k ∈ {5,10,15,20} 各 150 題；
從「同一執色 ≥ k 盤」的訓練玩家裡平均抽人（排除校正資料第一批 800 人；不同 k 不重複抽人），
顏色在符合的顏色裡隨機，該色隨機 k 盤（seed 0）→ rank-packed/kg_actsim_games.csv（key, player_id, rank, color, k, qid）
"""
import numpy as np
import pandas as pd


def main():
    meta = pd.read_csv('rank-packed/meta.csv', usecols=['key', 'player_id', 'rank', 'color'])
    excl = set(pd.read_csv('rank-packed/kg_train_games.csv')['player_id'])
    npc = meta.groupby(['player_id', 'color']).size().unstack(fill_value=0)
    rng = np.random.default_rng(0); used = set(); rows = []
    for k in (20, 15, 10, 5):                    # 先抽要求多的，避免被少盤數的題目搶走
        elig = [p for p in npc.index if p not in excl and p not in used and max(npc.loc[p, 'B'], npc.loc[p, 'W']) >= k]
        pick = rng.choice(elig, 150, replace=False)
        for j, p in enumerate(pick):
            used.add(p)
            cols = [c for c in 'BW' if npc.loc[p, c] >= k]
            c = cols[rng.integers(len(cols))]
            g = meta[(meta['player_id'] == p) & (meta['color'] == c)]
            for key in g['key'].values[rng.permutation(len(g))[:k]]:
                rows.append((key, p, g['rank'].iloc[0], c, k, 'act%d_%03d' % (k, j)))
    df = pd.DataFrame(rows, columns=['key', 'player_id', 'rank', 'color', 'k', 'qid'])
    df.to_csv('rank-packed/kg_actsim_games.csv', index=False)
    q = df.drop_duplicates('qid')
    print('%d 題、%d 盤；各等級題數 %s' % (len(q), len(df), q['rank'].value_counts().reindex(['D','C','B','A','1D','2D','3D','4D','5D','6D']).tolist()))
    for k in (5, 10, 15, 20):
        print('  %2d 盤題：%s' % (k, q[q['k'] == k]['rank'].value_counts().reindex(['D','C','B','A','1D','2D','3D','4D','5D','6D']).fillna(0).astype(int).tolist()))


if __name__ == '__main__':
    main()

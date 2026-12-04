"""對手那一方的 H2d64 向量：黑白混合 holdout（原色在 holdout_opp、新棋局在 mixed_new_opp）、test2 兩池 → logs/oppemb_{hm,t2}.npz。"""
import numpy as np
import pandas as pd

from trunk_embed import build, unit

flip = lambda cs: ['W' if c == 'B' else 'B' for c in cs]


def main():
    embed, _, _ = build()
    g = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv')
    E = unit(embed(list(g['key']), flip(g['color']), ['logs/trunk_moves_holdout_opp', 'logs/trunk_moves_mixed_new_opp']))
    np.savez('logs/oppemb_hm.npz', ids=g['key'].values, emb=E)
    print('混合 holdout 對手向量 %d 盤（缺 %d）' % (len(E), (~np.isfinite(E).all(1)).sum()), flush=True)
    ids, cols = [], []
    for split in ('public', 'private'):
        c = pd.read_csv(f'tests/player_identification_candidates2_{split}.csv', dtype=str, keep_default_na=False)
        ids += list(c['game_id']); cols += list(c['color'])
        q = pd.read_csv(f'tests/player_identification_test2_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in q.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i)); cols.append(r['color_%d' % i])
    E = unit(embed(ids, flip(cols), ['logs/trunk_moves_test2pools_opp']))
    np.savez('logs/oppemb_t2.npz', ids=np.array(ids, dtype=object), emb=E)
    print('test2 兩池對手向量 %d 盤（缺 %d）' % (len(E), (~np.isfinite(E).all(1)).sum()), flush=True)


if __name__ == '__main__':
    main()

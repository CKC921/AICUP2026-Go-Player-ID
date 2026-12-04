"""競賽二同人檢查第二輪：比較「每題 top-1 − top-2 相似度差距」的分布（對整體偏移不敏感）。
模擬（驗證玩家，各 400 題、5/10/15/20 盤各 100 題、同題同色）：
  null：400 位不同玩家各 1 題；alt：200 位玩家各 2 題（一半同色、一半異色）
測試題 public / private 分開。另外報 mutual nearest neighbor（互為最像）且差距大的題數。
  python rank_sameplayer2.py
"""
import json

import numpy as np
import pandas as pd

from emb_cv import load_set
from rank_sameplayer import test_embeddings, unit

NS = (5, 10, 15, 20)


def stats(V):
    S = V @ V.T
    np.fill_diagonal(S, -2)
    o = np.sort(S, 1)
    gap = o[:, -1] - o[:, -2]
    nn = S.argmax(1)
    mutual = nn[nn] == np.arange(len(V))
    return gap, mutual


def main():
    tags = open('logs/emb_best.txt').read().split()
    k2e = load_set('+'.join(tags))
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    mv = meta[meta['player_id'].isin(valp) & meta['key'].isin(k2e)]
    by = {(p, c): list(g['key']) for (p, c), g in mv.groupby(['player_id', 'color'])}
    players = sorted(mv['player_id'].unique())
    res = {}
    for kind in ('null', 'alt'):
        gaps, muts = [], []
        for rep in range(5):
            rng = np.random.default_rng(100 + rep)
            ns = list(np.repeat(NS, 100)); rng.shuffle(ns)
            ps = list(rng.permutation(players))
            V, j, i = [], 0, 0
            while len(V) < 400:
                p = ps[j]; j += 1
                cols = [c for c in 'BW' if (p, c) in by]
                if kind == 'null':
                    c = cols[rng.integers(len(cols))]
                    ks = by[(p, c)]
                    if len(ks) < ns[i]:
                        continue
                    V.append(unit(np.mean([k2e[k] for k in rng.choice(ks, ns[i], replace=False)], 0))); i += 1
                else:
                    n1, n2 = ns[i], ns[i + 1]
                    if len(V) % 4 == 0 and len(cols) == 2 and len(by[(p, 'B')]) >= n1 and len(by[(p, 'W')]) >= n2:
                        q1, q2 = rng.choice(by[(p, 'B')], n1, replace=False), rng.choice(by[(p, 'W')], n2, replace=False)
                    else:
                        c = cols[rng.integers(len(cols))]; ks = by[(p, c)]
                        if len(ks) < n1 + n2:
                            continue
                        sel = rng.choice(ks, n1 + n2, replace=False); q1, q2 = sel[:n1], sel[n1:]
                    V += [unit(np.mean([k2e[k] for k in q1], 0)), unit(np.mean([k2e[k] for k in q2], 0))]; i += 2
            g, m = stats(np.stack(V))
            gaps.append(g); muts.append(m)
        g, m = np.concatenate(gaps), np.concatenate(muts)
        res[kind] = {'gap_mean': float(g.mean()), 'gap_p90': float(np.percentile(g, 90)), 'mutual': float(m.mean()),
                     'mutual_gap05': float((m & (g > 0.05)).mean()), 'gap_gt05': float((g > 0.05).mean())}
        print('模擬 %-4s（%s）：差距平均 %.4f、90%% 分位 %.4f；互為最像 %.3f；差距 > 0.05 %.3f；互為最像且差距 > 0.05 %.3f' % (
            kind, '沒有重複玩家' if kind == 'null' else '每人 2 題', g.mean(), np.percentile(g, 90), m.mean(),
            (g > 0.05).mean(), (m & (g > 0.05)).mean()), flush=True)
    ids, E = test_embeddings(tags)
    for sp in ('public', 'private'):
        qids = sorted({q for s_, q in ids if s_ == sp}); qi = {q: i for i, q in enumerate(qids)}
        V = np.zeros((len(qids), E.shape[1])); cnt = np.zeros(len(qids))
        for (s_, q), e in zip(ids, E):
            if s_ == sp:
                V[qi[q]] += e; cnt[qi[q]] += 1
        g, m = stats(unit(V / cnt[:, None]))
        res[sp] = {'gap_mean': float(g.mean()), 'gap_p90': float(np.percentile(g, 90)), 'mutual': float(m.mean()),
                   'mutual_gap05': float((m & (g > 0.05)).mean()), 'gap_gt05': float((g > 0.05).mean())}
        print('測試 %-7s：差距平均 %.4f、90%% 分位 %.4f；互為最像 %.3f；差距 > 0.05 %.3f；互為最像且差距 > 0.05 %.3f' % (
            sp, g.mean(), np.percentile(g, 90), m.mean(), (g > 0.05).mean(), (m & (g > 0.05)).mean()), flush=True)
    json.dump(res, open('logs/rank_sameplayer2.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

"""競賽二：估計測試題裡有多少題來自同一位玩家（只用 CPU、只做檢查，不改預測）。

相似度 = 競賽一的 ArcFace 組合（emb_best，例如 A3+A4+A6+A7+A8）：題目向量 = 各盤向量平均後 normalize，題目之間取餘弦。
1. 校準（驗證玩家，ArcFace 沒看過）：模擬競賽二型題目（每題 5/10/15/20 盤、同一執色），
   600 位玩家各出 2 題（一半同色、一半不同色），量「同一人」與「不同人」題目配對的相似度分布 → 各門檻的誤判率與抓到的比例
2. 測試題：public、private 分開，所有題目配對（各 79,800 組）的相似度 → 超過門檻的配對數 − 預期誤判數 → 估計真正的同人配對
  python rank_sameplayer.py   → logs/rank_sameplayer.json、logs/pipe_rank_sameplayer.log
"""
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

import go_seq
from emb_cv import load_set
from emb_train import GameEncoder, embed

NS = (5, 10, 15, 20)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def test_embeddings(tags):
    ids, sgfs, colors = [], [], []
    for sp in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{sp}.csv', dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append((sp, r['question_id'])); sgfs.append(r['sgf_%d' % i]); colors.append(r['color_%d' % i])
    with Pool(6) as pool:
        res = pool.map(go_seq.game_seq, sgfs, chunksize=64)
    data = {'loc': torch.from_numpy(np.stack([r[0] for r in res])), 'pat': torch.from_numpy(np.stack([r[1] for r in res])),
            'mover': torch.from_numpy(np.stack([r[2] for r in res])),
            'hd': torch.from_numpy(np.array([r[3] for r in res], np.int8)),
            'color_b': torch.from_numpy(np.array([c == 'B' for c in colors]))}
    data['len'] = (data['loc'] != 362).sum(1).long()
    torch.set_num_threads(6)
    embs = []
    for tag in tags:
        a = json.load(open(f'runs-emb/{tag}/args.json'))
        m = GameEncoder(d=a['d'], layers=a['layers'], T=a.get('max_pos', 128))
        m.load_state_dict(torch.load(f'runs-emb/{tag}/model.pth', map_location='cpu'))
        embs.append(embed(m, data, np.arange(len(ids)), 'cpu', batch=256))
        print('  %s：%d 盤' % (tag, len(ids)), flush=True)
    E = np.concatenate(embs, 1) / np.sqrt(len(tags))
    return ids, E


def main():
    tags = open('logs/emb_best.txt').read().split()
    rng = np.random.default_rng(0)
    # 1. 校準
    k2e = load_set('+'.join(tags))
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    mv = meta[meta['player_id'].isin(valp) & meta['key'].isin(k2e)]
    qv, qp, qc, qsame = [], [], [], []
    players = sorted(mv['player_id'].unique())
    rng.shuffle(players)
    made = 0
    for j, p in enumerate(players):
        g = mv[mv['player_id'] == p]
        same = j % 2 == 0
        n1, n2 = rng.choice(NS, 2)
        b, w = list(rng.permutation(g['key'][g['color'] == 'B'])), list(rng.permutation(g['key'][g['color'] == 'W']))
        if same:
            pool_ = b if len(b) >= len(w) else w
            if len(pool_) < n1 + n2:
                continue
            q1, q2 = pool_[:n1], pool_[n1:n1 + n2]
        else:
            if len(b) < n1 or len(w) < n2:
                continue
            q1, q2 = b[:n1], w[:n2]
        for q in (q1, q2):
            qv.append(unit(np.mean([k2e[k] for k in q], 0))); qp.append(p); qc.append(same)
        made += 1
        if made >= 600:
            break
    qv, qp, qc = np.stack(qv), np.array(qp), np.array(qc)
    S = qv @ qv.T
    iu = np.triu_indices(len(qv), 1)
    s = S[iu]; pos = qp[iu[0]] == qp[iu[1]]; samec = qc[iu[0]]
    neg = s[~pos]
    print('校準：%d 題（%d 位驗證玩家各 2 題），同人配對 %d（同色 %d、異色 %d）、不同人配對 %d' % (
        len(qv), made, pos.sum(), (pos & samec).sum(), (pos & ~samec).sum(), (~pos).sum()), flush=True)
    print('  不同人：平均 %.3f、99.9%% 分位 %.3f、最大 %.3f；同人（同色）中位數 %.3f；同人（異色）中位數 %.3f' % (
        neg.mean(), np.percentile(neg, 99.9), neg.max(), np.median(s[pos & samec]), np.median(s[pos & ~samec])), flush=True)
    ths = np.round(np.arange(0.30, 0.91, 0.05), 2)
    calib = {}
    print('  %-6s %12s %10s %10s' % ('門檻', '誤判率/配對', '抓到(同色)', '抓到(異色)'))
    for t in ths:
        calib[float(t)] = {'fpr': float((neg >= t).mean()), 'tpr_same': float((s[pos & samec] >= t).mean()),
                           'tpr_diff': float((s[pos & ~samec] >= t).mean())}
        c = calib[float(t)]
        print('  %-6.2f %12.2e %10.3f %10.3f' % (t, c['fpr'], c['tpr_same'], c['tpr_diff']), flush=True)
    # 2. 測試題
    ids, E = test_embeddings(tags)
    res = {'calib': calib}
    for sp in ('public', 'private'):
        qids = sorted({q for s_, q in ids if s_ == sp})
        qi = {q: i for i, q in enumerate(qids)}
        V = np.zeros((len(qids), E.shape[1]))
        cnt = np.zeros(len(qids))
        for (s_, q), e in zip(ids, E):
            if s_ == sp:
                V[qi[q]] += e; cnt[qi[q]] += 1
        V = unit(V / cnt[:, None])
        St = V @ V.T
        iu2 = np.triu_indices(len(V), 1)
        st = St[iu2]
        npair = len(st)
        print('\n%s：%d 題、%d 組配對；相似度平均 %.3f、最大 %.3f' % (sp, len(V), npair, st.mean(), st.max()), flush=True)
        print('  %-6s %8s %10s %14s %18s' % ('門檻', '超過的配對', '預期誤判', '估計同人配對', '有配對的題數'))
        r = {}
        for t in ths:
            c = calib[float(t)]
            over = int((st >= t).sum()); fp = c['fpr'] * npair
            tpr = (c['tpr_same'] + c['tpr_diff']) / 2
            est = max(0.0, over - fp) / max(tpr, 1e-6)
            nq = len(set(iu2[0][st >= t]) | set(iu2[1][st >= t]))
            r[float(t)] = {'over': over, 'expected_fp': fp, 'est_true_pairs': est, 'questions_with_pair': nq}
            print('  %-6.2f %8d %10.1f %14.1f %18d' % (t, over, fp, est, nq), flush=True)
        res[sp] = r
    json.dump(res, open('logs/rank_sameplayer.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()

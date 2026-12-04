"""競賽二：用驗證題替每個等級學 logit 偏移量（bias），修正模型的系統性偏好。

只用驗證玩家；按玩家分兩半交叉擬合（A 學 → B 評、B 學 → A 評），測試題分布只拿來檢查。
  python rank_calib.py E4_hd
"""
import json
import sys

import numpy as np
import pandas as pd
import torch

from rank_v2 import PACK, expected_score_decision, make_val_questions, rank_score

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def q_matrix(game_logp, row_to_pos, qs):
    return np.stack([game_logp[[row_to_pos[i] for i in q['idx']]].mean(0) for q in qs])


def decide(m, b, rule):
    z = m + b
    return z.argmax(1) if rule == 'argmax' else expected_score_decision(z * float(rule[4:]))


def fit_game_bias(lp, y):
    """單盤層級：最小化 CE(log_softmax(lp + b), y)。"""
    lpt, yt = torch.tensor(lp), torch.tensor(y)
    b = torch.zeros(10, requires_grad=True)
    opt = torch.optim.LBFGS([b], max_iter=200, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lpt + b, yt)
        loss.backward()
        return loss
    opt.step(closure)
    return (b - b.mean()).detach().numpy()


def fit_question_bias(m, y, rule, rounds=4, grid=np.linspace(-1.5, 1.5, 31)):
    """題目層級：座標搜尋，直接最大化競賽分數。m 是題目的平均 log 機率。"""
    b = np.zeros(10)
    for _ in range(rounds):
        for k in range(10):
            best, bv = -1, b[k]
            for v in grid:
                b2 = b.copy()
                b2[k] = v
                sc = rank_score(decide(m, b2, rule), y).mean()
                if sc > best + 1e-9:
                    best, bv = sc, v
            b[k] = bv
    return b - b.mean()


def main(tag):
    meta = pd.read_csv(f'{PACK}/meta.csv')
    valp = sorted(set(open(f'{PACK}/val_players.txt').read().split()))
    is_val = meta['player_id'].isin(set(valp)).values
    val_rows = np.where(is_val)[0]
    pos = {r: i for i, r in enumerate(val_rows)}
    lp = np.load(f'runs/{tag}/val_logp.npy')
    qs = make_val_questions(meta, val_rows)
    y_q = np.array([q['rank'] for q in qs])
    m = q_matrix(lp, pos, qs)
    q_player = np.array([meta['player_id'].values[q['idx'][0]] for q in qs])
    g_player = meta['player_id'].values[val_rows]
    y_g = meta['rank_idx'].values[val_rows]

    rng = np.random.default_rng(0)
    half = set(rng.choice(valp, size=len(valp) // 2, replace=False))
    q_fold = np.array([p in half for p in q_player])
    g_fold = np.array([p in half for p in g_player])

    res = {}
    for rule in ('argmax', 'es_t4'):
        base = rank_score(decide(m, 0, rule), y_q).mean()
        res[(rule, 'none')] = (base, np.bincount(decide(m, 0, rule), minlength=10))
        for method in ('game', 'question'):
            pred = np.zeros(len(qs), int)
            biases = []
            for f in (True, False):
                tr_q, te_q = q_fold == f, q_fold != f
                if method == 'game':
                    b = fit_game_bias(lp[g_fold == f], y_g[g_fold == f])
                else:
                    b = fit_question_bias(m[tr_q], y_q[tr_q], rule)
                biases.append(b)
                pred[te_q] = decide(m[te_q], b, rule)
            sc = rank_score(pred, y_q).mean()
            res[(rule, method)] = (sc, np.bincount(pred, minlength=10))
            # 全部驗證題一起學的 bias（給測試集用）
            if method == 'game':
                b_all = fit_game_bias(lp, y_g)
            else:
                b_all = fit_question_bias(m, y_q, rule)
            np.save(f'runs/{tag}/bias_{method}_{rule}.npy', b_all)
            print('%-7s %-9s 交叉擬合分數 %.4f（未校正 %.4f，%+.4f）| 兩半學到的 bias 差異 %.2f | 全體 bias %s' % (
                rule, method, sc, base, sc - base, np.abs(biases[0] - biases[1]).mean(),
                ' '.join('%+.2f' % x for x in b_all)), flush=True)
    print('\n預測分布（模擬題，各等級應為 800）：')
    for (rule, method), (sc, dist) in res.items():
        print('  %-7s %-9s %s' % (rule, method, ' '.join('%s:%d' % (l, d) for l, d in zip(LEVELS, dist))))
    json.dump({'%s|%s' % k: float(v[0]) for k, v in res.items()}, open(f'runs/{tag}/calib.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])

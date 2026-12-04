"""競賽二：KataGo Human SL 特徵 + CNN 的融合模型。

訓練資料：KataGo 保留玩家的 4,000 盤（logs/kg_holdout.npz；這些玩家不在任何 CNN 的訓練資料裡）。
  python kg_fusion.py eval E4_hd            # 交叉擬合評估（按玩家分兩半）
  python kg_fusion.py predict E4_hd         # 用全部保留資料訓練 → 預測競賽二測試題
CNN 的保留玩家 log 機率：runs/<tag>/val_logp.npy（rank_v2 的驗證輸出，涵蓋全部驗證玩家）
CNN 的測試題 log 機率：runs/<tag>/ranktest_game_logp.npz（rank_games_cpu.py 產生）
"""
import json
import math
import sys

import numpy as np
import pandas as pd
import torch

from rank_calib import fit_question_bias
from rank_v2 import expected_score_decision, rank_score

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def kg_features(sums, cnts):
    """(G, P, 3), (G, 3) → 每盤特徵：整盤 + 三階段的每手平均 log 機率（各自減最大值）+ log 手數。"""
    tot = sums.sum(2) / np.maximum(cnts.sum(1, keepdims=True), 1)
    F = [tot - tot.max(1, keepdims=True)]
    for k in range(3):
        a = sums[:, :, k] / np.maximum(cnts[:, k:k + 1], 1)
        F.append((a - a.max(1, keepdims=True)) * (cnts[:, k:k + 1] > 0))
    F.append(np.log1p(cnts))
    return np.concatenate(F, 1)


def fit_lr(X, y, l2=1e-3):
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    W = torch.zeros(X.shape[1], 10, requires_grad=True)
    b = torch.zeros(10, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=500, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt @ W + b, yt) + l2 * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


def log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


class Fusion:
    def __init__(self, use_kg=True, use_cnn=True, l2=1e-3):
        self.use_kg, self.use_cnn, self.l2 = use_kg, use_cnn, l2

    def feats(self, kgX, cnn):
        parts = []
        if self.use_kg:
            parts.append(kgX)
        if self.use_cnn:
            parts.append(cnn)
        return np.concatenate(parts, 1)

    def fit(self, kgX, cnn, y):
        X = self.feats(kgX, cnn)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        self.W, self.b = fit_lr((X - self.mu) / self.sd, y, self.l2)
        return self

    def game_logp(self, kgX, cnn):
        X = (self.feats(kgX, cnn) - self.mu) / self.sd
        return log_softmax(X @ self.W + self.b)


def load_holdout(cnn_tag):
    d = np.load('logs/kg_holdout.npz', allow_pickle=True)
    h = pd.read_csv('rank-packed/kg_holdout_games.csv').set_index('key').loc[list(d['ids'])].reset_index()
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    vr = np.where(meta['player_id'].isin(valp).values)[0]
    pos = {k: i for i, k in enumerate(meta['key'].values[vr])}
    cnn = np.load(f'runs/{cnn_tag}/val_logp.npy')[[pos[k] for k in h['key']]]
    y = h['rank'].map({r: i for i, r in enumerate(LEVELS)}).values
    return kg_features(d['sums'], d['cnts']), cnn, y, h['player_id'].values


def make_questions(players, seed=0):
    """每位保留玩家 10 盤（同執色）→ 2 題 5 盤 + 1 題 10 盤。"""
    rng = np.random.default_rng(seed)
    qs = []
    for p in np.unique(players):
        idx = rng.permutation(np.where(players == p)[0])
        qs += [(p, idx[:5]), (p, idx[5:10]), (p, idx[:10])]
    return qs


def q_scores(glp, y, qs, bias=0.0, rule='es_t4'):
    m = np.stack([glp[i].mean(0) for _, i in qs]) + bias
    yt = np.array([y[i[0]] for _, i in qs])
    pred = m.argmax(1) if rule == 'argmax' else expected_score_decision(m * float(rule[4:]))
    return rank_score(pred, yt), m, yt


def main_eval(cnn_tag):
    kgX, cnn, y, players = load_holdout(cnn_tag)
    print('保留資料 %d 盤、%d 位玩家；KataGo 特徵 %d 維' % (len(y), len(np.unique(players)), kgX.shape[1]))
    qs = make_questions(players)
    up = np.unique(players)
    rng = np.random.default_rng(1)
    half = set(rng.choice(up, len(up) // 2, replace=False))
    gfold = np.array([p in half for p in players])
    qfold = np.array([p in half for p, _ in qs])
    qn = np.array([len(i) for _, i in qs])
    out = {}
    for name, kw in [('只用 CNN', dict(use_kg=False)), ('只用 KataGo', dict(use_cnn=False)), ('融合', {})]:
        for rule in ('argmax', 'es_t4'):
            sc_nb = np.zeros(len(qs))
            sc_b = np.zeros(len(qs))
            glp_all = np.zeros((len(y), 10))
            for f in (True, False):
                fm = Fusion(**kw).fit(kgX[gfold == f], cnn[gfold == f], y[gfold == f])
                glp = fm.game_logp(kgX, cnn)
                glp_all[gfold != f] = glp[gfold != f]
                # 題目層級 bias：在訓練那一半的題目上學，評分在另一半
                _, m_tr, y_tr = q_scores(glp, y, [q for q, t in zip(qs, qfold) if t == f], rule=rule)
                b = fit_question_bias(m_tr, y_tr, rule)
                te = [k for k, t in enumerate(qfold) if t != f]
                s0, _, _ = q_scores(glp, y, [qs[k] for k in te], rule=rule)
                s1, _, _ = q_scores(glp, y, [qs[k] for k in te], bias=b, rule=rule)
                sc_nb[te], sc_b[te] = s0, s1
            acc = (glp_all.argmax(1) == y).mean()
            w1 = (np.abs(glp_all.argmax(1) - y) <= 1).mean()
            out[(name, rule)] = (sc_nb.mean(), sc_b.mean())
            print('%-10s %-7s 單盤準確率 %.3f（±1 %.3f）| 題目分數 未校正 %.4f、bias 校正 %.4f | 5 盤 %.3f、10 盤 %.3f' % (
                name, rule, acc, w1, sc_nb.mean(), sc_b.mean(), sc_b[qn == 5].mean(), sc_b[qn == 10].mean()), flush=True)
    json.dump({'%s|%s' % k: v for k, v in out.items()}, open(f'logs/kg_fusion_eval_{cnn_tag}.json', 'w'), indent=1)


def main_predict(cnn_tag, rule='es_t4', out='submission_rank_kgfusion.csv', use_cnn=True):
    kgX, cnn, y, players = load_holdout(cnn_tag)
    fm = Fusion(use_cnn=use_cnn).fit(kgX, cnn, y)
    qs = make_questions(players)
    _, m, yt = q_scores(fm.game_logp(kgX, cnn), y, qs, rule=rule)
    bias = fit_question_bias(m, yt, rule)
    print('bias（全部保留題目學的）：', ' '.join('%+.2f' % x for x in bias))
    t = np.load('logs/kg_rank_test.npz', allow_pickle=True)
    c = np.load(f'runs/{cnn_tag}/ranktest_game_logp.npz', allow_pickle=True)
    c2 = dict(zip(c['ids'], c['logp']))
    tX = kg_features(t['sums'], t['cnts'])
    tc = np.stack([c2[i] for i in t['ids']])
    glp = fm.game_logp(tX, tc)
    qid = np.array([i.split('#')[0] for i in t['ids']])
    rows = []
    for split in ('public', 'private'):
        tq = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', usecols=['question_id'])
        for q in tq['question_id']:
            mq = glp[qid == q].mean(0, keepdims=True) + bias
            pred = mq.argmax(1)[0] if rule == 'argmax' else expected_score_decision(mq * float(rule[4:]))[0]
            rows.append([q, LEVELS[pred]])
    sub = pd.DataFrame(rows, columns=['question_id', 'pred_rank'])
    sub.to_csv(out, index=False)
    print('寫出 %s（%d 列）預測分布 %s' % (out, len(sub), sub['pred_rank'].value_counts().reindex(LEVELS).fillna(0).astype(int).to_dict()))


if __name__ == '__main__':
    if sys.argv[1] == 'eval':
        main_eval(sys.argv[2])
    elif sys.argv[1] == 'predict':
        main_predict(sys.argv[2])
    elif sys.argv[1] == 'predict_kgonly':
        main_predict(sys.argv[2], out='submission_rank_kg1.csv', use_cnn=False)

"""競賽一 v1：開局指紋（目標玩家前 K 手落點的 19×19 熱度圖，黑白分開、不做對稱翻轉）。

  python player_fp.py [K 清單] [transform 清單]   # 例：python player_fp.py 5,10,20 raw,centered； 用訓練集模擬兩種題型算驗證分數，並輸出 submission_player.csv

相似度：查詢與候選人「同執色」的熱度圖做 cosine，多種執色時依查詢盤數加權。
"""
import glob
import json
import math
import re
import sys
import time

import numpy as np
import pandas as pd

MOVE_RE = re.compile(r';([BW])\[([a-s]{2})?\]')
KMAX = 80


def target_moves(sgf, color, kmax=KMAX):
    """目標玩家（color）前 kmax 手的落點（0..360），pass 略過。"""
    out = []
    for c, xy in MOVE_RE.findall(sgf):
        if c == color and xy:
            out.append((ord(xy[0]) - 97) * 19 + (ord(xy[1]) - 97))
            if len(out) >= kmax:
                break
    return out


def heat(moves_list, K):
    """多盤棋的前 K 手落點計數 → 361 維向量。"""
    v = np.zeros(361, np.float32)
    for m in moves_list:
        np.add.at(v, m[:K], 1)
    return v


# ---------------------------------------------------------------- 相似度
class Matcher:
    def __init__(self, K=40, transform='raw', mean_vec=None):
        self.K, self.transform, self.mean = K, transform, mean_vec

    def vec(self, moves_list, c):
        v = heat(moves_list, self.K)
        n = len(moves_list)
        if n == 0:
            return None
        v = v / n  # 每盤平均落點分布
        if self.transform == 'sqrt':
            v = np.sqrt(v)
        elif self.transform == 'centered':
            v = v - self.mean[c]
        nrm = np.linalg.norm(v)
        return v / nrm if nrm > 0 else v

    def profiles(self, cand):
        """cand: {player: {'B': [moves...], 'W': [...]}} → 每個執色一個 (P,361) 矩陣與 mask。"""
        players = sorted(cand)
        mats, masks = {}, {}
        for c in 'BW':
            M = np.zeros((len(players), 361), np.float32)
            mask = np.zeros(len(players), bool)
            for i, p in enumerate(players):
                v = self.vec(cand[p].get(c, []), c)
                if v is not None:
                    M[i], mask[i] = v, True
            mats[c], masks[c] = M, mask
        return players, mats, masks

    def scores(self, query, players, mats, masks):
        """query: {'B': [moves...], 'W': [...]} → 每位候選人的分數。"""
        tot = sum(len(query.get(c, [])) for c in 'BW')
        s = np.zeros(len(players), np.float32)
        for c in 'BW':
            q = query.get(c, [])
            if not q:
                continue
            v = self.vec(q, c)
            s += (len(q) / tot) * (mats[c] @ v) * masks[c]
        return s


def topk_score(scores, true_idx, k=5):
    order = np.argsort(-scores)[:k]
    hit = np.where(order == true_idx)[0]
    return math.exp(-hit[0]) if len(hit) else 0.0


# ---------------------------------------------------------------- 模擬驗證題
def load_training_moves():
    df = pd.concat([pd.read_csv(p, usecols=['player_id', 'color', 'sgf_content'])
                    for p in sorted(glob.glob('training/train_*.csv'))], ignore_index=True)
    df['moves'] = [target_moves(s, c) for s, c in zip(df['sgf_content'], df['color'])]
    return df[['player_id', 'color', 'moves']]


def simulate(df, kind, seed):
    """回傳 (cand, questions)。kind='v1'：400 人 × 100 盤執黑，查詢 5/10/15/20 盤執黑；
    kind='v2'：600 人 × 10 盤黑白都有，查詢 1/2/3/5 盤黑白都有。"""
    rng = np.random.default_rng(seed)
    if kind == 'v1':
        d = df[df['color'] == 'B']
        n_cand, per_cand, ns, need = 400, 100, (5, 10, 15, 20), 120
    else:
        d = df
        n_cand, per_cand, ns, need = 600, 10, (1, 2, 3, 5), 15
    groups = {p: g for p, g in d.groupby('player_id') if len(g) >= need}
    players = rng.choice(sorted(groups), size=n_cand, replace=False)
    cand, rest = {}, {}
    for p in players:
        g = groups[p].iloc[rng.permutation(len(groups[p]))]
        cg, rg = g.iloc[:per_cand], g.iloc[per_cand:]
        cand[p] = {c: list(cg.loc[cg['color'] == c, 'moves']) for c in 'BW'}
        rest[p] = rg
    # 和正式測試一樣：每盤查詢棋譜只用一次（抽過就從該玩家剩下的棋裡移除）
    qs = []
    for n in sorted(ns, reverse=True):
        made = 0
        while made < 100:
            p = players[rng.integers(len(players))]
            if len(rest[p]) < n:
                continue
            pick = rng.choice(len(rest[p]), size=n, replace=False)
            rg = rest[p].iloc[pick]
            rest[p] = rest[p].drop(rest[p].index[pick])
            qs.append((p, n, {c: list(rg.loc[rg['color'] == c, 'moves']) for c in 'BW'}))
            made += 1
    return cand, qs


def evaluate(matcher, cand, qs):
    players, mats, masks = matcher.profiles(cand)
    pidx = {p: i for i, p in enumerate(players)}
    res = {}
    for p, n, q in qs:
        res.setdefault(n, []).append(topk_score(matcher.scores(q, players, mats, masks), pidx[p]))
    out = {n: float(np.mean(v)) for n, v in res.items()}
    out['all'] = float(np.mean([x for v in res.values() for x in v]))
    return out


# ---------------------------------------------------------------- 測試集
def read_candidates(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    cand = {}
    for p, c, s in zip(d['player_id'], d['color'], d['sgf_content']):
        cand.setdefault(p, {'B': [], 'W': []})[c].append(target_moves(s, c))
    return cand


def read_questions(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    qs = []
    for _, r in d.iterrows():
        q = {'B': [], 'W': []}
        for i in range(1, int(r['num_games']) + 1):
            q[r['color_%d' % i]].append(target_moves(r['sgf_%d' % i], r['color_%d' % i]))
        qs.append((r['question_id'], q))
    return qs


def predict(matcher, out_path='submission_player.csv'):
    rows = []
    for qsuf, csuf in (('test_public', 'candidates_public'), ('test_private', 'candidates_private'),
                       ('test2_public', 'candidates2_public'), ('test2_private', 'candidates2_private')):
        cand = read_candidates(f'tests/player_identification_{csuf}.csv')
        players, mats, masks = matcher.profiles(cand)
        for qid, q in read_questions(f'tests/player_identification_{qsuf}.csv'):
            s = matcher.scores(q, players, mats, masks)
            rows.append([qid] + [players[i] for i in np.argsort(-s)[:5]])
    sub = pd.DataFrame(rows, columns=['question_id'] + ['top_%d' % k for k in range(1, 6)])
    sub.to_csv(out_path, index=False)
    print('寫出 %s（%d 列）' % (out_path, len(sub)))


def main():
    t0 = time.time()
    df = load_training_moves()
    print('讀入並解析 %d 盤，%.1f 分' % (len(df), (time.time() - t0) / 60), flush=True)

    # 全體平均落點分布（centered 用），黑白分開
    KS = tuple(int(x) for x in sys.argv[1].split(',')) if len(sys.argv) > 1 else (20, 40, 60, 80)
    TFS = tuple(sys.argv[2].split(',')) if len(sys.argv) > 2 else ('raw', 'sqrt', 'centered')
    means = {}
    for c in 'BW':
        mv = df.loc[df['color'] == c, 'moves']
        means[c] = {K: heat(list(mv), K) / len(mv) for K in KS}

    sims = {kind: [simulate(df, kind, s) for s in (0, 1, 2)] for kind in ('v1', 'v2')}
    results = []
    for K in KS:
        for tf in TFS:
            row = {'K': K, 'transform': tf}
            for kind in ('v1', 'v2'):
                m = Matcher(K, tf, {c: means[c][K] for c in 'BW'})  # centered：黑白各減自己的平均
                ev = [evaluate(m, c, q) for c, q in sims[kind]]
                row[kind] = float(np.mean([e['all'] for e in ev]))
                for n in ev[0]:
                    if n != 'all':
                        row['%s_n%s' % (kind, n)] = float(np.mean([e[n] for e in ev]))
            row['avg'] = (row['v1'] + row['v2']) / 2  # 正式計分：兩組各 800 題，等權
            results.append(row)
            print(json.dumps(row), flush=True)
    res = pd.DataFrame(results)
    res.to_csv('logs/player_fp_val.csv', index=False)
    best = res.loc[res['avg'].idxmax()]
    print('\n最佳：K=%d transform=%s  v1 %.4f  v2 %.4f  平均 %.4f' % (
        best['K'], best['transform'], best['v1'], best['v2'], best['avg']))

    K, tf = int(best['K']), best['transform']
    predict(Matcher(K, tf, {c: means[c][K] for c in 'BW'}))
    print('總耗時 %.1f 分' % ((time.time() - t0) / 60))


if __name__ == '__main__':
    main()

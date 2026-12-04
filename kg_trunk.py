"""競賽二：KataGo Human SL 主幹（trunk）最後一層特徵。

固定一個等級設定（rank_2k），對目標玩家的每一手取 trunkfinal（B, 384, 19, 19）的全盤平均 → 384 維；
每盤取平均與標準差 → 768 維（float16）。
分類：主幹特徵先標準化 + PCA 到 k 維，再和 43 維 Human SL log 機率特徵一起放進同一個 logistic regression。
k 與正則化只在第一批 8,000 盤內部按玩家交叉驗證挑（不用 holdout 挑），holdout 只評一次。

  python kg_trunk.py run      # holdout 6,000 + 第一批訓練玩家 8,000 盤 → logs/kg_trunk.npz（可續跑）
  python kg_trunk.py decide   # 挑 k、l2 → holdout 分盤數 + 對手偏弱子集；採用寫 logs/trunk_decision.json，不採用以碼 3 結束
  python kg_trunk.py test     # 競賽二測試題 → logs/kg_trunk_test.npz
  python kg_trunk.py kg6      # 產生 submission_rank_kg6.csv
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

import kg_rank as K

PROFILE = '2k'


LOCAL = os.environ.get('TRUNK_LOCAL') == '1'   # 1：改存「實際落子那一點」的主幹向量（384 維；pass 存 0），輸出檔名加 _loc


@torch.no_grad()
def trunk_vectors(model, meta, bins, globs, batch=256, pos=None):
    """每個局面 → 主幹最後一層的全盤平均（384 維）；LOCAL 時改回傳落子點的向量（pos = 列 × 19 + 行，和 policy 同一套索引）。"""
    from katago.train.model_pytorch import ExtraOutputs
    out = []
    for s in range(0, len(bins), batch):
        b = torch.from_numpy(bins[s:s + batch]).cuda().float()
        g = torch.from_numpy(globs[s:s + batch]).cuda()
        eo = ExtraOutputs(['trunkfinal'])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            model(b, g, input_meta=meta.expand(len(b), -1) if meta is not None else None, extra_outputs=eo)
        t = eo.returned['trunkfinal'].float()            # (n, C, 19, 19)
        if LOCAL:
            p = torch.from_numpy(np.minimum(pos[s:s + batch], 360)).cuda().long()
            v = t.flatten(2)[torch.arange(len(p), device=t.device), :, p]          # (n, C)
            v[torch.from_numpy(pos[s:s + batch] >= 361).cuda()] = 0
            out.append(v.cpu())
        else:
            out.append(t.mean((2, 3)).cpu())
    return torch.cat(out).numpy()


NET = os.environ.get('TRUNK_NET', 'humansl')     # 'kata1'：改用 KataGo 最強網路（kg_quality.CKPT），輸出檔名加 _k1


def run(ids, sgfs, colors, out_path, save_every=500, chunk=200, moves_dir=None):
    if NET == 'kata1':
        out_path = out_path.replace('.npz', '_k1.npz')
        moves_dir = moves_dir + '_k1' if moves_dir else None
    if LOCAL:
        out_path = out_path.replace('.npz', '_loc.npz')
        moves_dir = moves_dir + '_loc' if moves_dir else None
    """moves_dir：另外把每一手的 384 維向量（float16）分片存到這個資料夾（shard_XXXX.npz：ids、offsets、vecs）。"""
    done = {}
    mv_ids, mv_vecs = [], []
    if moves_dir:
        os.makedirs(moves_dir, exist_ok=True)
    if os.path.exists(out_path):
        d = np.load(out_path, allow_pickle=True)
        done = dict(zip(d['ids'], d['feat']))
        print('續跑：已完成 %d 盤' % len(done), flush=True)
    todo = [k for k, i in enumerate(ids) if i not in done]
    if NET == 'kata1':
        from kg_quality import load_model as load_kata1
        model, meta = load_kata1(), None
        print('主幹特徵網路：kata1（%s）' % __import__('kg_quality').CKPT, flush=True)
    else:
        model, metas = K.load_kg(profiles=[PROFILE])
        meta = metas[:1]
    C = None

    def save():
        if moves_dir and mv_ids:
            j = len([f for f in os.listdir(moves_dir) if f.startswith('shard_')])
            off = np.cumsum([0] + [len(v) for v in mv_vecs])
            np.savez(os.path.join(moves_dir, 'shard_%04d.npz' % j), ids=np.array(mv_ids, dtype=object),
                     offsets=off, vecs=np.concatenate(mv_vecs).astype(np.float16))
            mv_ids.clear(); mv_vecs.clear()
        ks = [i for i in ids if i in done]
        np.savez(out_path + '.tmp.npz', ids=np.array(ks, dtype=object), feat=np.stack([done[i] for i in ks]))
        os.replace(out_path + '.tmp.npz', out_path)

    t0 = time.time()
    parts = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
    with Pool(int(os.environ.get('TRUNK_PROCS', 10)), maxtasksperchild=500) as pool:
        nxt = pool.map_async(K.game_inputs, [(sgfs[k], colors[k]) for k in parts[0]], chunksize=4) if parts else None
        n = 0
        for j, part in enumerate(parts):
            res = nxt.get()
            nxt = pool.map_async(K.game_inputs, [(sgfs[k], colors[k]) for k in parts[j + 1]], chunksize=4) if j + 1 < len(parts) else None
            for k, x in zip(part, res):
                n += 1
                if x is None:
                    done[ids[k]] = np.zeros(2 * (C or 384), np.float16)
                    continue
                v = trunk_vectors(model, meta, x[0], x[1], pos=x[2])
                C = v.shape[1]
                done[ids[k]] = np.concatenate([v.mean(0), v.std(0)]).astype(np.float16)
                if moves_dir:
                    mv_ids.append(ids[k]); mv_vecs.append(v.astype(np.float16))
                if n % save_every == 0:
                    save()
                    el = time.time() - t0
                    print('  %d/%d 盤  %.1f 分  預估剩 %.1f 分' % (n, len(todo), el / 60, el / n * (len(todo) - n) / 60), flush=True)
    save()
    print('完成 %s（%d 盤）%.1f 分' % (out_path, len(done), (time.time() - t0) / 60), flush=True)


def main_run():
    g = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv'),
                   pd.read_csv('rank-packed/kg_train_games.csv')], ignore_index=True)
    sgf = K.load_training_sgf(g['key'])
    run(list(g['key']), [sgf[k] for k in g['key']], list(g['color']), 'logs/kg_trunk.npz')


def main_test():
    ids, sgfs, colors = [], [], []
    for split in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i)); sgfs.append(r['sgf_%d' % i]); colors.append(r['color_%d' % i])
    run(ids, sgfs, colors, 'logs/kg_trunk_test.npz')


def main_test2pools():
    """競賽一 test2 兩池（候選 + 查詢），id 同 kg_rank.main_test2pools → logs/kg_trunk_test2pools.npz + 每手向量。"""
    ids, sgfs, colors = [], [], []
    for split in ('public', 'private'):
        c = pd.read_csv(f'tests/player_identification_candidates2_{split}.csv', dtype=str, keep_default_na=False)
        ids += list(c['game_id']); sgfs += list(c['sgf_content']); colors += list(c['color'])
        q = pd.read_csv(f'tests/player_identification_test2_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in q.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i)); sgfs.append(r['sgf_%d' % i]); colors.append(r['color_%d' % i])
    run(ids, sgfs, colors, 'logs/kg_trunk_test2pools.npz', moves_dir='logs/trunk_moves_test2pools')


TRAINPL_CSV = 'rank-packed/kg_trunk_trainpl_games.csv'


def main_trainpl():
    """訓練玩家（排除 400 位 holdout 玩家）每人隨機 6 盤（seed 0）→ logs/kg_trunk_trainpl.npz + 每手向量。"""
    if not os.path.exists(TRAINPL_CSV):
        meta = pd.read_csv('rank-packed/meta.csv')
        hp = set(pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'),
                            pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])['player_id'])
        m = meta[~meta['player_id'].isin(hp)]
        rng = np.random.default_rng(0)
        pick = [g.iloc[rng.permutation(len(g))[:6]] for _, g in m.groupby('player_id')]
        sel = pd.concat(pick)[['key', 'player_id', 'rank', 'color']].reset_index(drop=True)
        sel.to_csv(TRAINPL_CSV, index=False)
        print('抽樣：%d 位玩家、%d 盤（排除 holdout %d 人）' % (sel['player_id'].nunique(), len(sel), len(hp)), flush=True)
    sel = pd.read_csv(TRAINPL_CSV)
    sgf = K.load_training_sgf(sel['key'])
    run(list(sel['key']), [sgf[k] for k in sel['key']], list(sel['color']), 'logs/kg_trunk_trainpl.npz',
        moves_dir='logs/trunk_moves_trainpl')


TRAINPL2_CSV = 'rank-packed/kg_trunk_trainpl2_games.csv'


def main_trainpl2():
    """第二批訓練玩家：同樣排除 holdout，每人再隨機 6 盤（避開第一批，seed 1）→ logs/kg_trunk_trainpl2.npz + 每手向量。"""
    if not os.path.exists(TRAINPL2_CSV):
        meta = pd.read_csv('rank-packed/meta.csv')
        hp = set(pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'),
                            pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])['player_id'])
        first = set(pd.read_csv(TRAINPL_CSV)['key'])
        m = meta[~meta['player_id'].isin(hp) & ~meta['key'].isin(first)]
        rng = np.random.default_rng(1)
        pick = [g.iloc[rng.permutation(len(g))[:6]] for _, g in m.groupby('player_id')]
        sel = pd.concat(pick)[['key', 'player_id', 'rank', 'color']].reset_index(drop=True)
        sel.to_csv(TRAINPL2_CSV, index=False)
        print('第二批抽樣：%d 位玩家、%d 盤' % (sel['player_id'].nunique(), len(sel)), flush=True)
    sel = pd.read_csv(TRAINPL2_CSV)
    sgf = K.load_training_sgf(sel['key'])
    run(list(sel['key']), [sgf[k] for k in sel['key']], list(sel['color']), 'logs/kg_trunk_trainpl2.npz',
        moves_dir='logs/trunk_moves_trainpl2')
    open('logs/done_trunk_trainpl2', 'w').write('ok\n')


def main_trainplN(n):
    """第 n 批（n ≥ 3）訓練玩家：排除 holdout，每人再隨機 6 盤，避開前面所有批次（seed n）；棋局不夠就有多少抽多少。"""
    csv = 'rank-packed/kg_trunk_trainpl%d_games.csv' % n
    if not os.path.exists(csv):
        meta = pd.read_csv('rank-packed/meta.csv')
        hp = set(pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'),
                            pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])['player_id'])
        prev = set(pd.read_csv(TRAINPL_CSV)['key']) | set(pd.read_csv(TRAINPL2_CSV)['key'])
        for k in range(3, n):
            prev |= set(pd.read_csv('rank-packed/kg_trunk_trainpl%d_games.csv' % k)['key'])
        m = meta[~meta['player_id'].isin(hp) & ~meta['key'].isin(prev)]
        rng = np.random.default_rng(n)
        pick = [g.iloc[rng.permutation(len(g))[:6]] for _, g in m.groupby('player_id')]
        sel = pd.concat(pick)[['key', 'player_id', 'rank', 'color']].reset_index(drop=True)
        sel.to_csv(csv, index=False)
        print('第 %d 批抽樣：%d 位玩家、%d 盤（每人平均 %.2f 盤）' % (n, sel['player_id'].nunique(), len(sel),
                                                       len(sel) / sel['player_id'].nunique()), flush=True)
    sel = pd.read_csv(csv)
    sgf = K.load_training_sgf(sel['key'])
    run(list(sel['key']), [sgf[k] for k in sel['key']], list(sel['color']), 'logs/kg_trunk_trainpl%d.npz' % n,
        moves_dir='logs/trunk_moves_trainpl%d' % n)
    open('logs/done_trunk_trainpl%d' % n, 'w').write('ok\n')


def main_holdout_rest():
    """holdout 6,000 盤裡還沒有每手向量的（不在混合 holdout 裡的，約 2,000 盤）→ logs/kg_trunk_holdout_rest.npz + 每手向量。"""
    g = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')],
                  ignore_index=True)
    have = set(pd.read_csv(MIXED_CSV)['key'])
    g = g[~g['key'].isin(have)]
    print('holdout 缺每手向量：%d 盤' % len(g), flush=True)
    sgf = K.load_training_sgf(g['key'])
    run(list(g['key']), [sgf[k] for k in g['key']], list(g['color']), 'logs/kg_trunk_holdout_rest.npz',
        moves_dir='logs/trunk_moves_holdout_rest')


def main_ranktest_moves():
    """競賽二測試題（public + private，約 1 萬盤）的主幹特徵 + 每手向量，id = question_id#i → logs/kg_trunk_ranktest.npz。"""
    ids, sgfs, colors = [], [], []
    for split in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i)); sgfs.append(r['sgf_%d' % i]); colors.append(r['color_%d' % i])
    run(ids, sgfs, colors, 'logs/kg_trunk_ranktest.npz', moves_dir='logs/trunk_moves_ranktest')


def main_holdout_opp_moves():
    """holdout 6,000 盤「對手那一方」的主幹特徵 + 每手向量（檢查對手是不是訓練玩家）→ logs/kg_trunk_holdout_opp.npz。"""
    g = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')], ignore_index=True)
    sgf = K.load_training_sgf(g['key'])
    run(list(g['key']), [sgf[k] for k in g['key']], ['W' if c == 'B' else 'B' for c in g['color']], 'logs/kg_trunk_holdout_opp.npz',
        moves_dir='logs/trunk_moves_holdout_opp')


def main_ranktest_opp_moves():
    """競賽二測試題「對手那一方」的主幹特徵 + 每手向量 → logs/kg_trunk_ranktest_opp.npz。"""
    ids, sgfs, colors = [], [], []
    for split in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i)); sgfs.append(r['sgf_%d' % i])
                colors.append('W' if r['color_%d' % i] == 'B' else 'B')
    run(ids, sgfs, colors, 'logs/kg_trunk_ranktest_opp.npz', moves_dir='logs/trunk_moves_ranktest_opp')


def main_train8k_opp_moves():
    """第一批訓練 8,000 盤「對手那一方」的主幹特徵 + 每手向量（對手 kNN 等級特徵的校正資料）→ logs/kg_trunk_train8k_opp.npz。"""
    g = pd.read_csv('rank-packed/kg_train_games.csv')
    sgf = K.load_training_sgf(g['key'])
    run(list(g['key']), [sgf[k] for k in g['key']], ['W' if c == 'B' else 'B' for c in g['color']], 'logs/kg_trunk_train8k_opp.npz',
        moves_dir='logs/trunk_moves_train8k_opp')


def main_mixed_new_opp_moves():
    """黑白混合 holdout 的「新棋局」（另一色 3,837 盤）對手那一方（原本那一色在 holdout_opp_moves 已有）→ logs/kg_trunk_mixed_new_opp.npz。"""
    g = pd.read_csv(MIXED_CSV); g = g[g['new'] == 1]
    sgf = K.load_training_sgf(g['key'])
    run(list(g['key']), [sgf[k] for k in g['key']], ['W' if c == 'B' else 'B' for c in g['color']], 'logs/kg_trunk_mixed_new_opp.npz',
        moves_dir='logs/trunk_moves_mixed_new_opp')


def main_test2pools_opp_moves():
    """競賽一 test2 兩池（候選 + 題目）對手那一方 → logs/kg_trunk_test2pools_opp.npz（id 同 test2pools）。"""
    ids, sgfs, colors = [], [], []
    for split in ('public', 'private'):
        c = pd.read_csv(f'tests/player_identification_candidates2_{split}.csv', dtype=str, keep_default_na=False)
        ids += list(c['game_id']); sgfs += list(c['sgf_content']); colors += ['W' if x == 'B' else 'B' for x in c['color']]
        q = pd.read_csv(f'tests/player_identification_test2_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in q.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i)); sgfs.append(r['sgf_%d' % i])
                colors.append('W' if r['color_%d' % i] == 'B' else 'B')
    run(ids, sgfs, colors, 'logs/kg_trunk_test2pools_opp.npz', moves_dir='logs/trunk_moves_test2pools_opp')


def main_origtest_moves():
    """競賽一原測試集（候選 80,000 + 題目 10,000，全部執黑）→ logs/kg_trunk_origtest.npz + 每手向量（id：候選 game_id、題目 question_id#i）。"""
    ids, sgfs, colors = [], [], []
    for split in ('public', 'private'):
        c = pd.read_csv(f'tests/player_identification_candidates_{split}.csv', dtype=str, keep_default_na=False)
        ids += list(c['game_id']); sgfs += list(c['sgf_content']); colors += list(c['color'])
        q = pd.read_csv(f'tests/player_identification_test_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in q.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i)); sgfs.append(r['sgf_%d' % i]); colors.append(r['color_%d' % i])
    run(ids, sgfs, colors, 'logs/kg_trunk_origtest.npz', moves_dir='logs/trunk_moves_origtest')


ORIGSIM_CSV = 'rank-packed/kg_origsim_games.csv'


def main_origsim_moves():
    """原測試集型模擬：holdout 玩家裡執黑 ≥ 120 盤的人，每人隨機 120 盤執黑（seed 0）→ logs/kg_trunk_origsim.npz + 每手向量。"""
    if not os.path.exists(ORIGSIM_CSV):
        meta = pd.read_csv('rank-packed/meta.csv')
        hp = set(pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])['player_id'])
        m = meta[meta['player_id'].isin(hp) & (meta['color'] == 'B')]
        rng = np.random.default_rng(0)
        pick = [g.iloc[rng.permutation(len(g))[:120]] for _, g in m.groupby('player_id') if len(g) >= 120]
        pd.concat(pick)[['key', 'player_id', 'rank', 'color']].to_csv(ORIGSIM_CSV, index=False)
    g = pd.read_csv(ORIGSIM_CSV)
    print('原測試集型模擬：%d 人、%d 盤' % (g['player_id'].nunique(), len(g)), flush=True)
    sgf = K.load_training_sgf(g['key'])
    run(list(g['key']), [sgf[k] for k in g['key']], list(g['color']), 'logs/kg_trunk_origsim.npz', moves_dir='logs/trunk_moves_origsim')


def main_actsim_moves():
    """競賽二依玩家抽樣模擬題的目標一方主幹特徵 + 每手向量（R1 用）→ logs/kg_trunk_actsim.npz。"""
    g = pd.read_csv('rank-packed/kg_actsim_games.csv')
    sgf = K.load_training_sgf(g['key'])
    run(list(g['key']), [sgf[k] for k in g['key']], list(g['color']), 'logs/kg_trunk_actsim.npz', moves_dir='logs/trunk_moves_actsim')


def main_holdout_moves():
    """holdout 6,000 盤重抽一次，只為了存每手向量（之後比較每手模型時要用）→ logs/kg_trunk_holdout2.npz。"""
    g = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')],
                  ignore_index=True)
    sgf = K.load_training_sgf(g['key'])
    run(list(g['key']), [sgf[k] for k in g['key']], list(g['color']), 'logs/kg_trunk_holdout2.npz',
        moves_dir='logs/trunk_moves_holdout')


MIXED_CSV = 'rank-packed/kg_holdout_mixed_games.csv'


def make_mixed():
    """黑白混合 holdout：400 位 holdout 玩家，原本那一色取 10 盤（20 盤的人隨機取 10），
    另一色從沒用過的棋局隨機取最多 10 盤（seed 0）。欄位 key, player_id, rank, color, new（另一色的新棋局 = 1）。"""
    if os.path.exists(MIXED_CSV):
        return pd.read_csv(MIXED_CSV)
    meta = pd.read_csv('rank-packed/meta.csv')
    h = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])
    used = set(h['key'])
    rng = np.random.default_rng(0)
    rows = []
    for p, g in h.groupby('player_id'):
        g = g.iloc[rng.permutation(len(g))[:10]]
        rows += [(k, p, r, c, 0) for k, r, c in zip(g['key'], g['rank'], g['color'])]
        c0 = g['color'].iloc[0]
        m = meta[(meta['player_id'] == p) & (meta['color'] != c0) & ~meta['key'].isin(used)]
        m = m.iloc[rng.permutation(len(m))[:10]]
        rows += [(k, p, r, c, 1) for k, r, c in zip(m['key'], m['rank'], m['color'])]
    out = pd.DataFrame(rows, columns=['key', 'player_id', 'rank', 'color', 'new'])
    out.to_csv(MIXED_CSV, index=False)
    return out


def main_holdout_mixed():
    """黑白混合 holdout 的主幹特徵（含每手向量）→ logs/kg_trunk_holdout_mixed.npz。"""
    g = make_mixed()
    sgf = K.load_training_sgf(g['key'])
    run(list(g['key']), [sgf[k] for k in g['key']], list(g['color']), 'logs/kg_trunk_holdout_mixed.npz',
        moves_dir='logs/trunk_moves_holdout_mixed')


class PCA:
    def fit(self, X, k):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        _, _, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        self.V = Vt[:k].T
        return self

    def transform(self, X):
        return ((X - self.mu) / self.sd) @ self.V


def build(Xkg, T, pca):
    return np.concatenate([Xkg, pca.transform(T)], 1) if pca is not None else Xkg


def main_decide():
    from kg_check_n import load
    from kg_fusion import Fusion, kg_features
    from kg_fusion_n import questions
    from rank_v2 import expected_score_decision, rank_score
    z_ = lambda n: np.zeros((n, 0))
    tz = np.load(os.environ.get('TRUNK_NPZ', 'logs/kg_trunk.npz'), allow_pickle=True)
    Tm = dict(zip(tz['ids'], tz['feat'].astype(np.float32)))
    Xt, Xm, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    keep = np.array([k in Tm for k in g['key']]); Xt, y, g = Xt[keep], y[keep], g[keep].reset_index(drop=True)
    Ttr = np.stack([Tm[k] for k in g['key']])
    # 1) 在第一批 8,000 盤內部按玩家 5 折，挑 k 與 l2（目標：單盤 log 損失）
    up = np.unique(g['player_id']); rng = np.random.default_rng(0)
    fold = dict(zip(up, rng.integers(0, 5, len(up))))
    f = np.array([fold[p] for p in g['player_id']])
    best, cv = None, {}
    for k in (16, 32, 64, 128):
        for l2 in (1e-3, 1e-2):
            nll = 0
            for i in range(5):
                tr, te = f != i, f == i
                pca = PCA().fit(Ttr[tr], k)
                fm = Fusion(use_cnn=False, l2=l2).fit(build(Xt[tr], Ttr[tr], pca), z_(tr.sum()), y[tr])
                lp = fm.game_logp(build(Xt[te], Ttr[te], pca), z_(te.sum()))
                nll -= lp[np.arange(te.sum()), y[te]].sum()
            cv[(k, l2)] = nll / len(y)
            print('  內部交叉驗證 k=%3d l2=%g：單盤 log 損失 %.4f' % (k, l2, cv[(k, l2)]), flush=True)
    for l2 in (1e-3,):
        nll = 0
        for i in range(5):
            tr, te = f != i, f == i
            fm = Fusion(use_cnn=False, l2=l2).fit(Xt[tr], z_(tr.sum()), y[tr])
            lp = fm.game_logp(Xt[te], z_(te.sum()))
            nll -= lp[np.arange(te.sum()), y[te]].sum()
        print('  內部交叉驗證 只用 Human SL：單盤 log 損失 %.4f' % (nll / len(y)), flush=True)
    k, l2 = min(cv, key=cv.get)
    print('挑選：k=%d、l2=%g' % (k, l2), flush=True)
    # 2) holdout 評一次
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    hk = np.array([kk in Tm for kk in hg['key']]); hXt, hXm, hy, hg = hXt[hk], hXm[hk], hy[hk], hg[hk].reset_index(drop=True)
    Th = np.stack([Tm[kk] for kk in hg['key']])
    mt = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y)
    O = {}
    for p in ('logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'):
        d = np.load(p, allow_pickle=True); O.update({kk: (s_, c_) for kk, s_, c_ in zip(d['ids'], d['sums'], d['cnts'])})
    oX = kg_features(np.stack([O[kk][0] for kk in hg['key']]), np.stack([O[kk][1] for kk in hg['key']]))
    er = lambda X: (np.exp(mt.game_logp(X, z_(len(X)))) * np.arange(10)).sum(1)
    gap = er(oX) - er(hXt)
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); qp = np.array([p for p, _, _ in qs])
    Y = np.array([hy[i[0]] for _, _, i in qs]); weak = np.array([gap[i].mean() for _, _, i in qs]) < 0

    def score(fm, X):
        glp = fm.game_logp(X, z_(len(X)))
        M = np.stack([glp[i].mean(0) for _, _, i in qs])
        return rank_score(expected_score_decision(M * 4), Y)
    base = score(mt, hXm)
    pca = PCA().fit(Ttr, k)
    fm = Fusion(use_cnn=False, l2=l2).fit(build(Xt, Ttr, pca), z_(len(y)), y)
    sc = score(fm, build(hXm, Th, pca))
    d = sc - base
    per = [float(d[ns == n].mean()) for n in (5, 10, 15, 20)]
    rng = np.random.default_rng(1)
    idx = [np.where(qp == p)[0] for p in np.unique(qp)]
    boots = [d[np.concatenate([idx[i] for i in rng.choice(len(idx), len(idx))])].mean() for _ in range(500)]
    ok = d.mean() >= 0.01 and min(per) >= 0 and d[weak].mean() >= 0
    print('kg3（基準）      5/10/15/20 盤 %s | 整體 %.4f | 對手偏弱 %.4f' % (
        ' '.join('%.4f' % base[ns == n].mean() for n in (5, 10, 15, 20)), base.mean(), base[weak].mean()))
    print('kg3 + 主幹特徵  差距 5/10/15/20 盤 %s | 整體 %+.4f（%+.4f～%+.4f）| 對手偏弱 %+.4f | 3D–6D %+.4f → %s' % (
        ' '.join('%+.4f' % x for x in per), d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5),
        d[weak].mean(), d[Y >= 6].mean(), '符合' if ok else '不符合'), flush=True)
    json.dump({'k': k, 'l2': l2, 'diff_per_n': per, 'diff_all': float(d.mean()), 'diff_weak': float(d[weak].mean()),
               'diff_3D6D': float(d[Y >= 6].mean()), 'pass': bool(ok)},
              open(os.environ.get('TRUNK_DECISION', 'logs/trunk_decision.json'), 'w'), ensure_ascii=False, indent=1)
    print('判斷：%s' % ('採用' if ok else '不採用'), flush=True)
    if not ok:
        raise SystemExit(3)


def main_kg6():
    from kg_check_n import load
    from kg_fusion import Fusion
    from kg_predict4 import merged_feat
    from rank_v2 import expected_score_decision
    dec = json.load(open('logs/trunk_decision.json'))
    tz = np.load('logs/kg_trunk.npz', allow_pickle=True); Tm = dict(zip(tz['ids'], tz['feat'].astype(np.float32)))
    parts = [load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv']),
             load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                  ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])]
    Xs, Ts, ys = [], [], []
    for Xt, Xm, y, g in parts:
        k = np.array([kk in Tm for kk in g['key']])
        Xs.append(Xt[k]); Ts.append(np.stack([Tm[kk] for kk in g['key'][k]])); ys.append(y[k])
    X, T, y = np.concatenate(Xs), np.concatenate(Ts), np.concatenate(ys)
    pca = PCA().fit(T, dec['k'])
    fm = Fusion(use_cnn=False, l2=dec['l2']).fit(build(X, T, pca), np.zeros((len(y), 0)), y)
    t = np.load('logs/kg_rank_test.npz', allow_pickle=True); o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
    tt = np.load('logs/kg_trunk_test.npz', allow_pickle=True); TT = dict(zip(tt['ids'], tt['feat'].astype(np.float32)))
    oi = {kk: i for i, kk in enumerate(o['ids'])}; ii = [oi[kk] for kk in t['ids']]
    TX = build(merged_feat(t['sums'], t['cnts'], o['sums'][ii], o['cnts'][ii]), np.stack([TT[kk] for kk in t['ids']]), pca)
    tg = fm.game_logp(TX, np.zeros((len(TX), 0)))
    LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
    qid = np.array([i.split('#')[0] for i in t['ids']])
    rows = [[q, LEVELS[expected_score_decision(tg[qid == q].mean(0, keepdims=True) * 4)[0]]]
            for split in ('public', 'private')
            for q in pd.read_csv(f'tests/rank_prediction_test_{split}.csv', usecols=['question_id'])['question_id']]
    sub = pd.DataFrame(rows, columns=['question_id', 'pred_rank'])
    sub.to_csv('submission_rank_kg6.csv', index=False)
    k3 = pd.read_csv('submission_rank_kg3.csv')
    dd = sub['pred_rank'].map(LEVELS.index) - k3['pred_rank'].map(LEVELS.index)
    print('寫出 submission_rank_kg6.csv；和 kg3 不同 %d / 800（往高 %d、往低 %d）' % ((dd != 0).sum(), (dd > 0).sum(), (dd < 0).sum()))


if __name__ == '__main__':
    {'run': main_run, 'decide': main_decide, 'test': main_test, 'kg6': main_kg6,
     'test2pools': main_test2pools, 'trainpl': main_trainpl, 'holdout_moves': main_holdout_moves,
     'holdout_mixed': main_holdout_mixed, 'make_mixed': make_mixed,
     'trainpl2': main_trainpl2, 'trainpl3': lambda: main_trainplN(3), 'trainpl4': lambda: main_trainplN(4), 'trainpl5': lambda: main_trainplN(5),
     'holdout_rest': main_holdout_rest, 'ranktest_moves': main_ranktest_moves,
     'holdout_opp_moves': main_holdout_opp_moves, 'ranktest_opp_moves': main_ranktest_opp_moves,
     'train8k_opp_moves': main_train8k_opp_moves, 'mixed_new_opp_moves': main_mixed_new_opp_moves,
     'test2pools_opp_moves': main_test2pools_opp_moves, 'origtest_moves': main_origtest_moves, 'origsim_moves': main_origsim_moves, 'actsim_moves': main_actsim_moves}[sys.argv[1]]()
